from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, Optional
import numpy as np

from muntai.tokenizers import MuntaiBPETokenizer

FORMAT_VERSION = 1

def _stable_split(
    text: str,
    index: int,
    seed: int,
    validation_ratio: float,
    test_ratio: float,
) -> str:
    """
    Assign a document deterministically to train, validation, or test.

    The document's position is included so identical documents at
    different positions remain separate examples.
    """
    key = f"{seed}:{index}:{text}".encode("utf-8")
    value = int(hashlib.sha256(key).hexdigest()[:16], 16)
    fraction = value / float(0xFFFFFFFFFFFFFFFF)

    if fraction < test_ratio:
        return "test"

    if fraction < test_ratio + validation_ratio:
        return "validation"

    return "train"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def _write_split_shards(
    documents,
    split: str,
    tokenizer,
    output_dir: Path,
    target_shard_tokens: int,
):
    """
    Write one split into uint16 shards.

    A document is never divided between shards. A single document
    larger than target_shard_tokens is written as its own shard.
    """
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    eos_id = tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size

    if vocab_size > 65536:
        raise ValueError(
            "uint16 shards support vocabularies up to 65536 tokens."
        )

    if eos_id is None:
        raise ValueError("Tokenizer must define an EOS token ID.")

    shard_tokens = []
    shard_number = 0
    document_count = 0
    token_count = 0
    index_path = split_dir / "documents.jsonl"

    def flush_shard():
        nonlocal shard_tokens, shard_number

        if not shard_tokens:
            return

        shard_path = split_dir / f"shard_{shard_number:05d}.bin"

        np.asarray(shard_tokens, dtype=np.uint16).tofile(shard_path)

        shard_tokens = []
        shard_number += 1

    with index_path.open("w", encoding="utf-8") as index_file:
        for document in documents:
            ids = list(tokenizer.encode(document))

            if not ids:
                continue

            # Append exactly one EOS token per document.
            if ids[-1] != eos_id:
                ids.append(eos_id)

            if len(ids) > target_shard_tokens and shard_tokens:
                flush_shard()

            elif (
                shard_tokens
                and len(shard_tokens) + len(ids) > target_shard_tokens
            ):
                flush_shard()

            shard_id = shard_number
            offset = len(shard_tokens)

            shard_tokens.extend(ids)

            index_record = {
                "document": document_count,
                "shard": f"shard_{shard_id:05d}.bin",
                "offset": offset,
                "length": len(ids),
            }

            index_file.write(
                json.dumps(index_record, ensure_ascii=False) + "\n"
            )

            document_count += 1
            token_count += len(ids)

            if len(shard_tokens) >= target_shard_tokens:
                flush_shard()

    flush_shard()

    return {
        "documents": document_count,
        "tokens": token_count,
        "shards": shard_number,
    }


def prepare_documents(
    documents: Iterable[str],
    output_dir: str | Path,
    *,
    tokenizer=None,
    train_tokenizer: bool = False,
    special_tokens: Optional[list[str]] = None,
    num_merges: int = 8191,
    min_pair_count: int = 2,
    validation_ratio: float = 0.05,
    test_ratio: float = 0.01,
    seed: int = 42,
    min_text_length: int = 1,
    max_documents: Optional[int] = None,
    tokenizer_training_documents: int = 100_000,
    target_shard_tokens: int = 10_000_000,
    source_fingerprint: Optional[str] = None,
):
    """
    Prepare raw documents for language-model training.

    This initial implementation creates deterministic splits from
    one input document stream. It does not yet consume official
    validation/test splits from a source provider.
    """
    if validation_ratio < 0 or test_ratio < 0:
        raise ValueError("Split ratios cannot be negative.")

    if validation_ratio + test_ratio >= 1:
        raise ValueError(
            "Validation and test ratios must sum to less than 1."
        )

    if target_shard_tokens <= 0:
        raise ValueError("target_shard_tokens must be positive.")

    if max_documents is not None and max_documents <= 0:
        raise ValueError("max_documents must be positive.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Stage documents and calculate a content fingerprint.
    # ---------------------------------------------------------

    staged_path = None
    content_digest = hashlib.sha256()
    document_count = 0

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".jsonl",
        prefix="muntai_documents_",
        dir=output_dir,
        delete=False,
    ) as staged_file:
        staged_path = Path(staged_file.name)

        for text in documents:
            if not isinstance(text, str):
                continue

            text = text.strip()

            if len(text) < min_text_length:
                continue

            if max_documents is not None:
                if document_count >= max_documents:
                    break

            encoded = text.encode("utf-8")
            content_digest.update(len(encoded).to_bytes(8, "little"))
            content_digest.update(encoded)

            staged_file.write(
                json.dumps(text, ensure_ascii=False) + "\n"
            )

            document_count += 1

    if document_count == 0:
        staged_path.unlink(missing_ok=True)
        raise ValueError("No usable documents were found.")

    data_hash = content_digest.hexdigest()

    # ---------------------------------------------------------
    # 2. Train or identify the tokenizer.
    # ---------------------------------------------------------

    if tokenizer is None:
        if not train_tokenizer:
            staged_path.unlink(missing_ok=True)
            raise ValueError(
                "Provide a tokenizer or set train_tokenizer=True."
            )

        tokenizer = MuntaiBPETokenizer(
            special_tokens=special_tokens or ["<|endoftext|>"]
        )

    # Build the deterministic document split and collect the
    # bounded training text used for tokenizer training.
    split_paths = {
        "train": output_dir / "_train_staging.jsonl",
        "validation": output_dir / "_validation_staging.jsonl",
        "test": output_dir / "_test_staging.jsonl",
    }

    training_text = []
    training_characters = 0
    training_character_limit = 50_000_000
    split_counts = {name: 0 for name in split_paths}

    try:
        split_files = {
            name: path.open("w", encoding="utf-8")
            for name, path in split_paths.items()
        }

        with staged_path.open("r", encoding="utf-8") as staged_file:
            for index, line in enumerate(staged_file):
                text = json.loads(line)

                split = _stable_split(
                    text=text,
                    index=index,
                    seed=seed,
                    validation_ratio=validation_ratio,
                    test_ratio=test_ratio,
                )

                split_files[split].write(
                    json.dumps(text, ensure_ascii=False) + "\n"
                )
                split_counts[split] += 1

                if (
                    split == "train"
                    and len(training_text) < tokenizer_training_documents
                    and training_characters < training_character_limit
                ):
                    remaining = training_character_limit - training_characters
                    sample = text[:remaining]

                    training_text.append(sample)
                    training_characters += len(sample)

    finally:
        for file in locals().get("split_files", {}).values():
            file.close()

        staged_path.unlink(missing_ok=True)

    if split_counts["train"] == 0:
        raise ValueError(
            "The split produced no training documents. "
            "Use more documents or adjust the split ratios."
        )

    if train_tokenizer:
        tokenizer.train(
            text="\n".join(training_text),
            num_merges=num_merges,
            min_pair_count=min_pair_count,
        )

    # ---------------------------------------------------------
    # 3. Calculate cache fingerprint.
    # ---------------------------------------------------------

    # Include the actual tokenizer artifact in the cache identity.
    tokenizer_identity_path = output_dir / "_tokenizer_identity.json"
    tokenizer.save(str(tokenizer_identity_path))
    tokenizer_hash = _sha256_file(tokenizer_identity_path)
    tokenizer_identity_path.unlink(missing_ok=True)

    fingerprint_data = {
        "format_version": FORMAT_VERSION,
        "source_fingerprint": source_fingerprint,
        "data_hash": data_hash,
        "document_count": document_count,
        "seed": seed,
        "validation_ratio": validation_ratio,
        "test_ratio": test_ratio,
        "min_text_length": min_text_length,
        "max_documents": max_documents,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_eos_id": tokenizer.eos_token_id,
        "tokenizer_sha256": tokenizer_hash,
        "target_shard_tokens": target_shard_tokens,
        "dtype": "uint16",
    }

    fingerprint_json = json.dumps(
        fingerprint_data,
        sort_keys=True,
        ensure_ascii=False,
    )

    fingerprint = hashlib.sha256(
        fingerprint_json.encode("utf-8")
    ).hexdigest()

    dataset_dir = output_dir / fingerprint
    manifest_path = dataset_dir / "manifest.json"

    # ---------------------------------------------------------
    # 4. Reuse an existing prepared dataset when valid.
    # ---------------------------------------------------------

    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as file:
            existing_manifest = json.load(file)

        if existing_manifest.get("fingerprint") == fingerprint:
            for path in split_paths.values():
                path.unlink(missing_ok=True)

            return {
                "dataset_dir": str(dataset_dir),
                "fingerprint": fingerprint,
                "cache_hit": True,
                "manifest": existing_manifest,
                "tokenizer": tokenizer,
            }

    # ---------------------------------------------------------
    # 5. Write tokenizer artifact and tokenized shards.
    # ---------------------------------------------------------

    dataset_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = dataset_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    split_metadata = {}

    for split, staging_path in split_paths.items():
        def read_documents(path=staging_path):
            with path.open("r", encoding="utf-8") as file:
                for line in file:
                    yield json.loads(line)

        split_metadata[split] = _write_split_shards(
            documents=read_documents(),
            split=split,
            tokenizer=tokenizer,
            output_dir=dataset_dir,
            target_shard_tokens=target_shard_tokens,
        )

        staging_path.unlink(missing_ok=True)

    manifest = {
        "format_version": FORMAT_VERSION,
        "fingerprint": fingerprint,
        "fingerprint_inputs": fingerprint_data,
        "data_hash": data_hash,
        "tokenizer": {
            "file": "tokenizer.json",
            "sha256": _sha256_file(tokenizer_path),
            "vocab_size": tokenizer.vocab_size,
            "eos_token_id": tokenizer.eos_token_id,
        },
        "splits": split_metadata,
        "shard_dtype": "uint16",
        "document_index": "documents.jsonl",
    }

    _write_json(manifest_path, manifest)

    return {
        "dataset_dir": str(dataset_dir),
        "fingerprint": fingerprint,
        "cache_hit": False,
        "manifest": manifest,
        "tokenizer": tokenizer,
    }


def prepare_dataset(
    source,
    output_dir: str | Path,
    *,
    tokenizer=None,
    train_tokenizer: bool = False,
    special_tokens: Optional[list[str]] = None,
    num_merges: int = 8191,
    min_pair_count: int = 2,
    validation_ratio: float = 0.05,
    test_ratio: float = 0.01,
    seed: int = 42,
    min_text_length: int = 1,
    max_documents: Optional[int] = None,
    tokenizer_training_documents: int = 100_000,
    target_shard_tokens: int = 10_000_000,
    source_fingerprint: Optional[str] = None,
):
    """
    Prepare a DatasetSource while preserving its official splits.

    Missing validation/test splits are deterministically created
    from the training split. Existing official splits are retained.
    """
    if validation_ratio < 0 or test_ratio < 0:
        raise ValueError("Split ratios cannot be negative.")

    if validation_ratio + test_ratio >= 1:
        raise ValueError("Split ratios must sum to less than 1.")

    if max_documents is not None and max_documents <= 0:
        raise ValueError("max_documents must be positive.")

    if target_shard_tokens <= 0:
        raise ValueError("target_shard_tokens must be positive.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_splits = source.load_splits()

    if "train" not in raw_splits:
        raise ValueError("Dataset source must provide a train split.")

    # Support common validation split aliases.
    if "validation" not in raw_splits:
        for alias in ("valid", "dev"):
            if alias in raw_splits:
                raw_splits["validation"] = raw_splits.pop(alias)
                break

    official_validation = "validation" in raw_splits
    official_test = "test" in raw_splits

    # Only create the splits that the source does not provide.
    missing_validation_ratio = (
        0.0 if official_validation else validation_ratio
    )
    missing_test_ratio = 0.0 if official_test else test_ratio

    if missing_validation_ratio + missing_test_ratio >= 1:
        raise ValueError("Fallback split ratios must sum to less than 1.")

    # ---------------------------------------------------------
    # 1. Stage all source splits and calculate content identity.
    # ---------------------------------------------------------

    with tempfile.TemporaryDirectory(
        prefix="muntai_prepare_",
        dir=output_dir,
    ) as temporary_directory:

        staging_dir = Path(temporary_directory)

        split_paths = {
            "train": staging_dir / "train.jsonl",
            "validation": staging_dir / "validation.jsonl",
            "test": staging_dir / "test.jsonl",
        }

        split_files = {
            name: path.open("w", encoding="utf-8")
            for name, path in split_paths.items()
        }

        split_hashes = {
            name: hashlib.sha256()
            for name in split_paths
        }

        split_counts = {
            name: 0
            for name in split_paths
        }

        total_documents = 0
        train_candidates = 0
        training_text = []
        training_characters = 0
        training_character_limit = 50_000_000

        try:
            # Preserve official validation and test partitions.
            for source_split in ("validation", "test"):
                if source_split not in raw_splits:
                    continue

                for text in raw_splits[source_split]:
                    if not isinstance(text, str):
                        continue

                    text = text.strip()

                    if len(text) < min_text_length:
                        continue

                    encoded = text.encode("utf-8")
                    split_hashes[source_split].update(
                        len(encoded).to_bytes(8, "little")
                    )
                    split_hashes[source_split].update(encoded)

                    split_files[source_split].write(
                        json.dumps(text, ensure_ascii=False) + "\n"
                    )

                    split_counts[source_split] += 1
                    total_documents += 1

            # Process training documents. If official splits are missing,
            # deterministically reserve documents for those missing splits.
            for text in raw_splits["train"]:
                if not isinstance(text, str):
                    continue

                text = text.strip()

                if len(text) < min_text_length:
                    continue

                if max_documents is not None:
                    if train_candidates >= max_documents:
                        break

                train_index = train_candidates
                train_candidates += 1

                if (
                    missing_validation_ratio > 0
                    or missing_test_ratio > 0
                ):
                    assigned_split = _stable_split(
                        text=text,
                        index=train_index,
                        seed=seed,
                        validation_ratio=missing_validation_ratio,
                        test_ratio=missing_test_ratio,
                    )
                else:
                    assigned_split = "train"

                encoded = text.encode("utf-8")
                split_hashes[assigned_split].update(
                    len(encoded).to_bytes(8, "little")
                )
                split_hashes[assigned_split].update(encoded)

                split_files[assigned_split].write(
                    json.dumps(text, ensure_ascii=False) + "\n"
                )

                split_counts[assigned_split] += 1
                total_documents += 1

                if (
                    assigned_split == "train"
                    and len(training_text) < tokenizer_training_documents
                    and training_characters < training_character_limit
                ):
                    remaining = (
                        training_character_limit - training_characters
                    )
                    sample = text[:remaining]

                    training_text.append(sample)
                    training_characters += len(sample)

        finally:
            for file in split_files.values():
                file.close()

        if split_counts["train"] == 0:
            raise ValueError(
                "No training documents remain after splitting."
            )

        if tokenizer is None:
            if not train_tokenizer:
                raise ValueError(
                    "Provide a tokenizer or set train_tokenizer=True."
                )

            tokenizer = MuntaiBPETokenizer(
                special_tokens=special_tokens or ["<|endoftext|>"]
            )

        if train_tokenizer:
            if not training_text:
                raise ValueError(
                    "No training text is available for tokenizer training."
                )

            tokenizer.train(
                text="\n".join(training_text),
                num_merges=num_merges,
                min_pair_count=min_pair_count,
            )

        # -----------------------------------------------------
        # 2. Fingerprint the source splits and tokenizer.
        # -----------------------------------------------------

        tokenizer_identity_path = (
            staging_dir / "_tokenizer_identity.json"
        )
        tokenizer.save(str(tokenizer_identity_path))
        tokenizer_hash = _sha256_file(tokenizer_identity_path)

        fingerprint_data = {
            "format_version": FORMAT_VERSION,
            "source_fingerprint": source_fingerprint,
            "split_hashes": {
                name: digest.hexdigest()
                for name, digest in split_hashes.items()
            },
            "split_counts": split_counts,
            "official_validation": official_validation,
            "official_test": official_test,
            "seed": seed,
            "validation_ratio": validation_ratio,
            "test_ratio": test_ratio,
            "min_text_length": min_text_length,
            "max_documents": max_documents,
            "tokenizer_sha256": tokenizer_hash,
            "target_shard_tokens": target_shard_tokens,
            "dtype": "uint16",
        }

        fingerprint_json = json.dumps(
            fingerprint_data,
            sort_keys=True,
            ensure_ascii=False,
        )

        fingerprint = hashlib.sha256(
            fingerprint_json.encode("utf-8")
        ).hexdigest()

        dataset_dir = output_dir / fingerprint
        manifest_path = dataset_dir / "manifest.json"

        # -----------------------------------------------------
        # 3. Check for an existing valid cache.
        # -----------------------------------------------------

        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as file:
                existing_manifest = json.load(file)

            if existing_manifest.get("fingerprint") == fingerprint:
                return {
                    "dataset_dir": str(dataset_dir),
                    "fingerprint": fingerprint,
                    "cache_hit": True,
                    "manifest": existing_manifest,
                    "tokenizer": tokenizer,
                }

        # -----------------------------------------------------
        # 4. Generate tokenized shards for every split.
        # -----------------------------------------------------

        dataset_dir.mkdir(parents=True, exist_ok=True)

        tokenizer_path = dataset_dir / "tokenizer.json"
        tokenizer.save(str(tokenizer_path))

        prepared_splits = {}

        for split, staging_path in split_paths.items():

            def read_documents(path=staging_path):
                with path.open("r", encoding="utf-8") as file:
                    for line in file:
                        yield json.loads(line)

            prepared_splits[split] = _write_split_shards(
                documents=read_documents(),
                split=split,
                tokenizer=tokenizer,
                output_dir=dataset_dir,
                target_shard_tokens=target_shard_tokens,
            )

        # -----------------------------------------------------
        # 5. Write the final manifest.
        # -----------------------------------------------------

        manifest = {
            "format_version": FORMAT_VERSION,
            "fingerprint": fingerprint,
            "fingerprint_inputs": fingerprint_data,
            "tokenizer": {
                "file": "tokenizer.json",
                "sha256": _sha256_file(tokenizer_path),
                "vocab_size": tokenizer.vocab_size,
                "eos_token_id": tokenizer.eos_token_id,
            },
            "splits": prepared_splits,
            "official_splits": {
                "validation": official_validation,
                "test": official_test,
            },
            "shard_dtype": "uint16",
            "document_index": "documents.jsonl",
        }

        _write_json(manifest_path, manifest)

        return {
            "dataset_dir": str(dataset_dir),
            "fingerprint": fingerprint,
            "cache_hit": False,
            "manifest": manifest,
            "tokenizer": tokenizer,
        }
