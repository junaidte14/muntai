
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

class PackedBinBatcher:
    """
    Memmap batcher for flat uint16 .bin files described by pack_manifest.json.

    Matches StoryBatcher's get_batch / close / state_dict contract so Trainer
    can consume frozen Stage 1 binaries without repacking.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        block_size: int,
        seed: int = 42,
        pad_token_id: int = 0,
    ):
        if block_size <= 0:
            raise ValueError("block_size must be positive.")

        self.manifest_path = Path(manifest_path).resolve()
        self.split = split
        self.block_size = block_size
        self.pad_token_id = pad_token_id

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        splits = manifest.get("splits", {})
        if split not in splits:
            raise KeyError(f"Split '{split}' not found in {self.manifest_path}")

        split_meta = splits[split]
        dtype_name = split_meta.get("dtype", manifest.get("dtype", "uint16"))
        self.dtype = np.dtype(dtype_name)

        raw_bin = Path(split_meta["bin_path"])
        bin_path = raw_bin if raw_bin.is_absolute() else (self.manifest_path.parent / raw_bin).resolve()
        if not bin_path.exists():
            fallback = self.manifest_path.parent / f"{split}.bin"
            if fallback.exists():
                bin_path = fallback.resolve()
            else:
                raise FileNotFoundError(f"Binary file not found: {bin_path}")

        self.bin_path = bin_path
        self.tokens = np.memmap(self.bin_path, dtype=self.dtype, mode="r")
        if len(self.tokens) <= self.block_size:
            raise ValueError(
                f"Split '{split}' has {len(self.tokens)} tokens, needs > block_size ({self.block_size})."
            )

        self.rng = np.random.default_rng(seed)

    def get_batch(
        self,
        batch_size: int,
        device: Optional[str | torch.device] = None,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        max_start = len(self.tokens) - self.block_size - 1
        starts = self.rng.integers(0, max_start + 1, size=batch_size)

        offsets = np.arange(self.block_size, dtype=np.int64)
        idx = starts[:, None] + offsets[None, :]

        x = np.array(self.tokens[idx], dtype=np.int64, copy=True)
        y = np.array(self.tokens[idx + 1], dtype=np.int64, copy=True)

        loss_mask = np.ones((batch_size, self.block_size), dtype=np.bool_)
        key_valid_mask = np.ones((batch_size, self.block_size), dtype=np.bool_)

        x_t = torch.from_numpy(x)
        y_t = torch.from_numpy(y)
        loss_t = torch.from_numpy(loss_mask)
        key_t = torch.from_numpy(key_valid_mask)

        if device is not None:
            x_t = x_t.to(device)
            y_t = y_t.to(device)
            loss_t = loss_t.to(device)
            key_t = key_t.to(device)

        return x_t, y_t, loss_t, key_t

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.block_size)

    def close(self) -> None:
        mmap_handle = getattr(self.tokens, "_mmap", None)
        if mmap_handle is not None and not mmap_handle.closed:
            mmap_handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def state_dict(self):
        return {
            "rng_state": self.rng.bit_generator.state,
            "block_size": self.block_size,
            "split": self.split,
        }

    def load_state_dict(self, state):
        if state["block_size"] != self.block_size:
            raise ValueError("Cannot restore batcher state: block_size mismatch.")
        if state["split"] != self.split:
            raise ValueError("Cannot restore batcher state: split mismatch.")
        self.rng.bit_generator.state = state["rng_state"]

class StoryBatcher:
    """
    Story-aware batch loader for Muntai tokenized datasets.

    Each training example comes from one document only.

    Returns:
        x:              [batch_size, block_size]
        y:              [batch_size, block_size]
        loss_mask:      [batch_size, block_size]
        key_valid_mask: [batch_size, block_size]
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str,
        block_size: int,
        seed: int = 42,
        pad_token_id: int = 0,
    ):
        if block_size <= 0:
            raise ValueError("block_size must be positive.")

        self.dataset_dir = Path(dataset_dir)
        self.split = split
        self.block_size = block_size
        self.pad_token_id = pad_token_id

        self.split_dir = self.dataset_dir / split
        self.index_path = self.split_dir / "documents.jsonl"

        if not self.split_dir.exists():
            raise FileNotFoundError(
                f"Split directory does not exist: {self.split_dir}"
            )

        if not self.index_path.exists():
            raise FileNotFoundError(
                f"Document index not found: {self.index_path}"
            )

        self.rng = np.random.default_rng(seed)

        self.documents = self._load_index()

        if not self.documents:
            raise ValueError(
                f"No usable documents found in split '{split}'."
            )

        self._shards = {}

    def _load_index(self):
        documents = []

        with self.index_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                record = json.loads(line)

                required = {"document", "shard", "offset", "length"}

                if not required.issubset(record):
                    raise ValueError(
                        f"Invalid index record at line {line_number}."
                    )

                if record["offset"] < 0 or record["length"] < 2:
                    raise ValueError(
                        f"Invalid document range at line {line_number}."
                    )

                shard_path = self.split_dir / record["shard"]

                if not shard_path.exists():
                    raise FileNotFoundError(
                        f"Shard does not exist: {shard_path}"
                    )

                documents.append(record)

        return documents

    def _get_shard(self, shard_name: str):
        if shard_name not in self._shards:
            shard_path = self.split_dir / shard_name

            self._shards[shard_name] = np.memmap(
                shard_path,
                dtype=np.uint16,
                mode="r",
            )

        return self._shards[shard_name]

    def _read_document(self, record):
        shard = self._get_shard(record["shard"])

        start = record["offset"]
        end = start + record["length"]

        if end > len(shard):
            raise ValueError(
                f"Document range exceeds shard size: "
                f"{record['shard']}"
            )

        # Copy into regular memory before converting to tensors.
        return np.array(shard[start:end], dtype=np.int64, copy=True)

    def _sample_document(self):
        index = int(
            self.rng.integers(0, len(self.documents))
        )

        record = self.documents[index]
        tokens = self._read_document(record)

        # A document contains at least two tokens:
        # input token(s) and at least one next-token target.
        if len(tokens) < 2:
            raise ValueError("Document is too short for next-token training.")

        required_length = self.block_size + 1

        if len(tokens) > required_length:
            max_start = len(tokens) - required_length

            start = int(
                self.rng.integers(0, max_start + 1)
            )

            tokens = tokens[start:start + required_length]

        return tokens

    def get_batch(
        self,
        batch_size: int,
        device: Optional[str | torch.device] = None,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        x = np.full(
            (batch_size, self.block_size),
            self.pad_token_id,
            dtype=np.int64,
        )

        y = np.full(
            (batch_size, self.block_size),
            self.pad_token_id,
            dtype=np.int64,
        )

        loss_mask = np.zeros(
            (batch_size, self.block_size),
            dtype=np.bool_,
        )

        key_valid_mask = np.zeros(
            (batch_size, self.block_size),
            dtype=np.bool_,
        )

        for row in range(batch_size):
            tokens = self._sample_document()

            input_tokens = tokens[:-1]
            target_tokens = tokens[1:]

            valid_length = min(
                len(input_tokens),
                self.block_size,
            )

            x[row, :valid_length] = input_tokens[:valid_length]
            y[row, :valid_length] = target_tokens[:valid_length]

            loss_mask[row, :valid_length] = True
            key_valid_mask[row, :valid_length] = True

        x_tensor = torch.from_numpy(x)
        y_tensor = torch.from_numpy(y)
        loss_tensor = torch.from_numpy(loss_mask)
        key_tensor = torch.from_numpy(key_valid_mask)

        if device is not None:
            x_tensor = x_tensor.to(device)
            y_tensor = y_tensor.to(device)
            loss_tensor = loss_tensor.to(device)
            key_tensor = key_tensor.to(device)

        return (
            x_tensor,
            y_tensor,
            loss_tensor,
            key_tensor,
        )

    def __len__(self):
        return len(self.documents)

    
    def close(self):
        """
        Close all memory-mapped shard files.

        Explicit closure is important on Windows, where open
        mappings can prevent temporary directories from being deleted.
        """
        for shard in self._shards.values():
            mmap_handle = getattr(shard, "_mmap", None)

            if mmap_handle is not None and not mmap_handle.closed:
                mmap_handle.close()

        self._shards.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def state_dict(self):
        """Capture the batcher's sampling state."""

        return {
            "rng_state": self.rng.bit_generator.state,
            "block_size": self.block_size,
            "split": self.split,
        }

    def load_state_dict(self, state):
        """Restore the batcher's sampling state."""

        if state["block_size"] != self.block_size:
            raise ValueError(
                "Cannot restore batcher state: block_size mismatch."
            )

        if state["split"] != self.split:
            raise ValueError(
                "Cannot restore batcher state: split mismatch."
            )

        self.rng.bit_generator.state = state["rng_state"]

