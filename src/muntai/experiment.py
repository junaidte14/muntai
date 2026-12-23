
from __future__ import annotations

import hashlib
import json
import platform
import random
from copy import deepcopy
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import ExperimentConfig
from .data.batching import StoryBatcher
from .data.preparation import prepare_dataset
from .data.sources.huggingface import HuggingFaceDatasetSource
from .data.sources.local import LocalDatasetSource
from .evaluation.evaluator import Evaluator
from .export import export_inference_model
from .model import GPTConfig, TinyGPT
from .tokenizers.bpe import MuntaiBPETokenizer
from .training.trainer import Trainer


class MuntaiTrainer:

    def __init__(
        self,
        config: ExperimentConfig,
        dataset_source=None,
        tokenizer=None,
    ):
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig instance.")

        self.config = deepcopy(config)
        self.dataset_source = dataset_source
        self.tokenizer = tokenizer

        self.run_dir = Path(self.config.output_dir).expanduser()
        self.dataset_dir = None
        self.model = None
        self.trainer = None
        self.preparation_result = None

    # ---------------------------------------------------------
    # Reproducibility
    # ---------------------------------------------------------

    def _set_seed(self):
        seed = self.config.training.seed

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # ---------------------------------------------------------
    # Configuration and experiment metadata
    # ---------------------------------------------------------

    def _configuration_path(self):
        return self.run_dir / "config.json"

    def _validate_resume_configuration(self):
        if not self.config.checkpoint.resume:
            return

        saved_path = self._configuration_path()

        if not saved_path.is_file():
            raise FileNotFoundError(
                "Cannot resume this experiment because its original "
                f"configuration is missing: {saved_path}"
            )

        saved_config = ExperimentConfig.from_file(saved_path)

        current = self.config.to_dict()
        previous = saved_config.to_dict()

        # Resume flags and retention settings may legitimately change.
        # Model, tokenizer, dataset, and training schedule must remain
        # compatible with the checkpoint.
        sections = (
            "model",
            "tokenizer",
            "dataset",
            "training",
        )

        differences = [
            section
            for section in sections
            if current[section] != previous[section]
        ]

        if differences:
            raise ValueError(
                "Resume configuration differs from the original "
                f"experiment in: {', '.join(differences)}. "
                "Keep these settings unchanged when resuming."
            )

    def _package_version(self, package_name):
        try:
            return version(package_name)
        except PackageNotFoundError:
            return None

    def _write_metadata(self):
        metadata = {
            "experiment_name": self.config.experiment_name,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "muntai_version": self._package_version("muntai"),
            "tokenizer_package_version": self._package_version(
                "junaid-bpe-tokenizer"
            ),
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "CPU"
            ),
            "training_seed": self.config.training.seed,
            "dataset_seed": self.config.dataset.seed,
            "dataset_fingerprint": (
                self.preparation_result["fingerprint"]
                if self.preparation_result
                else None
            ),
            "dataset_cache_hit": (
                self.preparation_result["cache_hit"]
                if self.preparation_result
                else None
            ),
            "configuration": self.config.to_dict(),
        }

        path = self.run_dir / "run_metadata.json"

        path.write_text(
            json.dumps(metadata, indent=4, default=str),
            encoding="utf-8",
        )

        return path

    # ---------------------------------------------------------
    # Dataset source
    # ---------------------------------------------------------

    def _build_dataset_source(self):
        if self.dataset_source is not None:
            return self.dataset_source

        dataset_config = self.config.dataset

        if dataset_config.source == "huggingface":
            return HuggingFaceDatasetSource(
                dataset_name=dataset_config.name,
                text_column=dataset_config.text_column,
                dataset_config=dataset_config.dataset_config,
                revision=dataset_config.revision,
                cache_dir=dataset_config.cache_dir,
                max_samples=None,
            )

        if dataset_config.source == "local":
            return LocalDatasetSource(
                data_path=dataset_config.data_dir,
                text_column=dataset_config.text_column,
                max_samples=None,
            )

        if dataset_config.source == "custom":
            raise ValueError(
                "For dataset.source='custom', pass dataset_source="
                "to MuntaiTrainer."
            )

        raise ValueError(
            f"Unsupported dataset source: {dataset_config.source}"
        )

    # ---------------------------------------------------------
    # Tokenizer
    # ---------------------------------------------------------

    def _build_tokenizer(self):
        if self.tokenizer is not None:
            return self.tokenizer

        tokenizer_config = self.config.tokenizer

        if tokenizer_config.backend == "custom":
            raise ValueError(
                "For tokenizer.backend='custom', pass tokenizer="
                "to MuntaiTrainer."
            )

        if tokenizer_config.pretrained_path:
            return MuntaiBPETokenizer.from_file(
                tokenizer_config.pretrained_path,
                eos_token=tokenizer_config.eos_token,
            )

        if not tokenizer_config.train_new_tokenizer:
            raise ValueError(
                "Provide tokenizer.pretrained_path or set "
                "tokenizer.train_new_tokenizer=True."
            )

        return MuntaiBPETokenizer(
            special_tokens=tokenizer_config.special_tokens,
            eos_token=tokenizer_config.eos_token,
        )

    def _tokenizer_training_merges(self, tokenizer):
        configured = self.config.tokenizer.num_merges

        if configured is not None:
            return configured

        return max(
            0,
            self.config.tokenizer.vocab_size - tokenizer.vocab_size,
        )

    # ---------------------------------------------------------
    # Dataset preparation
    # ---------------------------------------------------------

    def _source_fingerprint(self):
        dataset_config = asdict(self.config.dataset)

        dataset_config.pop("output_dir", None)
        dataset_config.pop("cache_dir", None)

        serialized = json.dumps(
            dataset_config,
            sort_keys=True,
            default=str,
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def prepare(self):
        source = self._build_dataset_source()
        tokenizer = self._build_tokenizer()

        tokenizer_config = self.config.tokenizer
        dataset_config = self.config.dataset

        self.preparation_result = prepare_dataset(
            source=source,
            output_dir=Path(dataset_config.output_dir).expanduser(),
            tokenizer=tokenizer,
            train_tokenizer=tokenizer_config.train_new_tokenizer,
            special_tokens=tokenizer_config.special_tokens,
            num_merges=(
                self._tokenizer_training_merges(tokenizer)
                if tokenizer_config.train_new_tokenizer
                else tokenizer_config.num_merges
            ),
            min_pair_count=tokenizer_config.min_pair_count,
            validation_ratio=dataset_config.validation_ratio,
            test_ratio=dataset_config.test_ratio,
            seed=dataset_config.seed,
            min_text_length=dataset_config.min_text_length,
            max_documents=dataset_config.max_samples,
            source_fingerprint=self._source_fingerprint(),
        )

        self.dataset_dir = Path(
            self.preparation_result["dataset_dir"]
        )

        self.tokenizer = self.preparation_result["tokenizer"]

        return self.preparation_result

    # ---------------------------------------------------------
    # Model
    # ---------------------------------------------------------

    def _build_model(self):
        actual_vocab_size = self.tokenizer.vocab_size

        if self.config.tokenizer.train_new_tokenizer:
            self.config.model = replace(
                self.config.model,
                vocab_size=actual_vocab_size,
            )

        elif self.config.model.vocab_size != actual_vocab_size:
            raise ValueError(
                "Model/tokenizer vocabulary mismatch: "
                f"model={self.config.model.vocab_size}, "
                f"tokenizer={actual_vocab_size}."
            )

        if not 0 <= self.tokenizer.eos_token_id < actual_vocab_size:
            raise ValueError("Invalid tokenizer EOS token ID.")

        architecture_config = GPTConfig(
            **asdict(self.config.model)
        )

        self.model = TinyGPT(architecture_config)

        return self.model

    # ---------------------------------------------------------
    # Batchers
    # ---------------------------------------------------------

    def _split_document_count(self, split):
        manifest = self.preparation_result["manifest"]
        split_info = manifest.get("splits", {}).get(split, {})

        return int(split_info.get("documents", 0))

    def _build_batchers(self):
        training = self.config.training
        block_size = self.config.model.block_size
        eos_id = self.tokenizer.eos_token_id

        train = StoryBatcher(
            self.dataset_dir,
            "train",
            block_size,
            seed=training.seed,
            pad_token_id=eos_id,
        )

        validation = None
        test = None

        try:
            if self._split_document_count("validation") > 0:
                validation = StoryBatcher(
                    self.dataset_dir,
                    "validation",
                    block_size,
                    seed=training.seed + 1,
                    pad_token_id=eos_id,
                )

            if self._split_document_count("test") > 0:
                test = StoryBatcher(
                    self.dataset_dir,
                    "test",
                    block_size,
                    seed=training.seed + 2,
                    pad_token_id=eos_id,
                )

        except Exception:
            train.close()

            if validation is not None:
                validation.close()

            if test is not None:
                test.close()

            raise

        return train, validation, test

    # ---------------------------------------------------------
    # Training
    # ---------------------------------------------------------

    def fit(
        self,
        max_steps: int | None = None,
        export: bool = True,
        overwrite_export: bool = False,
    ) -> dict[str, Any]:

        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._validate_resume_configuration()
        self._set_seed()

        config_path = self._configuration_path()

        if not self.config.checkpoint.resume:
            self.config.save(config_path)

        preparation = self.prepare()

        # Save again after preparation because a newly trained tokenizer
        # may have changed the effective model vocabulary size.
        if not self.config.checkpoint.resume:
            self.config.save(config_path)

        self._write_metadata()

        model = self._build_model()

        train, validation, test = self._build_batchers()

        results = {
            "experiment_dir": str(self.run_dir),
            "dataset_dir": str(self.dataset_dir),
            "dataset_fingerprint": preparation["fingerprint"],
            "dataset_cache_hit": preparation["cache_hit"],
            "train_documents": self._split_document_count("train"),
            "validation_documents": self._split_document_count(
                "validation"
            ),
            "test_documents": self._split_document_count("test"),
            "history": None,
            "test_metrics": None,
            "inference_dir": None,
            "metadata_path": str(self.run_dir / "run_metadata.json"),
        }

        try:
            checkpoint_config = deepcopy(self.config.checkpoint)

            if checkpoint_config.keep_last_n is None:
                checkpoint_config.keep_last_n = 3

            self.trainer = Trainer(
                model=model,
                train_batcher=train,
                validation_batcher=validation,
                config=self.config.training,
                checkpoint_config=checkpoint_config,
                output_dir=self.run_dir,
            )

            history = self.trainer.train(max_steps=max_steps)
            results["history"] = history

            if test is not None:
                evaluator = Evaluator(
                    model=model,
                    batcher=test,
                    config=self.config.training,
                    batch_size=self.trainer.batch_size,
                    num_batches=self.config.training.eval_batches,
                )

                results["test_metrics"] = evaluator.evaluate()

            if export:
                inference_dir = self.run_dir / "inference"

                export_inference_model(
                    model=model,
                    model_config=self.config.model,
                    tokenizer=self.tokenizer,
                    output_dir=inference_dir,
                    overwrite=overwrite_export,
                )

                results["inference_dir"] = str(inference_dir)

            self._write_metadata()

            return results

        finally:
            train.close()

            if validation is not None:
                validation.close()

            if test is not None:
                test.close()
