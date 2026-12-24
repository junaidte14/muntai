from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from muntai.checkpointing import CheckpointManager
from muntai.export import export_inference_model
from muntai.model import GPTConfig, TinyGPT
from muntai.tokenizers.bpe import MuntaiBPETokenizer
from muntai.training.optimizer import build_optimizer
from muntai.training.precision import (
    autocast_context,
    build_grad_scaler,
    resolve_device,
    resolve_precision,
)
from muntai.training.scheduler import build_scheduler

from .config import SFTConfig
from .data import SFTBatcher, SFTDataset


_MODEL_CONFIG_KEYS = (
    "vocab_size",
    "block_size",
    "n_embd",
    "n_layer",
    "n_head",
    "dropout",
    "initializer_range",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_files(paths) -> str:
    digest = hashlib.sha256()
    for path in paths:
        path = Path(path)
        digest.update(path.name.encode("utf-8"))
        digest.update(_sha256_file(path).encode("ascii"))
    return digest.hexdigest()


class SFTTrainer:
    """Full-parameter supervised fine-tuning for exported Muntai models.

    The pretrained model and tokenizer remain unchanged on disk. Training
    creates a separate output directory containing checkpoints, metrics,
    and a new inference export with the updated full model weights.
    """

    def __init__(self, config: SFTConfig):
        if not isinstance(config, SFTConfig):
            raise TypeError("config must be an SFTConfig instance.")

        self.config = config
        self.base_dir = Path(config.base_model_path).expanduser()
        self.dataset_dir = Path(config.dataset_dir).expanduser()
        self.output_dir = Path(config.output_dir).expanduser()

        base_resolved = self.base_dir.resolve()
        output_resolved = self.output_dir.resolve()
        if output_resolved == base_resolved or base_resolved in output_resolved.parents:
            raise ValueError(
                "SFT output_dir must be separate from, and outside, the base model directory."
            )

        self.model = None
        self.tokenizer = None
        self.model_config = None
        self.device = None
        self.precision = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.train_batcher = None
        self.validation_batcher = None
        self.test_batcher = None
        self.checkpoint_manager = None

        self.current_step = 0
        self.best_validation_loss = float("inf")
        self.history = {
            "step": [],
            "train_loss": [],
            "validation_loss": [],
            "learning_rate": [],
        }

        self.base_fingerprint = None
        self.dataset_fingerprint = None

    def _set_seed(self):
        seed = self.config.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _resolve_base_files(self):
        if not self.base_dir.is_dir():
            raise FileNotFoundError(
                "base_model_path must be a local Muntai inference export "
                f"directory. Directory not found: {self.base_dir}"
            )

        config_path = self.base_dir / "config.json"
        weights_path = self.base_dir / "model.safetensors"
        tokenizer_path = self.base_dir / "tokenizer" / "tinystories_tokenizer.json"

        for path in (config_path, weights_path, tokenizer_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required base-model file not found: {path}")

        return config_path, weights_path, tokenizer_path

    def _load_base_model(self):
        config_path, weights_path, tokenizer_path = self._resolve_base_files()

        with config_path.open("r", encoding="utf-8") as file:
            base_config = json.load(file)

        if base_config.get("model_name") != "Muntai":
            raise ValueError("base_model_path is not a valid Muntai export.")

        missing = [key for key in _MODEL_CONFIG_KEYS if key not in base_config]
        if missing:
            raise ValueError(f"Base model config is missing fields: {missing}")

        self.model_config = {
            key: base_config[key]
            for key in _MODEL_CONFIG_KEYS
        }

        self.tokenizer = MuntaiBPETokenizer.from_file(
            tokenizer_path,
            eos_token=base_config.get("eos_token", "<|endoftext|>"),
        )

        if self.tokenizer.vocab_size != int(self.model_config["vocab_size"]):
            raise ValueError(
                "Base model/tokenizer vocabulary mismatch: "
                f"{self.model_config['vocab_size']} != {self.tokenizer.vocab_size}"
            )

        if (
            "eos_token_id" in base_config
            and int(base_config["eos_token_id"]) != self.tokenizer.eos_token_id
        ):
            raise ValueError("Base model config EOS ID does not match tokenizer.")

        self.model = TinyGPT(GPTConfig(**self.model_config))
        state_dict = load_file(str(weights_path), device="cpu")
        self.model.load_state_dict(state_dict, strict=True)

        self.base_fingerprint = _sha256_files(
            (config_path, weights_path, tokenizer_path)
        )

    def _load_datasets(self):
        train_path = self.dataset_dir / self.config.train_file
        validation_path = self.dataset_dir / self.config.validation_file

        train_dataset = SFTDataset(train_path)
        validation_dataset = SFTDataset(validation_path)

        test_dataset = None
        test_path = None
        if self.config.test_file:
            candidate = self.dataset_dir / self.config.test_file
            if candidate.is_file():
                test_path = candidate
                test_dataset = SFTDataset(candidate)

        fingerprint_paths = [train_path, validation_path]
        if test_path is not None:
            fingerprint_paths.append(test_path)
        self.dataset_fingerprint = _sha256_files(fingerprint_paths)

        block_size = int(self.model_config["block_size"])
        self.train_batcher = SFTBatcher(
            train_dataset,
            self.tokenizer,
            block_size,
            seed=self.config.seed,
        )
        self.validation_batcher = SFTBatcher(
            validation_dataset,
            self.tokenizer,
            block_size,
            seed=self.config.seed + 1,
        )
        if test_dataset is not None:
            self.test_batcher = SFTBatcher(
                test_dataset,
                self.tokenizer,
                block_size,
                seed=self.config.seed + 2,
            )

    def _schedule_metadata(self):
        return {
            "steps": self.config.steps,
            "warmup_steps": self.config.warmup_steps,
            "learning_rate": self.config.learning_rate,
            "min_learning_rate_ratio": self.config.min_learning_rate_ratio,
        }

    def _validate_resume_config(self):
        config_path = self.output_dir / "sft_config.json"

        if not self.config.resume:
            checkpoint_dir = self.output_dir / "checkpoints"
            if (
                (checkpoint_dir / "latest.pt").exists()
                or (checkpoint_dir / "best.pt").exists()
            ):
                raise FileExistsError(
                    "This output directory already contains SFT checkpoints. "
                    "Choose a new output_dir or set resume=True."
                )
            return

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume: original SFT config not found: {config_path}"
            )

        saved = SFTConfig.from_file(config_path).to_dict()
        current = self.config.to_dict()

        for key in ("resume", "resume_from"):
            saved.pop(key, None)
            current.pop(key, None)

        if saved != current:
            differences = sorted(
                key for key in set(saved) | set(current)
                if saved.get(key) != current.get(key)
            )
            raise ValueError(
                "SFT resume configuration differs from the original run: "
                + ", ".join(differences)
            )

    def _initialize_training(self):
        self.device = resolve_device(self.config)
        self.precision = resolve_precision(self.config, self.device)
        self.model.to(self.device)

        self.optimizer = build_optimizer(self.model, self.config)
        self.scheduler = build_scheduler(self.optimizer, self.config)
        self.scaler = build_grad_scaler(self.device, self.precision)

        self.checkpoint_manager = CheckpointManager(
            self.output_dir / "checkpoints",
            keep_last_n=self.config.keep_last_n,
        )

        if self.config.resume:
            self._resume()

    def _resume(self):
        checkpoint_path = self.config.resume_from
        if not checkpoint_path:
            checkpoint_path = self.checkpoint_manager.latest_path

        result = self.checkpoint_manager.load(
            checkpoint_path=checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            batchers={"train": self.train_batcher},
            map_location="cpu",
            restore_rng=True,
            expected_metadata={
                "schedule": self._schedule_metadata(),
                "base_model_sha256": self.base_fingerprint,
                "dataset_sha256": self.dataset_fingerprint,
            },
        )

        self.current_step = result["step"]
        self.best_validation_loss = result["best_validation_loss"]
        self.history = result["history"]

        if self.current_step >= self.config.steps:
            raise ValueError("Checkpoint has already reached configured SFT steps.")

        print(f"Resumed SFT from step {self.current_step}.")

    @staticmethod
    def _masked_loss(logits, targets, loss_mask):
        if logits.ndim != 3:
            raise ValueError("Expected logits with shape (B, T, V).")
        if targets.shape != logits.shape[:2] or loss_mask.shape != targets.shape:
            raise ValueError("SFT target or loss-mask dimensions do not match logits.")

        valid_mask = loss_mask.reshape(-1).bool()
        valid_count = valid_mask.sum()
        if valid_count.item() == 0:
            raise ValueError("SFT batch contains no supervised completion tokens.")

        token_losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        )
        loss = (
            token_losses * valid_mask.to(token_losses.dtype)
        ).sum() / valid_count
        return loss, valid_count

    @torch.no_grad()
    def _evaluate_batcher(self, batcher):
        if batcher is None:
            return None

        was_training = self.model.training
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        try:
            for start in range(0, len(batcher), self.config.batch_size):
                x, y, loss_mask, key_valid_mask = batcher.get_eval_batch(
                    start,
                    self.config.batch_size,
                    device=self.device,
                )
                with autocast_context(self.device, self.precision):
                    logits = self.model(x, key_valid_mask=key_valid_mask)
                    loss, token_count = self._masked_loss(logits, y, loss_mask)

                count = int(token_count.item())
                total_loss += float(loss.item()) * count
                total_tokens += count
        finally:
            self.model.train(was_training)

        if total_tokens == 0:
            raise RuntimeError("Evaluation produced no supervised completion tokens.")

        mean_loss = total_loss / total_tokens
        return {
            "loss": mean_loss,
            "perplexity": math.exp(mean_loss),
            "tokens": total_tokens,
            "examples": len(batcher),
        }

    def _save_checkpoint(self, *, is_best=False, save_periodic=False):
        self.checkpoint_manager.save(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            step=self.current_step,
            best_validation_loss=self.best_validation_loss,
            history=self.history,
            is_best=is_best,
            save_latest=True,
            save_periodic=save_periodic,
            batcher_states={"train": self.train_batcher.state_dict()},
            metadata={
                "schedule": self._schedule_metadata(),
                "base_model_sha256": self.base_fingerprint,
                "dataset_sha256": self.dataset_fingerprint,
                "precision": self.precision,
                "device_type": self.device.type,
            },
        )

    def _run_training(self, final_step: int):
        self.model.train()
        start_time = time.time()

        for step in range(self.current_step + 1, final_step + 1):
            self.optimizer.zero_grad(set_to_none=True)

            x, y, loss_mask, key_valid_mask = self.train_batcher.get_batch(
                self.config.batch_size,
                device=self.device,
            )

            with autocast_context(self.device, self.precision):
                logits = self.model(x, key_valid_mask=key_valid_mask)
                loss, _ = self._masked_loss(logits, y, loss_mask)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite SFT loss at step {step}: {loss.item()}"
                )

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)

            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip,
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            train_loss = float(loss.item())
            learning_rate = float(self.optimizer.param_groups[0]["lr"])
            self.current_step = step

            self.history["step"].append(step)
            self.history["train_loss"].append(train_loss)
            self.history["learning_rate"].append(learning_rate)

            is_best = False
            if step % self.config.eval_interval == 0 or step == final_step:
                validation = self._evaluate_batcher(self.validation_batcher)
                validation_loss = validation["loss"]
                self.history["validation_loss"].append(validation_loss)

                if validation_loss < self.best_validation_loss:
                    self.best_validation_loss = validation_loss
                    is_best = True

                print(
                    f"SFT step {step:>5} | "
                    f"train loss {train_loss:.4f} | "
                    f"validation loss {validation_loss:.4f} | "
                    f"LR {learning_rate:.8f}"
                )
            elif step % self.config.log_interval == 0:
                print(
                    f"SFT step {step:>5} | "
                    f"train loss {train_loss:.4f} | "
                    f"LR {learning_rate:.8f}"
                )

            periodic = step % self.config.save_interval == 0
            if is_best or periodic:
                self._save_checkpoint(
                    is_best=is_best,
                    save_periodic=periodic,
                )

        if self.current_step > 0:
            self._save_checkpoint()

        print(
            f"SFT training segment finished at step {self.current_step} "
            f"({time.time() - start_time:.2f}s)."
        )

    def fit(self, max_steps: int | None = None, export: bool = True) -> dict:
        """Run SFT. ``max_steps`` is an absolute step, useful for pause/resume."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._validate_resume_config()
        self._set_seed()

        self._load_base_model()
        self._load_datasets()

        self._initialize_training()

        if not self.config.resume:
            self.config.save(self.output_dir / "sft_config.json")

        if max_steps is not None:
            if max_steps <= self.current_step:
                raise ValueError("max_steps must be greater than current_step.")
            final_step = min(int(max_steps), self.config.steps)
        else:
            final_step = self.config.steps

        self._run_training(final_step)

        paused = self.current_step < self.config.steps
        result = {
            "status": "PAUSED" if paused else "COMPLETED",
            "steps": self.current_step,
            "configured_steps": self.config.steps,
            "best_validation_loss": self.best_validation_loss,
            "history": self.history,
            "base_model_path": str(self.base_dir),
            "output_dir": str(self.output_dir),
            "inference_dir": None,
            "test_metrics": None,
        }

        if paused:
            self._write_run_metadata(result)
            return result

        # Select the best validation checkpoint, not merely the final step.
        best_path = self.checkpoint_manager.best_path
        if not best_path.is_file():
            raise RuntimeError("No best validation checkpoint was saved.")
        best_state = torch.load(best_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(best_state["model"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        test_metrics = self._evaluate_batcher(self.test_batcher)
        result["test_metrics"] = test_metrics

        if export:
            inference_dir = self.output_dir / "inference"
            export_inference_model(
                model=self.model,
                model_config=self.model_config,
                tokenizer=self.tokenizer,
                output_dir=inference_dir,
                overwrite=True,
            )
            result["inference_dir"] = str(inference_dir)

        self._write_run_metadata(result)
        return result

    def _write_run_metadata(self, result):
        metadata = {
            "sft_config": self.config.to_dict(),
            "base_model_path": str(self.base_dir),
            "base_model_sha256": self.base_fingerprint,
            "dataset_dir": str(self.dataset_dir),
            "dataset_sha256": self.dataset_fingerprint,
            "model_config": self.model_config,
            "tokenizer_vocab_size": (
                self.tokenizer.vocab_size if self.tokenizer is not None else None
            ),
            "eos_token_id": (
                self.tokenizer.eos_token_id if self.tokenizer is not None else None
            ),
            "truncated_train_prompts": (
                self.train_batcher.truncated_prompts
                if self.train_batcher is not None else None
            ),
            "truncated_validation_prompts": (
                self.validation_batcher.truncated_prompts
                if self.validation_batcher is not None else None
            ),
            "result": result,
        }

        (self.output_dir / "sft_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        (self.output_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "status": result["status"],
                    "steps": result["steps"],
                    "best_validation_loss": result["best_validation_loss"],
                    "test_metrics": result["test_metrics"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
