
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from muntai.checkpointing import CheckpointManager

from .optimizer import build_optimizer
from .scheduler import build_scheduler
from .precision import (
    resolve_device,
    resolve_precision,
    autocast_context,
    build_grad_scaler,
)


class Trainer:
    """Reusable autoregressive language-model training engine."""

    def __init__(
        self,
        model,
        train_batcher,
        validation_batcher,
        config,
        checkpoint_config=None,
        output_dir="outputs",
    ):
        self.config = config
        self.device = resolve_device(config)
        self.precision = resolve_precision(config, self.device)

        self.model = model.to(self.device)
        self.train_batcher = train_batcher
        self.validation_batcher = validation_batcher

        self.batch_size = config.batch_size or 32

        self.optimizer = build_optimizer(self.model, config)
        self.scheduler = build_scheduler(self.optimizer, config)
        self.scaler = build_grad_scaler(self.device, self.precision)

        self.history = {
            "step": [],
            "train_loss": [],
            "validation_loss": [],
            "learning_rate": [],
        }

        self.current_step = 0
        self.best_validation_loss = float("inf")

        self.checkpoint_config = checkpoint_config
        self.checkpoint_manager = None

        if checkpoint_config is not None:
            if checkpoint_config.resume and not checkpoint_config.enabled:
                raise ValueError(
                    "Cannot resume training when checkpointing is disabled."
                )

            if checkpoint_config.enabled:
                checkpoint_dir = Path(output_dir) / "checkpoints"

                self.checkpoint_manager = CheckpointManager(
                    output_dir=checkpoint_dir,
                    keep_last_n=checkpoint_config.keep_last_n,
                )

                if checkpoint_config.resume:
                    self._resume(checkpoint_config.resume_from)

    def _schedule_metadata(self):
        """Return settings that must remain unchanged when resuming."""

        return {
            "steps": self.config.steps,
            "warmup_steps": self.config.warmup_steps,
            "learning_rate": self.config.learning_rate,
            "min_learning_rate_ratio": self.config.min_learning_rate_ratio,
        }

    def _available_batchers(self):
        return {
            name: batcher
            for name, batcher in {
                "train": self.train_batcher,
                "validation": self.validation_batcher,
            }.items()
            if batcher is not None
        }

    def _capture_batcher_states(self):
        """Capture state only from batchers that support it."""

        states = {}

        for name, batcher in self._available_batchers().items():
            save_state = getattr(batcher, "state_dict", None)

            if callable(save_state):
                states[name] = save_state()

        return states

    def _resume(self, checkpoint_path):
        if not checkpoint_path:
            checkpoint_path = self.checkpoint_manager.latest_path

        result = self.checkpoint_manager.load(
            checkpoint_path=checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            batchers=self._available_batchers(),
            map_location="cpu",
            restore_rng=True,
            expected_metadata={
                "schedule": self._schedule_metadata(),
            },
        )

        self.current_step = result["step"]
        self.best_validation_loss = result["best_validation_loss"]
        self.history = result["history"]

        if self.current_step >= self.config.steps:
            raise ValueError(
                "Checkpoint has already reached the configured "
                "total training steps."
            )

        print(f"Resumed training from step {self.current_step}.")

    def _get_batch(self, batcher):
        return batcher.get_batch(
            batch_size=self.batch_size,
            device=self.device,
        )

    def _forward(self, x, key_valid_mask):
        return self.model(
            x,
            key_valid_mask=key_valid_mask,
        )

    @staticmethod
    def _masked_loss(logits, targets, loss_mask):
        if logits.ndim != 3:
            raise ValueError("Expected logits with shape (B, T, V).")

        if targets.shape != logits.shape[:2]:
            raise ValueError("Target dimensions do not match logits.")

        if loss_mask.shape != targets.shape:
            raise ValueError("Loss mask dimensions do not match targets.")

        valid_mask = loss_mask.reshape(-1).bool()
        valid_count = valid_mask.sum()

        if valid_count.item() == 0:
            raise ValueError("Batch contains no valid target tokens.")

        token_losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        )

        masked_losses = (
            token_losses * valid_mask.to(token_losses.dtype)
        )

        return masked_losses.sum() / valid_count, valid_count

    @torch.no_grad()
    def evaluate(self):
        if self.validation_batcher is None:
            return None

        was_training = self.model.training
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        try:
            for _ in range(self.config.eval_batches):
                x, y, loss_mask, key_valid_mask = self._get_batch(
                    self.validation_batcher
                )

                with autocast_context(self.device, self.precision):
                    logits = self._forward(x, key_valid_mask)
                    loss, token_count = self._masked_loss(
                        logits,
                        y,
                        loss_mask,
                    )

                count = token_count.item()
                total_loss += loss.item() * count
                total_tokens += count

        finally:
            self.model.train(was_training)

        if total_tokens == 0:
            raise RuntimeError(
                "Validation produced no supervised tokens."
            )

        return total_loss / total_tokens

    def _save_checkpoint(
        self,
        step,
        is_best=False,
        save_periodic=False,
    ):
        if self.checkpoint_manager is None:
            return

        cfg = self.checkpoint_config

        self.checkpoint_manager.save(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            step=step,
            best_validation_loss=self.best_validation_loss,
            history=self.history,
            is_best=is_best and cfg.save_best,
            save_latest=cfg.save_latest,
            save_periodic=save_periodic,
            batcher_states=self._capture_batcher_states(),
            metadata={
                "schedule": self._schedule_metadata(),
                "precision": self.precision,
                "device_type": self.device.type,
            },
        )

    def train(self, max_steps=None):
        """
        Train until config.steps or an optional interruption point.

        max_steps is an absolute global step, not an additional
        number of steps. It is useful for controlled interruption
        and resume testing.
        """

        final_step = self.config.steps

        if max_steps is not None:
            if max_steps <= self.current_step:
                raise ValueError(
                    "max_steps must be greater than the current step."
                )

            final_step = min(max_steps, self.config.steps)

        self.model.train()
        start_time = time.time()

        for step in range(self.current_step + 1, final_step + 1):
            self.optimizer.zero_grad(set_to_none=True)

            x, y, loss_mask, key_valid_mask = self._get_batch(
                self.train_batcher
            )

            with autocast_context(self.device, self.precision):
                logits = self._forward(x, key_valid_mask)
                loss, _ = self._masked_loss(logits, y, loss_mask)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at step {step}: "
                    f"{loss.item()}"
                )

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip,
            )

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            train_loss = loss.item()
            learning_rate = self.optimizer.param_groups[0]["lr"]

            self.current_step = step

            self.history["step"].append(step)
            self.history["train_loss"].append(train_loss)
            self.history["learning_rate"].append(learning_rate)

            is_best = False

            if (
                self.validation_batcher is not None
                and step % self.config.eval_interval == 0
            ):
                validation_loss = self.evaluate()

                self.history["validation_loss"].append(validation_loss)

                if validation_loss < self.best_validation_loss:
                    self.best_validation_loss = validation_loss
                    is_best = True

                print(
                    f"Step {step:>6} | "
                    f"Train loss: {train_loss:.4f} | "
                    f"Validation loss: {validation_loss:.4f} | "
                    f"LR: {learning_rate:.7f}"
                )

            elif step % self.config.log_interval == 0:
                print(
                    f"Step {step:>6} | "
                    f"Train loss: {train_loss:.4f} | "
                    f"LR: {learning_rate:.7f}"
                )

            if self.checkpoint_manager is not None:
                interval = self.checkpoint_config.save_interval

                save_periodic = (
                    interval > 0 and step % interval == 0
                )

                if is_best or save_periodic:
                    self._save_checkpoint(
                        step=step,
                        is_best=is_best,
                        save_periodic=save_periodic,
                    )

        # Save the interruption/final state even when it is not
        # a periodic checkpoint boundary.
        if self.checkpoint_manager is not None:
            self._save_checkpoint(
                step=self.current_step,
                save_periodic=False,
            )

        elapsed = time.time() - start_time

        print(
            "\nTRAINING PAUSED"
            if self.current_step < self.config.steps
            else "\nTRAINING COMPLETED"
        )
        print(f"Steps: {self.current_step}")
        print(f"Elapsed time: {elapsed:.2f} seconds")

        return self.history
