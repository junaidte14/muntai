
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


class CheckpointManager:
    """Save and restore complete training checkpoints safely."""

    FORMAT_VERSION = 2

    def __init__(self, output_dir, keep_last_n=3):
        if keep_last_n is not None and keep_last_n < 0:
            raise ValueError("keep_last_n cannot be negative.")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.keep_last_n = keep_last_n
        self.latest_path = self.output_dir / "latest.pt"
        self.best_path = self.output_dir / "best.pt"

    @staticmethod
    def _rng_state():
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state().cpu(),
        }

        if torch.cuda.is_available():
            state["cuda"] = [
                item.cpu() for item in torch.cuda.get_rng_state_all()
            ]

        return state

    @staticmethod
    def _restore_rng_state(state):
        required = {"python", "numpy", "torch"}
        missing = required.difference(state)

        if missing:
            raise ValueError(
                "Checkpoint is missing RNG state entries: "
                f"{sorted(missing)}"
            )

        random.setstate(state["python"])
        np.random.set_state(state["numpy"])

        torch_state = state["torch"].detach().cpu().to(torch.uint8)
        torch.set_rng_state(torch_state)

        if "cuda" in state and torch.cuda.is_available():
            cuda_states = [
                item.detach().cpu().to(torch.uint8)
                for item in state["cuda"]
            ]

            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)

    @staticmethod
    def _atomic_save(state, destination):
        """Write a checkpoint and atomically replace its destination."""

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                torch.save(state, temporary_file)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            temporary_path.replace(destination)

        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def save(
        self,
        model,
        optimizer,
        scheduler,
        scaler,
        step,
        best_validation_loss,
        history,
        is_best=False,
        save_latest=True,
        save_periodic=True,
        batcher_states=None,
        metadata=None,
    ):
        """Save model, optimization, RNG, batcher, and run state."""

        state = {
            "format_version": self.FORMAT_VERSION,
            "step": int(step),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_validation_loss": float(best_validation_loss),
            "history": history,
            "rng_state": self._rng_state(),
            "batcher_states": batcher_states or {},
            "metadata": metadata or {},
        }

        if save_latest:
            self._atomic_save(state, self.latest_path)

        if save_periodic:
            periodic_path = (
                self.output_dir / f"step_{step:08d}.pt"
            )
            self._atomic_save(state, periodic_path)
            self._apply_retention()

        if is_best:
            self._atomic_save(state, self.best_path)

    @staticmethod
    def _validate_checkpoint(state):
        if not isinstance(state, dict):
            raise ValueError("Invalid checkpoint: expected a dictionary.")

        version = state.get("format_version")

        if version != CheckpointManager.FORMAT_VERSION:
            raise ValueError(
                "Unsupported checkpoint format. "
                f"Expected version {CheckpointManager.FORMAT_VERSION}; "
                f"received {version}."
            )

        required = {
            "step",
            "model",
            "optimizer",
            "scheduler",
            "scaler",
            "best_validation_loss",
            "history",
            "rng_state",
        }

        missing = required.difference(state)

        if missing:
            raise ValueError(
                "Checkpoint is incomplete. Missing entries: "
                f"{sorted(missing)}"
            )

        if not isinstance(state["step"], int) or state["step"] < 0:
            raise ValueError("Checkpoint contains an invalid training step.")

        if not isinstance(state["metadata"], dict):
            raise ValueError("Checkpoint metadata must be a dictionary.")

    def load(
        self,
        checkpoint_path,
        model,
        optimizer=None,
        scheduler=None,
        scaler=None,
        batchers=None,
        map_location="cpu",
        restore_rng=True,
        expected_metadata=None,
    ):
        """
        Restore a checkpoint.

        Checkpoint tensors are initially loaded onto CPU. PyTorch then
        copies model and optimizer state into the supplied training objects.

        expected_metadata is checked before any training object is changed.
        """

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        # Keep RNG tensors on CPU. This is required by torch.set_rng_state.
        state = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        self._validate_checkpoint(state)

        saved_metadata = state.get("metadata", {})

        if expected_metadata is not None:
            for key, expected_value in expected_metadata.items():
                actual_value = saved_metadata.get(key)

                if actual_value != expected_value:
                    raise ValueError(
                        "Checkpoint metadata mismatch for "
                        f"'{key}'.\n"
                        f"Saved:   {actual_value}\n"
                        f"Current: {expected_value}"
                    )

        # Validate batcher compatibility before restoring model state.
        saved_batcher_states = state.get("batcher_states", {})

        if batchers is not None:
            for name, batcher in batchers.items():
                saved_batcher_state = saved_batcher_states.get(name)

                if saved_batcher_state is None:
                    continue

                if not callable(
                    getattr(batcher, "load_state_dict", None)
                ):
                    raise ValueError(
                        f"Batcher '{name}' has saved state but does not "
                        "implement load_state_dict()."
                    )

                if hasattr(batcher, "block_size"):
                    if (
                        saved_batcher_state.get("block_size")
                        != batcher.block_size
                    ):
                        raise ValueError(
                            f"Batcher '{name}' block_size mismatch."
                        )

                if hasattr(batcher, "split"):
                    if (
                        saved_batcher_state.get("split")
                        != batcher.split
                    ):
                        raise ValueError(
                            f"Batcher '{name}' split mismatch."
                        )

        # Restore training objects.
        model.load_state_dict(state["model"])

        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer"])

        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])

        if scaler is not None:
            scaler.load_state_dict(state["scaler"])

        if batchers is not None:
            for name, batcher in batchers.items():
                saved_batcher_state = saved_batcher_states.get(name)

                if saved_batcher_state is not None:
                    batcher.load_state_dict(saved_batcher_state)

        # Global RNG must be restored last. Object construction and state
        # loading must not consume randomness after this point.
        if restore_rng:
            self._restore_rng_state(state["rng_state"])

        return {
            "step": state["step"],
            "best_validation_loss": state["best_validation_loss"],
            "history": state["history"],
            "batcher_states": saved_batcher_states,
            "metadata": saved_metadata,
        }

    def _apply_retention(self):
        if self.keep_last_n is None:
            return

        checkpoints = sorted(
            self.output_dir.glob("step_*.pt"),
            key=lambda path: path.name,
        )

        if self.keep_last_n == 0:
            for path in checkpoints:
                path.unlink()
            return

        excess = len(checkpoints) - self.keep_last_n

        for path in checkpoints[:max(0, excess)]:
            path.unlink()
