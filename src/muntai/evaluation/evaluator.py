
import time

import torch

from muntai.training.precision import (
    resolve_device,
    resolve_precision,
    autocast_context,
)

from .metrics import (
    masked_cross_entropy,
    calculate_perplexity,
)


class Evaluator:
    """
    Evaluate an autoregressive language model on a batcher.

    Expected batcher interface:
        get_batch(batch_size, device) ->
            x, y, loss_mask, key_valid_mask
    """

    def __init__(
        self,
        model,
        batcher,
        config,
        batch_size=None,
        num_batches=None,
    ):
        self.config = config
        self.model = model
        self.batcher = batcher

        self.device = resolve_device(config)
        self.precision = resolve_precision(
            config,
            self.device,
        )

        self.batch_size = (
            batch_size
            if batch_size is not None
            else config.batch_size or 32
        )

        self.num_batches = (
            num_batches
            if num_batches is not None
            else config.eval_batches
        )

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if self.num_batches <= 0:
            raise ValueError("num_batches must be positive.")

        self.model.to(self.device)

    @torch.no_grad()
    def evaluate(self):
        """Evaluate the model and return aggregate metrics."""

        was_training = self.model.training
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0
        completed_batches = 0

        start_time = time.perf_counter()

        try:
            for _ in range(self.num_batches):
                x, y, loss_mask, key_valid_mask = (
                    self.batcher.get_batch(
                        batch_size=self.batch_size,
                        device=self.device,
                    )
                )

                with autocast_context(
                    self.device,
                    self.precision,
                ):
                    logits = self.model(
                        x,
                        key_valid_mask=key_valid_mask,
                    )

                    loss, token_count = masked_cross_entropy(
                        logits,
                        y,
                        loss_mask,
                    )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Evaluation produced a non-finite loss."
                    )

                count = token_count.item()

                total_loss += loss.item() * count
                total_tokens += count
                completed_batches += 1

        finally:
            self.model.train(was_training)

        if total_tokens == 0:
            raise RuntimeError(
                "Evaluation produced no valid target tokens."
            )

        mean_loss = total_loss / total_tokens
        perplexity = calculate_perplexity(mean_loss)

        elapsed = time.perf_counter() - start_time

        return {
            "loss": mean_loss,
            "perplexity": perplexity,
            "valid_tokens": total_tokens,
            "batches": completed_batches,
            "elapsed_seconds": elapsed,
        }
