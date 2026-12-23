
import math

import torch
import torch.nn.functional as F


def masked_cross_entropy(logits, targets, loss_mask):
    """
    Calculate cross-entropy using only valid target positions.

    Args:
        logits: (batch, sequence_length, vocabulary_size)
        targets: (batch, sequence_length)
        loss_mask: (batch, sequence_length)

    Returns:
        mean_loss, valid_token_count
    """

    if logits.ndim != 3:
        raise ValueError("logits must have shape (B, T, V).")

    if targets.shape != logits.shape[:2]:
        raise ValueError("Target shape does not match logits.")

    if loss_mask.shape != targets.shape:
        raise ValueError("Loss mask shape does not match targets.")

    valid_mask = loss_mask.reshape(-1).bool()
    valid_count = valid_mask.sum()

    if valid_count.item() == 0:
        raise ValueError("No valid target tokens were supplied.")

    losses = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    )

    loss = (
        losses * valid_mask.to(losses.dtype)
    ).sum() / valid_count

    return loss, valid_count


def calculate_perplexity(loss):
    """Convert mean token-level cross-entropy into perplexity."""

    loss_value = float(loss)

    try:
        return math.exp(loss_value)
    except OverflowError:
        return float("inf")
