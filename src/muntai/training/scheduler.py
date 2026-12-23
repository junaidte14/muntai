import math

import torch


def build_scheduler(optimizer, config):
    """
    Linear warmup followed by cosine decay.

    The learning rate reaches:
        config.learning_rate * config.min_lr_ratio

    at the final configured training step.
    """

    total_steps = config.steps
    warmup_steps = config.warmup_steps
    min_lr_ratio = config.min_learning_rate_ratio

    if total_steps <= 0:
        raise ValueError("Training steps must be positive.")

    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be between 0 and 1.")

    if warmup_steps < 0:
        raise ValueError("warmup_steps cannot be negative.")

    def lr_lambda(current_step):
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)

        if total_steps <= warmup_steps:
            return min_lr_ratio

        decay_steps = total_steps - warmup_steps
        progress = (current_step - warmup_steps) / decay_steps
        progress = min(max(progress, 0.0), 1.0)

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )