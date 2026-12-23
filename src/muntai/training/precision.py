from contextlib import nullcontext

import torch


def resolve_device(config):
    """Resolve the requested execution device."""

    if config.device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if config.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but CUDA is not available."
            )

        return torch.device("cuda")

    if config.device == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Unsupported device: {config.device}")


def resolve_precision(config, device):
    """
    Resolve automatic precision.

    CPU execution uses FP32.
    CUDA prefers BF16 when supported, otherwise FP16.
    """

    requested = config.precision

    if requested == "auto":
        if device.type != "cuda":
            return "fp32"

        if torch.cuda.is_bf16_supported():
            return "bf16"

        return "fp16"

    if requested == "fp32":
        return "fp32"

    if requested == "bf16":
        if device.type != "cuda":
            raise ValueError("BF16 training currently requires CUDA.")

        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This CUDA device does not support BF16.")

        return "bf16"

    if requested == "fp16":
        if device.type != "cuda":
            raise ValueError("FP16 training currently requires CUDA.")

        return "fp16"

    raise ValueError(f"Unsupported precision: {requested}")


def autocast_context(device, precision):
    """Return the appropriate autocast context manager."""

    if precision == "fp32":
        return nullcontext()

    if precision == "bf16":
        dtype = torch.bfloat16
    elif precision == "fp16":
        dtype = torch.float16
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    return torch.autocast(
        device_type=device.type,
        dtype=dtype,
    )


def build_grad_scaler(device, precision):
    """
    Enable gradient scaling only for CUDA FP16.
    """

    enabled = (
        device.type == "cuda"
        and precision == "fp16"
    )

    return torch.amp.GradScaler(
        "cuda",
        enabled=enabled,
    )