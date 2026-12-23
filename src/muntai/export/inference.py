
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file


def _model_config_dict(model_config):
    """Convert a model configuration into a plain dictionary."""
    if hasattr(model_config, "to_dict"):
        values = model_config.to_dict()
    elif hasattr(model_config, "__dataclass_fields__"):
        from dataclasses import asdict
        values = asdict(model_config)
    elif isinstance(model_config, dict):
        values = dict(model_config)
    else:
        raise TypeError(
            "model_config must be a dataclass, dictionary, or expose to_dict()."
        )

    required = (
        "vocab_size",
        "block_size",
        "n_embd",
        "n_layer",
        "n_head",
        "dropout",
        "initializer_range",
    )

    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"Missing model configuration fields: {missing}")

    return values


def _validate_model(model, expected_vocab_size):
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    embedding = getattr(model, "token_embedding", None)
    if embedding is not None and embedding.num_embeddings != expected_vocab_size:
        raise ValueError(
            "Model token embedding size does not match the configured vocabulary."
        )

    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter.detach()).all().item():
            raise ValueError(f"Model contains non-finite parameters: {name}")


def export_inference_model(
    model,
    model_config,
    tokenizer,
    output_dir,
    model_version="0.2.0",
    overwrite=False,
):
    """
    Export a trained Muntai model into the directory layout expected by
    Muntai.from_pretrained().

    Training checkpoints are deliberately not included.
    """
    output_dir = Path(output_dir)
    config = _model_config_dict(model_config)

    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Export directory is not empty: {output_dir}. "
            "Use overwrite=True to replace its contents."
        )

    tokenizer_vocab_size = int(tokenizer.vocab_size)
    if tokenizer_vocab_size != int(config["vocab_size"]):
        raise ValueError(
            "Tokenizer vocabulary size does not match model configuration: "
            f"{tokenizer_vocab_size} != {config['vocab_size']}"
        )

    eos_token_id = int(tokenizer.eos_token_id)
    if not 0 <= eos_token_id < tokenizer_vocab_size:
        raise ValueError("Tokenizer EOS token ID is outside the vocabulary.")

    _validate_model(model, int(config["vocab_size"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_dir = output_dir / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = tokenizer_dir / "tinystories_tokenizer.json"
    weights_path = output_dir / "model.safetensors"
    config_path = output_dir / "config.json"

    # Clone tensors to CPU so tied/shared parameters do not cause
    # safetensors shared-storage errors.
    state_dict = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in model.state_dict().items()
    }

    save_file(
        state_dict,
        str(weights_path),
        metadata={
            "format": "pt",
            "model_name": "Muntai",
            "model_version": str(model_version),
        },
    )

    tokenizer.save(str(tokenizer_path))

    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    inference_config = {
        "model_name": "Muntai",
        "model_type": "tiny_gpt",
        "model_version": str(model_version),
        "version": str(model_version),
        "architecture": "TinyGPT",
        **config,
        "tie_word_embeddings": True,
        "parameter_count": int(parameter_count),
        "eos_token": "<|endoftext|>",
        "eos_token_id": eos_token_id,
        "tokenizer": {
            "name": "junaid_bpe",
            "package": "junaid-bpe-tokenizer",
            "vocabulary_size": tokenizer_vocab_size,
            "tokenizer_file": "tokenizer/tinystories_tokenizer.json",
        },
        "tokenizer_file": "tokenizer/tinystories_tokenizer.json",
        "weight_format": "safetensors",
        "weight_file": "model.safetensors",
    }

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(inference_config, file, indent=4, ensure_ascii=False)
        file.write("\n")

    return output_dir
