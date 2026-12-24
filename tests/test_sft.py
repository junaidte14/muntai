
import hashlib
import json
from pathlib import Path

import pytest
import torch

from muntai import Muntai
from muntai.export import export_inference_model
from muntai.model import GPTConfig, TinyGPT
from muntai.sft import ASSISTANT_MARKER, SFTConfig, SFTDataset, SFTTrainer
from muntai.tokenizers.bpe import MuntaiBPETokenizer


CURRENT_REQUEST_MARKER = "\nCURRENT_REQUEST:\n"


def make_record(request="hello", response=None, observation=None):
    if response is None:
        response = {"type": "final", "content": "hello"}

    text = "SYSTEM_INSTRUCTION\n"

    if observation is not None:
        text += f"TOOL_OBSERVATION:\n{observation}\n"

    text += (
        f"{CURRENT_REQUEST_MARKER}"
        f"{request}"
        f"{ASSISTANT_MARKER}"
        + json.dumps(response, separators=(",", ":"), ensure_ascii=False)
    )

    return {"text": text}


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def test_sft_config_json_round_trip(tmp_path):
    config = SFTConfig(
        base_model_path=str(tmp_path / "base"),
        dataset_dir=str(tmp_path / "data"),
        output_dir=str(tmp_path / "out"),
        steps=17,
        batch_size=2,
    )

    path = config.save(tmp_path / "sft_config.json")
    loaded = SFTConfig.from_file(path)

    assert loaded.to_dict() == config.to_dict()

    with pytest.raises(ValueError, match="Unknown SFT configuration keys"):
        SFTConfig.from_dict({
            "base_model_path": "a",
            "dataset_dir": "b",
            "output_dir": "c",
            "unknown_option": True,
        })


def test_completion_mask_has_no_prompt_gradient():
    logits = torch.randn(1, 5, 8, requires_grad=True)
    targets = torch.tensor([[1, 2, 3, 4, 5]])
    mask = torch.tensor([[False, False, True, True, True]])

    loss, count = SFTTrainer._masked_loss(logits, targets, mask)
    loss.backward()

    assert count.item() == 3

    assert torch.equal(
        logits.grad[:, :2],
        torch.zeros_like(logits.grad[:, :2]),
    )

    assert logits.grad[:, 2:].abs().sum().item() > 0


def _write_agent_dataset(directory, filename, count):
    records = []

    for index in range(count):
        response = {
            "type": "final",
            "content": f"Completed request number {index}.",
        }

        records.append(
            make_record(
                request=f"Please complete task {index}.",
                response=response,
            )
        )

    write_jsonl(directory / filename, records)


def test_end_to_end_full_parameter_sft_and_inference_export(tmp_path):
    project_root = Path(__file__).resolve().parents[1]

    tokenizer_asset = (
        project_root / "tokenizer" / "tinystories_tokenizer.json"
    )

    if not tokenizer_asset.is_file():
        pytest.skip("Repository tokenizer fixture is not present.")

    tokenizer = MuntaiBPETokenizer.from_file(tokenizer_asset)

    base_dir = tmp_path / "base_model"

    model_config = {
        "vocab_size": tokenizer.vocab_size,
        "block_size": 128,
        "n_embd": 16,
        "n_layer": 1,
        "n_head": 2,
        "dropout": 0.0,
        "initializer_range": 0.02,
    }

    base_model = TinyGPT(GPTConfig(**model_config))

    export_inference_model(
        model=base_model,
        model_config=model_config,
        tokenizer=tokenizer,
        output_dir=base_dir,
    )

    base_weights = {
        key: value.detach().clone()
        for key, value in base_model.state_dict().items()
    }

    dataset_dir = tmp_path / "dataset"

    _write_agent_dataset(dataset_dir, "train.jsonl", 4)
    _write_agent_dataset(dataset_dir, "validation.jsonl", 2)
    _write_agent_dataset(dataset_dir, "test.jsonl", 2)

    # Verify the generated records use the structured v2 protocol.
    train_dataset = SFTDataset(dataset_dir / "train.jsonl")

    assert len(train_dataset) == 4
    assert all(
        CURRENT_REQUEST_MARKER in example.prompt
        for example in train_dataset.examples
    )

    config = SFTConfig(
        base_model_path=str(base_dir),
        dataset_dir=str(dataset_dir),
        output_dir=str(tmp_path / "sft_run"),
        steps=2,
        batch_size=2,
        learning_rate=1e-4,
        warmup_steps=0,
        eval_interval=1,
        log_interval=1,
        save_interval=1,
        keep_last_n=1,
        precision="fp32",
        device="cpu",
        seed=13,
    )

    base_weights_path = base_dir / "model.safetensors"

    base_hash_before = hashlib.sha256(
        base_weights_path.read_bytes()
    ).hexdigest()

    # First run: train one step and pause.
    paused = SFTTrainer(config).fit(max_steps=1)

    assert paused["status"] == "PAUSED"
    assert paused["steps"] == 1

    # Second run: resume from the checkpoint and complete training.
    resume_config = SFTConfig(
        **{
            **config.to_dict(),
            "resume": True,
        }
    )

    result = SFTTrainer(resume_config).fit()

    base_hash_after = hashlib.sha256(
        base_weights_path.read_bytes()
    ).hexdigest()

    # Fine-tuning must not modify the original base model.
    assert base_hash_after == base_hash_before

    assert result["status"] == "COMPLETED"
    assert result["steps"] == 2
    assert result["test_metrics"]["examples"] == 2

    inference_dir = Path(result["inference_dir"])

    assert inference_dir.is_dir()
    assert (inference_dir / "model.safetensors").is_file()
    assert (inference_dir / "config.json").is_file()

    assert (
        Path(config.output_dir) / "checkpoints" / "best.pt"
    ).is_file()

    # Verify exported tokenizer compatibility.
    fine_tuned_tokenizer = MuntaiBPETokenizer.from_file(
        inference_dir / "tokenizer" / "tinystories_tokenizer.json"
    )

    assert fine_tuned_tokenizer.vocab_size == tokenizer.vocab_size

    # Verify that at least one model parameter changed.
    checkpoint = torch.load(
        Path(config.output_dir) / "checkpoints" / "best.pt",
        map_location="cpu",
        weights_only=False,
    )

    changed = any(
        not torch.equal(
            base_weights[key],
            checkpoint["model"][key],
        )
        for key in base_weights
    )

    assert changed, "SFT should update at least one pretrained model parameter."

    # Verify compatibility with the standard Muntai inference API.
    loaded = Muntai.from_pretrained(
        inference_dir,
        device="cpu",
    )

    generated = loaded.generate(
        "hello",
        max_new_tokens=2,
        temperature=1.0,
        top_k=5,
    )

    assert isinstance(generated, str)
