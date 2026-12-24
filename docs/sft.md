# Supervised fine-tuning (SFT)

Muntai SFT is a separate full-parameter fine-tuning path. It does not modify
`MuntaiTrainer` or the regular pretraining pipeline.

## Dataset format

The dataset directory contains:

```text
datasets/tool_use_v1/
    train.jsonl
    validation.jsonl
    test.jsonl
```

Each JSONL line contains exactly one `text` field. The text is formatted as:

```text
SYSTEM_INSTRUCTION
USER_REQUEST:
<request>

ASSISTANT_RESPONSE:
{"type":"tool_call","action_id":"...","arguments":{...}}
```

Supported response types:

- `tool_call`: `type`, `action_id`, `arguments`
- `final`: `type`, `content`
- `clarification`: `type`, `question`

The prompt is used as context. Only the assistant JSON response and its
end-of-sequence token contribute to the loss. If an example is longer than
the model context, Muntai truncates the left side of the user-request segment while preserving the full system
instruction and complete response. A response that cannot fit is rejected.

## Example

```python
from muntai import SFTConfig, SFTTrainer

config = SFTConfig(
    base_model_path=r"F:\models\muntai-pretrained\inference",
    dataset_dir=r"F:\projects\junaid\test-muntai\datasets\tool_use_v1",
    output_dir=r"F:\models\muntai-agentppa-sft",
    steps=200,
    batch_size=8,
    learning_rate=5e-5,
    warmup_steps=10,
    eval_interval=20,
    save_interval=50,
    precision="auto",
    device="auto",
    seed=42,
)

result = SFTTrainer(config).fit()
print(result)
```

`base_model_path` must be a local Muntai inference export containing
`config.json`, `model.safetensors`, and
`tokenizer/tinystories_tokenizer.json`.

The original base model is read-only. The SFT run writes:

```text
output_dir/
    sft_config.json
    sft_metadata.json
    metrics.json
    checkpoints/
        latest.pt
        best.pt
        step_*.pt
    inference/
        config.json
        model.safetensors
        tokenizer/
            tinystories_tokenizer.json
```

The model only proposes protocol-compliant JSON. It does not execute tools,
grant permissions, or approve actions. Agent-PPA must continue to validate
the action ID and arguments and enforce its own permission and human-approval
checks at runtime.

The inference export contains the best validation checkpoint, not necessarily
the final optimization step. The held-out test split is evaluated once after
best-checkpoint selection. For an interrupted run, call `fit(max_steps=N)`
with an absolute step number, then set `resume=True` and continue using the
same configuration and output directory.

This initial SFT implementation uses full-parameter fine-tuning. It does not
implement LoRA/PEFT, gradient accumulation, packing, or multi-GPU training.
