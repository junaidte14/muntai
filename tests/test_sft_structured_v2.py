import json
from pathlib import Path

import pytest

from muntai.sft import (
    ASSISTANT_MARKER,
    CURRENT_REQUEST_MARKER,
    TOOL_OBSERVATION_MARKER,
    SFTBatcher,
    SFTDataset,
)


class CharacterTokenizer:
    vocab_size = 512
    eos_token_id = 0

    def encode(self, text):
        # A deterministic tokenizer for unit tests. The important assertion
        # is that the batcher passes the whole prompt in one encode call.
        return [ord(ch) + 1 for ch in text]

    def decode(self, ids):
        return "".join(chr(int(x) - 1) for x in ids if int(x) != 0)


class RecordingTokenizer(CharacterTokenizer):
    def __init__(self):
        self.calls = []

    def encode(self, text):
        self.calls.append(text)
        return super().encode(text)


def write_dataset(path: Path, examples):
    path.write_text(
        "".join(json.dumps({"text": x}, ensure_ascii=False) + "\n" for x in examples),
        encoding="utf-8",
    )


def record(request, target, observation=None):
    system = (
        "Use registered action names.\n"
        "Never invent arguments or execute tools."
    )
    if observation is None:
        prompt = system + CURRENT_REQUEST_MARKER + request + ASSISTANT_MARKER
    else:
        prompt = (
            system + TOOL_OBSERVATION_MARKER + observation
            + CURRENT_REQUEST_MARKER + request + ASSISTANT_MARKER
        )
    return prompt + json.dumps(target, separators=(",", ":"))


def test_structured_dataset_loads_plain_and_observation_records(tmp_path):
    path = tmp_path / "train.jsonl"
    write_dataset(path, [
        record("Calculate 2+2.", {"type": "tool_call", "action_id": "calculator", "arguments": {"expression": "2+2"}}),
        record("What did it return?", {"type": "final", "content": "It returned 4."}, "Calculator returned 4."),
    ])
    ds = SFTDataset(path)
    assert len(ds) == 2
    assert TOOL_OBSERVATION_MARKER in ds[1].prompt


def test_batcher_encodes_complete_prompt_in_one_call_and_masks_prompt(tmp_path):
    path = tmp_path / "train.jsonl"
    text = record("What is 2+2?", {"type": "final", "content": "4"})
    write_dataset(path, [text])
    ds = SFTDataset(path)
    tokenizer = RecordingTokenizer()
    batcher = SFTBatcher(ds, tokenizer, block_size=300)
    assert ds[0].prompt in tokenizer.calls
    x, y, loss_mask, key_mask = batcher.get_eval_batch(0, 1)
    prompt_len = len(tokenizer.encode(ds[0].prompt))
    assert not loss_mask[0, :prompt_len - 1].any()
    assert loss_mask[0, prompt_len - 1:].any()
    assert key_mask[0].any()


def test_observation_is_preserved_and_counted(tmp_path):
    path = tmp_path / "train.jsonl"
    text = record("Summarize it.", {"type": "final", "content": "Three results."}, "Search returned 3 results.")
    write_dataset(path, [text])
    batcher = SFTBatcher(SFTDataset(path), CharacterTokenizer(), block_size=300)
    assert batcher.examples_with_observations == 1


def test_context_overflow_is_rejected_not_truncated(tmp_path):
    path = tmp_path / "train.jsonl"
    text = record("x" * 100, {"type": "final", "content": "answer"})
    write_dataset(path, [text])
    with pytest.raises(ValueError, match="context overflow"):
        SFTBatcher(SFTDataset(path), CharacterTokenizer(), block_size=80)


def test_legacy_format_is_rejected(tmp_path):
    path = tmp_path / "train.jsonl"
    legacy = "System\nUSER_REQUEST:\nDo something" + ASSISTANT_MARKER
    write_dataset(path, [legacy + json.dumps({"type": "final", "content": "Done"})])
    with pytest.raises(ValueError, match="CURRENT_REQUEST"):
        SFTDataset(path)


def test_invalid_response_schema_is_rejected(tmp_path):
    path = tmp_path / "train.jsonl"
    text = record("Do it.", {"type": "tool_call", "action_id": "calculator", "arguments": []})
    write_dataset(path, [text])
    with pytest.raises(ValueError, match="arguments must be an object"):
        SFTDataset(path)
