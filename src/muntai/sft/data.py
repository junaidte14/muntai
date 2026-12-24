from __future__ import annotations

import json
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


ASSISTANT_MARKER = "\n\nASSISTANT_RESPONSE:\n"
CURRENT_REQUEST_MARKER = "\nCURRENT_REQUEST:\n"
TOOL_OBSERVATION_MARKER = "\nTOOL_OBSERVATION:\n"
SUPPORTED_RESPONSE_TYPES = {"tool_call", "final", "clarification"}


@dataclass(frozen=True)
class SFTExample:
    prompt: str
    completion: str
    source_line: int


def validate_response_payload(completion: str, source: str = "example") -> dict:
    try:
        payload = json.loads(completion)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: assistant response is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"{source}: assistant response must be a JSON object.")

    response_type = payload.get("type")
    if response_type not in SUPPORTED_RESPONSE_TYPES:
        raise ValueError(
            f"{source}: unsupported response type {response_type!r}; "
            f"expected one of {sorted(SUPPORTED_RESPONSE_TYPES)}."
        )

    expected = {
        "tool_call": {"type", "action_id", "arguments"},
        "final": {"type", "content"},
        "clarification": {"type", "question"},
    }[response_type]
    if set(payload) != expected:
        raise ValueError(
            f"{source}: keys for {response_type!r} must be {sorted(expected)}, "
            f"received {sorted(payload)}."
        )

    if response_type == "tool_call":
        if not isinstance(payload["action_id"], str) or not payload["action_id"].strip():
            raise ValueError(f"{source}: tool_call.action_id must be a non-empty string.")
        if not isinstance(payload["arguments"], dict):
            raise ValueError(f"{source}: tool_call.arguments must be an object.")
    elif response_type == "final":
        if not isinstance(payload["content"], str) or not payload["content"].strip():
            raise ValueError(f"{source}: final.content must be a non-empty string.")
    else:
        if not isinstance(payload["question"], str) or not payload["question"].strip():
            raise ValueError(f"{source}: clarification.question must be a non-empty string.")
    return payload


class SFTDataset:
    """Load structured-v2 JSONL records with a single text field."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        if not self.path.is_file():
            raise FileNotFoundError(f"SFT dataset file not found: {self.path}")

        self.examples: list[SFTExample] = []
        seen = set()

        with self.path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                source = f"{self.path}:{line_number}"
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{source}: invalid JSONL record: {exc}") from exc

                if not isinstance(record, dict) or set(record) != {"text"}:
                    raise ValueError(f"{source}: each record must contain exactly one 'text' field.")
                text = record["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"{source}: text must be a non-empty string.")
                if text.count(ASSISTANT_MARKER) != 1:
                    raise ValueError(f"{source}: expected exactly one ASSISTANT_RESPONSE marker.")

                prompt, completion = text.split(ASSISTANT_MARKER, 1)
                prompt += ASSISTANT_MARKER
                completion = completion.strip()

                if CURRENT_REQUEST_MARKER not in prompt:
                    raise ValueError(f"{source}: missing CURRENT_REQUEST marker.")
                if prompt.count(CURRENT_REQUEST_MARKER) != 1:
                    raise ValueError(f"{source}: expected exactly one CURRENT_REQUEST marker.")
                if prompt.count(TOOL_OBSERVATION_MARKER) > 1:
                    raise ValueError(f"{source}: multiple TOOL_OBSERVATION markers are not supported.")

                current_pos = prompt.index(CURRENT_REQUEST_MARKER)
                observation_pos = (
                    prompt.index(TOOL_OBSERVATION_MARKER)
                    if TOOL_OBSERVATION_MARKER in prompt else -1
                )
                if observation_pos >= current_pos:
                    raise ValueError(f"{source}: TOOL_OBSERVATION must precede CURRENT_REQUEST.")

                prefix = prompt[:current_pos]
                request = prompt[current_pos + len(CURRENT_REQUEST_MARKER):-len(ASSISTANT_MARKER)]
                if not prefix.strip():
                    raise ValueError(f"{source}: system instruction is empty.")
                if not request.strip():
                    raise ValueError(f"{source}: current request is empty.")
                if observation_pos >= 0:
                    observation = prompt[
                        observation_pos + len(TOOL_OBSERVATION_MARKER):current_pos
                    ]
                    if not observation.strip():
                        raise ValueError(f"{source}: tool observation is empty.")
                if not completion:
                    raise ValueError(f"{source}: completion is empty.")

                validate_response_payload(completion, source)
                normalized = prompt + completion
                if normalized in seen:
                    raise ValueError(f"{source}: duplicate example within this split.")
                seen.add(normalized)
                self.examples.append(SFTExample(prompt, completion, line_number))

        if not self.examples:
            raise ValueError(f"SFT dataset contains no examples: {self.path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> SFTExample:
        return self.examples[index]


class SFTBatcher:
    """Completion-only causal-LM batcher for structured-v2 examples.

    The full prompt is encoded in one tokenizer call, matching inference-time
    prompt tokenization. The completion is encoded separately because it is
    the continuation generated after that prompt. No prompt or target is
    truncated. Total sequence length must be <= block_size + 1.
    """

    def __init__(self, dataset: SFTDataset, tokenizer, block_size: int, *, seed: int = 42):
        if block_size <= 0:
            raise ValueError("block_size must be positive.")
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.block_size = int(block_size)
        self.eos_token_id = int(tokenizer.eos_token_id)
        self.rng = np.random.default_rng(seed)
        self.truncated_prompts = 0

        if not 0 <= self.eos_token_id < int(tokenizer.vocab_size):
            raise ValueError("Tokenizer EOS ID is outside its vocabulary.")

        self.examples = []
        self.examples_with_observations = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.max_sequence_tokens = 0

        for example in dataset.examples:
            source = f"{dataset.path}:{example.source_line}"
            if not example.prompt.endswith(ASSISTANT_MARKER):
                raise ValueError(f"{source}: prompt must end with ASSISTANT_RESPONSE marker.")
            prompt_body = example.prompt[:-len(ASSISTANT_MARKER)]
            if prompt_body.count(CURRENT_REQUEST_MARKER) != 1:
                raise ValueError(f"{source}: expected exactly one CURRENT_REQUEST marker.")
            has_observation = TOOL_OBSERVATION_MARKER in prompt_body
            prompt_ids = self._encode_checked(example.prompt, source, "complete prompt")
            completion_ids = self._encode_checked(example.completion, source, "completion")

            if not prompt_ids:
                raise ValueError(f"{source}: prompt tokenized to empty.")
            if not completion_ids:
                raise ValueError(f"{source}: completion tokenized to empty.")
            if completion_ids[-1] != self.eos_token_id:
                completion_ids.append(self.eos_token_id)

            sequence_length = len(prompt_ids) + len(completion_ids)
            if sequence_length > self.block_size + 1:
                raise ValueError(
                    f"{source}: context overflow; prompt={len(prompt_ids)} tokens, "
                    f"completion+EOS={len(completion_ids)} tokens, total={sequence_length}, "
                    f"maximum={self.block_size + 1}. No content was truncated. "
                    "Shorten the example or use a model with a larger block_size."
                )

            self.examples.append({
                "tokens": np.asarray(prompt_ids + completion_ids, dtype=np.int64),
                "prompt_length": len(prompt_ids),
                "source_line": example.source_line,
                "has_observation": has_observation,
                "completion_length": len(completion_ids),
            })
            self.examples_with_observations += int(has_observation)
            self.total_prompt_tokens += len(prompt_ids)
            self.total_completion_tokens += len(completion_ids)
            self.max_sequence_tokens = max(self.max_sequence_tokens, sequence_length)

    def _encode_checked(self, text: str, source: str, field: str) -> list[int]:
        encoded = list(self.tokenizer.encode(text))
        if any(not isinstance(token, Integral) for token in encoded):
            raise TypeError(f"{source}: tokenizer returned non-integer IDs for {field}.")
        encoded = [int(token) for token in encoded]
        vocab_size = int(self.tokenizer.vocab_size)
        if any(token < 0 or token >= vocab_size for token in encoded):
            raise ValueError(f"{source}: tokenizer produced an out-of-range ID in {field}.")
        return encoded

    def __len__(self) -> int:
        return len(self.examples)

    def _collate(self, selected: Sequence[int], device=None):
        batch_size = len(selected)
        x = np.zeros((batch_size, self.block_size), dtype=np.int64)
        y = np.zeros((batch_size, self.block_size), dtype=np.int64)
        loss_mask = np.zeros((batch_size, self.block_size), dtype=np.bool_)
        key_valid_mask = np.zeros((batch_size, self.block_size), dtype=np.bool_)

        for row, index in enumerate(selected):
            item = self.examples[int(index)]
            tokens = item["tokens"]
            prompt_length = item["prompt_length"]
            input_tokens, target_tokens = tokens[:-1], tokens[1:]
            valid_length = len(input_tokens)
            if valid_length > self.block_size:
                raise RuntimeError("Internal error: sequence exceeds block_size.")
            x[row, :valid_length] = input_tokens
            y[row, :valid_length] = target_tokens
            key_valid_mask[row, :valid_length] = True

            first_completion_target = prompt_length - 1
            loss_mask[row, first_completion_target:valid_length] = True
            if not loss_mask[row].any():
                raise RuntimeError("An SFT example produced no supervised tokens.")

        tensors = (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(loss_mask),
            torch.from_numpy(key_valid_mask),
        )
        if device is not None:
            tensors = tuple(t.to(device) for t in tensors)
        return tensors

    def get_batch(self, batch_size: int, device=None):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        selected = self.rng.integers(0, len(self.examples), size=batch_size)
        return self._collate(selected, device=device)

    def get_eval_batch(self, start: int, batch_size: int, device=None):
        if start < 0 or batch_size <= 0:
            raise ValueError("Invalid evaluation batch range.")
        selected = list(range(start, min(start + batch_size, len(self.examples))))
        if not selected:
            raise IndexError("Evaluation batch starts beyond the dataset.")
        return self._collate(selected, device=device)

    def state_dict(self):
        return {
            "rng_state": self.rng.bit_generator.state,
            "block_size": self.block_size,
            "dataset_size": len(self.examples),
        }

    def load_state_dict(self, state):
        if state["block_size"] != self.block_size:
            raise ValueError("Cannot restore SFT batcher: block_size mismatch.")
        if state["dataset_size"] != len(self.examples):
            raise ValueError("Cannot restore SFT batcher: dataset size mismatch.")
        self.rng.bit_generator.state = state["rng_state"]
