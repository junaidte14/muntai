
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    block_size: int = 256
    n_embd: int = 256
    n_layer: int = 4
    n_head: int = 4
    dropout: float = 0.1
    initializer_range: float = 0.02

    def __post_init__(self):
        for name in ("vocab_size", "block_size", "n_embd", "n_layer", "n_head"):
            if getattr(self, name) <= 0:
                raise ValueError(f"model.{name} must be positive.")

        if self.n_embd % self.n_head != 0:
            raise ValueError("model.n_embd must be divisible by model.n_head.")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("model.dropout must be in [0, 1).")

        if self.initializer_range <= 0:
            raise ValueError("model.initializer_range must be positive.")


@dataclass
class TokenizerConfig:
    backend: str = "junaid_bpe"
    pretrained_path: str | None = None
    train_new_tokenizer: bool = False
    vocab_size: int = 8192
    special_tokens: list[str] = field(
        default_factory=lambda: ["<|endoftext|>"]
    )
    eos_token: str = "<|endoftext|>"
    eos_token_id: int | None = None
    num_merges: int | None = None
    min_pair_count: int = 2

    def __post_init__(self):
        if self.backend not in {"junaid_bpe", "custom"}:
            raise ValueError(
                "tokenizer.backend must be 'junaid_bpe' or 'custom'."
            )

        if self.vocab_size <= 0:
            raise ValueError("tokenizer.vocab_size must be positive.")

        if not self.special_tokens:
            raise ValueError("tokenizer.special_tokens cannot be empty.")

        if self.eos_token not in self.special_tokens:
            raise ValueError(
                "tokenizer.eos_token must be included in special_tokens."
            )

        if self.num_merges is not None and self.num_merges < 0:
            raise ValueError("tokenizer.num_merges cannot be negative.")

        if self.min_pair_count < 1:
            raise ValueError("tokenizer.min_pair_count must be positive.")

        if self.pretrained_path and self.train_new_tokenizer:
            raise ValueError(
                "Choose pretrained_path or train_new_tokenizer, not both."
            )


@dataclass
class DatasetConfig:
    source: str = "huggingface"
    name: str = "roneneldan/TinyStories"
    revision: str | None = None
    dataset_config: str | None = None
    data_dir: str | None = None

    text_column: str = "text"

    train_split: str = "train"
    validation_split: str | None = "validation"
    test_split: str | None = None

    validation_ratio: float = 0.05
    test_ratio: float = 0.01

    seed: int = 42
    max_samples: int | None = None
    min_text_length: int = 1

    streaming: bool = False

    cache_dir: str | None = None
    output_dir: str = "./muntai_data"

    def __post_init__(self):
        if self.source not in {"huggingface", "local", "custom"}:
            raise ValueError(
                "dataset.source must be huggingface, local, or custom."
            )

        if not self.text_column:
            raise ValueError("dataset.text_column cannot be empty.")

        if not 0.0 <= self.validation_ratio < 1.0:
            raise ValueError(
                "dataset.validation_ratio must be in [0, 1)."
            )

        if not 0.0 <= self.test_ratio < 1.0:
            raise ValueError("dataset.test_ratio must be in [0, 1).")

        if self.validation_ratio + self.test_ratio >= 1.0:
            raise ValueError(
                "Validation and test ratios must sum to less than 1."
            )

        if self.max_samples is not None and self.max_samples <= 0:
            raise ValueError("dataset.max_samples must be positive.")

        if self.min_text_length < 0:
            raise ValueError("dataset.min_text_length cannot be negative.")

        if not self.output_dir:
            raise ValueError("dataset.output_dir cannot be empty.")


@dataclass
class TrainingConfig:
    steps: int = 10000
    batch_size: int | None = None

    learning_rate: float = 3e-4
    min_learning_rate_ratio: float = 0.1
    warmup_steps: int = 300

    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95

    gradient_clip: float = 1.0

    eval_interval: int = 500
    eval_batches: int = 10

    precision: str = "auto"
    device: str = "auto"

    seed: int = 42
    num_workers: int = 0
    log_interval: int = 10

    def __post_init__(self):
        if self.steps <= 0:
            raise ValueError("training.steps must be positive.")

        if self.batch_size is not None and self.batch_size <= 0:
            raise ValueError("training.batch_size must be positive.")

        if self.learning_rate <= 0:
            raise ValueError("training.learning_rate must be positive.")

        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError(
                "training.min_learning_rate_ratio must be in [0, 1]."
            )

        if self.warmup_steps < 0:
            raise ValueError("training.warmup_steps cannot be negative.")

        if self.weight_decay < 0:
            raise ValueError("training.weight_decay cannot be negative.")

        if not 0.0 <= self.beta1 < 1.0:
            raise ValueError("training.beta1 must be in [0, 1).")

        if not 0.0 <= self.beta2 < 1.0:
            raise ValueError("training.beta2 must be in [0, 1).")

        if self.gradient_clip < 0:
            raise ValueError("training.gradient_clip cannot be negative.")

        if self.eval_interval <= 0 or self.eval_batches <= 0:
            raise ValueError("Evaluation settings must be positive.")

        if self.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError("Unsupported training.precision.")

        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Unsupported training.device.")

        if self.num_workers < 0:
            raise ValueError("training.num_workers cannot be negative.")

        if self.log_interval <= 0:
            raise ValueError("training.log_interval must be positive.")


@dataclass
class CheckpointConfig:
    enabled: bool = True
    save_interval: int = 500
    save_latest: bool = True
    save_best: bool = True

    resume: bool = False
    resume_from: str | None = None

    keep_last_n: int | None = None

    def __post_init__(self):
        if self.save_interval <= 0:
            raise ValueError("checkpoint.save_interval must be positive.")

        if self.keep_last_n is not None and self.keep_last_n < 0:
            raise ValueError(
                "checkpoint.keep_last_n cannot be negative."
            )

        if self.resume_from and not self.resume:
            self.resume = True


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    output_dir: str = "./muntai_runs/default"
    experiment_name: str = "muntai_experiment"

    def __post_init__(self):
        if not self.output_dir:
            raise ValueError("output_dir cannot be empty.")

        if not self.experiment_name:
            raise ValueError("experiment_name cannot be empty.")

        self.output_dir = str(Path(self.output_dir).expanduser())

        self.validate()

    def validate(self):
        if not isinstance(self.model, ModelConfig):
            raise TypeError("model must be ModelConfig.")

        if not isinstance(self.tokenizer, TokenizerConfig):
            raise TypeError("tokenizer must be TokenizerConfig.")

        if not isinstance(self.dataset, DatasetConfig):
            raise TypeError("dataset must be DatasetConfig.")

        if not isinstance(self.training, TrainingConfig):
            raise TypeError("training must be TrainingConfig.")

        if not isinstance(self.checkpoint, CheckpointConfig):
            raise TypeError("checkpoint must be CheckpointConfig.")

        if self.tokenizer.train_new_tokenizer:
            if self.tokenizer.backend != "junaid_bpe":
                raise ValueError(
                    "Automatic tokenizer training currently requires "
                    "the junaid_bpe backend."
                )

        if self.dataset.source == "local" and not self.dataset.data_dir:
            raise ValueError(
                "dataset.data_dir is required for local datasets."
            )

        if self.dataset.source == "huggingface" and not self.dataset.name:
            raise ValueError(
                "dataset.name is required for Hugging Face datasets."
            )

        if self.dataset.streaming:
            raise ValueError(
                "Streaming is not supported by the current preparation "
                "pipeline."
            )

        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)

        data = self.to_dict()
        suffix = path.suffix.lower()

        if suffix == ".json":
            path.write_text(
                json.dumps(data, indent=4, ensure_ascii=False),
                encoding="utf-8",
            )

        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "YAML configuration requires PyYAML. "
                    "Install it with: pip install PyYAML"
                ) from exc

            path.write_text(
                yaml.safe_dump(
                    data,
                    sort_keys=False,
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )

        else:
            raise ValueError(
                "Configuration files must use .json, .yaml, or .yml."
            )

        return path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        if not isinstance(data, dict):
            raise TypeError("Configuration root must be a dictionary.")

        allowed = {
            item.name for item in fields(cls)
        }

        unknown = set(data) - allowed

        if unknown:
            raise ValueError(
                f"Unknown experiment configuration keys: {sorted(unknown)}"
            )

        nested_classes = {
            "model": ModelConfig,
            "tokenizer": TokenizerConfig,
            "dataset": DatasetConfig,
            "training": TrainingConfig,
            "checkpoint": CheckpointConfig,
        }

        values = dict(data)

        for key, nested_class in nested_classes.items():
            if key in values:
                nested_data = values[key]

                if isinstance(nested_data, dict):
                    values[key] = nested_class(**nested_data)
                elif not isinstance(nested_data, nested_class):
                    raise TypeError(
                        f"Configuration section '{key}' must be a "
                        "dictionary."
                    )

        return cls(**values)

    @classmethod
    def from_file(cls, path: str | Path) -> "ExperimentConfig":
        path = Path(path).expanduser()

        if not path.is_file():
            raise FileNotFoundError(
                f"Configuration file not found: {path}"
            )

        suffix = path.suffix.lower()
        content = path.read_text(encoding="utf-8")

        if suffix == ".json":
            data = json.loads(content)

        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "YAML configuration requires PyYAML. "
                    "Install it with: pip install PyYAML"
                ) from exc

            data = yaml.safe_load(content)

        else:
            raise ValueError(
                "Configuration files must use .json, .yaml, or .yml."
            )

        if data is None:
            raise ValueError("Configuration file is empty.")

        return cls.from_dict(data)
