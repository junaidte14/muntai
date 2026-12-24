from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class SFTConfig:
    """Configuration for full-parameter supervised fine-tuning.

    ``base_model_path`` must point to a local Muntai inference export
    containing config.json, model.safetensors, and tokenizer/.
    ``dataset_dir`` must contain train.jsonl and validation.jsonl;
    test.jsonl is optional.
    """

    base_model_path: str
    dataset_dir: str
    output_dir: str

    train_file: str = "train.jsonl"
    validation_file: str = "validation.jsonl"
    test_file: str | None = "test.jsonl"

    steps: int = 200
    batch_size: int = 8
    learning_rate: float = 5e-5
    min_learning_rate_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    gradient_clip: float = 1.0

    eval_interval: int = 20
    log_interval: int = 10
    save_interval: int = 50
    keep_last_n: int | None = 3

    precision: str = "auto"
    device: str = "auto"
    seed: int = 42

    resume: bool = False
    resume_from: str | None = None

    def __post_init__(self):
        for name in ("base_model_path", "dataset_dir", "output_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty path.")

        self.base_model_path = str(Path(self.base_model_path).expanduser())
        self.dataset_dir = str(Path(self.dataset_dir).expanduser())
        self.output_dir = str(Path(self.output_dir).expanduser())

        for name in ("train_file", "validation_file"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty filename.")

        if self.test_file is not None:
            if not isinstance(self.test_file, str) or not self.test_file.strip():
                raise ValueError("test_file must be None or a non-empty filename.")

        if self.steps <= 0:
            raise ValueError("steps must be positive.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError("min_learning_rate_ratio must be in [0, 1].")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative.")
        if not 0.0 <= self.beta1 < 1.0:
            raise ValueError("beta1 must be in [0, 1).")
        if not 0.0 <= self.beta2 < 1.0:
            raise ValueError("beta2 must be in [0, 1).")
        if self.gradient_clip < 0:
            raise ValueError("gradient_clip cannot be negative.")

        for name in ("eval_interval", "log_interval", "save_interval"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")

        if self.keep_last_n is not None and self.keep_last_n < 0:
            raise ValueError("keep_last_n cannot be negative.")

        if self.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError("precision must be auto, fp32, fp16, or bf16.")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda.")

        if self.resume_from and not self.resume:
            self.resume = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()
        if suffix == ".json":
            path.write_text(
                json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError("YAML configuration requires PyYAML.") from exc
            path.write_text(
                yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        else:
            raise ValueError("SFT configuration must use .json, .yaml, or .yml.")
        return path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SFTConfig":
        if not isinstance(data, dict):
            raise TypeError("SFT configuration must be a dictionary.")
        allowed = {item.name for item in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown SFT configuration keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_file(cls, path: str | Path) -> "SFTConfig":
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"SFT configuration not found: {path}")
        content = path.read_text(encoding="utf-8")
        suffix = path.suffix.lower()
        if suffix == ".json":
            data = json.loads(content)
        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError("YAML configuration requires PyYAML.") from exc
            data = yaml.safe_load(content)
        else:
            raise ValueError("SFT configuration must use .json, .yaml, or .yml.")
        if data is None:
            raise ValueError("SFT configuration file is empty.")
        return cls.from_dict(data)
