import json
from pathlib import Path
from typing import Iterator
from datasets import load_from_disk
from .base import DatasetSource

class LocalDatasetSource(DatasetSource):
    """Load text documents from local files or saved datasets."""

    SUPPORTED_EXTENSIONS = {".txt", ".json", ".jsonl"}

    def __init__(
        self,
        data_path: str | Path,
        text_column: str = "text",
        max_samples: int | None = None,
    ):
        self.data_path = Path(data_path).expanduser()
        self.text_column = text_column
        self.max_samples = max_samples

        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Dataset path not found: {self.data_path}"
            )

    def load(self, split: str = "train") -> Iterator[str]:

        path = self.data_path

        if path.is_dir():

            # A saved Hugging Face dataset.
            if (path / "dataset_info.json").exists() or (
                path / "state.json"
            ).exists():
                yield from self._load_saved_dataset(path, split)
                return

            # A directory of supported text files.
            files = sorted(
                file for file in path.rglob("*")
                if file.is_file()
                and file.suffix.lower() in self.SUPPORTED_EXTENSIONS
            )

            if not files:
                raise ValueError(
                    f"No supported dataset files found in {path}"
                )

        else:
            files = [path]

        count = 0

        for file_path in files:
            for text in self._read_file(file_path):

                if self.max_samples is not None:
                    if count >= self.max_samples:
                        return

                if text.strip():
                    yield text
                    count += 1

    def _read_file(self, path: Path) -> Iterator[str]:

        extension = path.suffix.lower()

        if extension == ".txt":
            with path.open("r", encoding="utf-8") as file:
                for line in file:
                    text = line.strip()

                    if text:
                        yield text

        elif extension == ".jsonl":
            with path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):

                    if not line.strip():
                        continue

                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSONL at {path}:{line_number}"
                        ) from exc

                    text = self._extract_text(record)

                    if text is not None:
                        yield text

        elif extension == ".json":

            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, dict):
                data = data.get("data", [data])

            if not isinstance(data, list):
                raise ValueError(
                    f"Expected a JSON list or object in {path}"
                )

            for record in data:
                text = self._extract_text(record)

                if text is not None:
                    yield text

        else:
            raise ValueError(
                f"Unsupported dataset extension: {extension}"
            )

    def _extract_text(self, record) -> str | None:

        if isinstance(record, str):
            return record

        if not isinstance(record, dict):
            return None

        text = record.get(self.text_column)

        if isinstance(text, str) and text.strip():
            return text

        return None

    def _load_saved_dataset(
        self,
        path: Path,
        split: str,
    ) -> Iterator[str]:

        dataset = load_from_disk(str(path))

        if hasattr(dataset, "keys"):
            if split not in dataset:
                raise ValueError(
                    f"Split '{split}' not found. "
                    f"Available splits: {list(dataset.keys())}"
                )

            dataset = dataset[split]

        if self.text_column not in dataset.column_names:
            raise ValueError(
                f"Column '{self.text_column}' not found. "
                f"Available columns: {dataset.column_names}"
            )

        limit = (
            len(dataset)
            if self.max_samples is None
            else min(self.max_samples, len(dataset))
        )

        for index in range(limit):
            text = dataset[index].get(self.text_column)

            if isinstance(text, str) and text.strip():
                yield text


    def load_splits(self) -> dict[str, Iterator[str]]:
        """
        Recognize a directory organized into official splits:

            dataset/
                train/
                validation/
                test/

        If no split directories exist, treat the source as training data.
        """
        root = Path(self.data_path)

        if root.is_dir():
            split_names = ("train", "validation", "test")

            available = {
                split: root / split
                for split in split_names
                if (root / split).is_dir()
            }

            if available:
                return {
                    split: LocalDatasetSource(
                        data_path=str(path),
                        text_column=self.text_column,
                        max_samples=self.max_samples,
                    ).load("train")
                    for split, path in available.items()
                }

        return {
            "train": self.load("train")
        }
