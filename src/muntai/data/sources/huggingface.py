
from typing import Iterator

from datasets import Dataset, DatasetDict, load_dataset

from .base import DatasetSource


class HuggingFaceDatasetSource(DatasetSource):

    def __init__(
        self,
        dataset_name: str,
        text_column: str = "text",
        dataset_config: str | None = None,
        revision: str | None = None,
        cache_dir: str | None = None,
        max_samples: int | None = None,
    ):
        self.dataset_name = dataset_name
        self.text_column = text_column
        self.dataset_config = dataset_config
        self.revision = revision
        self.cache_dir = cache_dir
        self.max_samples = max_samples

    def _load_dataset(self):
        return load_dataset(
            path=self.dataset_name,
            name=self.dataset_config,
            revision=self.revision,
            cache_dir=self.cache_dir,
        )

    def _extract_documents(self, dataset) -> Iterator[str]:
        if self.text_column not in dataset.column_names:
            raise ValueError(
                f"Column '{self.text_column}' not found in "
                f"dataset '{self.dataset_name}'. "
                f"Available columns: {dataset.column_names}"
            )

        if self.max_samples is not None:
            count = min(self.max_samples, len(dataset))
            dataset = dataset.select(range(count))

        for row in dataset:
            text = row.get(self.text_column)

            if isinstance(text, str) and text.strip():
                yield text.strip()

    def load(self, split: str = "train") -> Iterator[str]:
        dataset = load_dataset(
            path=self.dataset_name,
            name=self.dataset_config,
            split=split,
            revision=self.revision,
            cache_dir=self.cache_dir,
        )

        yield from self._extract_documents(dataset)

    def load_splits(self) -> dict[str, Iterator[str]]:
        """
        Load all official splits exposed by the Hugging Face dataset.

        DatasetDict keys are retained, e.g. train, validation, test.
        A dataset without named splits is treated as a training dataset.
        """
        loaded = self._load_dataset()

        if isinstance(loaded, DatasetDict):
            datasets_by_split = dict(loaded)
        elif isinstance(loaded, Dataset):
            datasets_by_split = {"train": loaded}
        else:
            raise TypeError(
                f"Unexpected dataset type: {type(loaded).__name__}"
            )

        return {
            split: self._extract_documents(dataset)
            for split, dataset in datasets_by_split.items()
        }
