
from abc import ABC, abstractmethod
from typing import Iterator


class DatasetSource(ABC):

    @abstractmethod
    def load(self, split: str = "train") -> Iterator[str]:
        raise NotImplementedError

    def load_splits(self) -> dict[str, Iterator[str]]:
        """
        Default implementation for sources that expose one split.

        Providers with native multiple splits should override this.
        """
        return {
            "train": self.load("train")
        }
