from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence


class Tokenizer(ABC):
    """Common interface required by the Muntai training and inference code."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        pass

    @property
    @abstractmethod
    def eos_token_id(self) -> int:
        pass

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        pass

    @abstractmethod
    def decode(self, token_ids: Sequence[int]) -> str:
        pass

    @abstractmethod
    def save(self, path: str | Path) -> None:
        pass


class TokenizerAdapter(Tokenizer):
    """
    Adapts a tokenizer implementation to Muntai's common interface.

    Custom tokenizers can be integrated by providing an object with
    compatible encode, decode, vocabulary and EOS information.
    """

    def __init__(
        self,
        backend,
        eos_token: str = "<|endoftext|>",
    ):
        required_methods = ("encode", "decode", "save")

        for method in required_methods:
            if not callable(getattr(backend, method, None)):
                raise TypeError(
                    f"Tokenizer backend must implement '{method}()'."
                )

        self.backend = backend
        self.eos_token = eos_token

        special_ids = getattr(backend, "special_ids", None)

        if not isinstance(special_ids, dict):
            raise TypeError(
                "Tokenizer backend must expose a special_ids dictionary."
            )

        if eos_token not in special_ids:
            raise ValueError(
                f"EOS token {eos_token!r} is missing from tokenizer."
            )

        self._eos_token_id = int(special_ids[eos_token])

        vocabulary = getattr(backend, "vocab", None)

        if not isinstance(vocabulary, dict) or not vocabulary:
            raise TypeError(
                "Tokenizer backend must expose a non-empty vocab dictionary."
            )

        self._vocab_size = len(vocabulary)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eos_token_id(self) -> int:
        return self._eos_token_id

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("Tokenizer input must be a string.")

        return list(self.backend.encode(text))

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.backend.decode(list(token_ids))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.backend.save(str(path))

    def encode_ordinary(self, text: str) -> list[int]:
        method = getattr(self.backend, "encode_ordinary", None)

        if not callable(method):
            raise NotImplementedError(
                "This tokenizer does not support encode_ordinary()."
            )

        return list(method(text))
