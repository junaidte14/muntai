from pathlib import Path
from junaid_bpe import BPETokenizer
from .base import TokenizerAdapter

class MuntaiBPETokenizer(TokenizerAdapter):
    """Muntai adapter for the junaid-bpe-tokenizer implementation."""

    def __init__(
        self,
        special_tokens: list[str] | None = None,
        eos_token: str = "<|endoftext|>",
    ):
        if special_tokens is None:
            special_tokens = [eos_token]

        if eos_token not in special_tokens:
            raise ValueError(
                f"EOS token {eos_token!r} must be included in special_tokens."
            )

        backend = BPETokenizer(special_tokens=special_tokens)

        super().__init__(
            backend=backend,
            eos_token=eos_token,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        eos_token: str = "<|endoftext|>",
    ) -> "MuntaiBPETokenizer":

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Tokenizer artifact not found: {path}"
            )

        # The artifact stores its own special-token definitions.
        backend = BPETokenizer(special_tokens=[eos_token])
        backend.load(str(path))

        instance = cls.__new__(cls)

        TokenizerAdapter.__init__(
            instance,
            backend=backend,
            eos_token=eos_token,
        )

        return instance

    def train(
        self,
        text: str,
        num_merges: int,
        min_pair_count: int = 2,
    ) -> None:

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Tokenizer training text cannot be empty.")

        if num_merges < 0:
            raise ValueError("num_merges cannot be negative.")

        if min_pair_count < 1:
            raise ValueError("min_pair_count must be at least 1.")

        self.backend.train(
            text=text,
            num_merges=num_merges,
            min_count=min_pair_count,
        )

        # Refresh vocabulary size after training.
        self._vocab_size = len(self.backend.vocab)
