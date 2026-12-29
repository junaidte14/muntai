import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from junaid_bpe import BPETokenizer

from .model import GPTConfig, TinyGPT
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

def _resolve_device(device=None):
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def _resolve_model_files(
    model_path,
    revision="main",
    token=None,
):
    """
    Resolve model assets from either a local directory
    or a Hugging Face repository.

    Supports both tokenizer layouts:

    New:
        tokenizer.json

    Legacy:
        tokenizer/tinystories_tokenizer.json
    """

    model_path = str(model_path)
    local_path = Path(model_path).expanduser()

    # ----------------------------------------------------
    # LOCAL MODEL DIRECTORY
    # ----------------------------------------------------

    if local_path.is_dir():

        root_tokenizer = local_path / "tokenizer.json"

        legacy_tokenizer = (
            local_path
            / "tokenizer"
            / "tinystories_tokenizer.json"
        )

        if root_tokenizer.is_file():
            tokenizer_path = root_tokenizer
        elif legacy_tokenizer.is_file():
            tokenizer_path = legacy_tokenizer
        else:
            tokenizer_path = root_tokenizer

        return {
            "config": local_path / "config.json",
            "weights": local_path / "model.safetensors",
            "tokenizer": tokenizer_path,
        }

    # ----------------------------------------------------
    # HUGGING FACE MODEL REPOSITORY
    # ----------------------------------------------------

    config_path = Path(
        hf_hub_download(
            repo_id=model_path,
            filename="config.json",
            revision=revision,
            token=token,
        )
    )

    weights_path = Path(
        hf_hub_download(
            repo_id=model_path,
            filename="model.safetensors",
            revision=revision,
            token=token,
        )
    )

    # Prefer the new root-level tokenizer.
    try:
        tokenizer_path = Path(
            hf_hub_download(
                repo_id=model_path,
                filename="tokenizer.json",
                revision=revision,
                token=token,
            )
        )

    except EntryNotFoundError:

        # Fall back to the legacy tokenizer location.
        tokenizer_path = Path(
            hf_hub_download(
                repo_id=model_path,
                filename="tokenizer/tinystories_tokenizer.json",
                revision=revision,
                token=token,
            )
        )

    return {
        "config": config_path,
        "weights": weights_path,
        "tokenizer": tokenizer_path,
    }

class Muntai:

    def __init__(self, model, tokenizer, config, device):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device

    def to(self, device):
        target = torch.device(device)
        self.model.to(target)
        self.device = target
        return self
    
    @classmethod
    def from_pretrained(
        cls,
        model_path,
        device=None,
        revision="main",
        token=None,
    ):

        files = _resolve_model_files(
            model_path=model_path,
            revision=revision,
            token=token,
        )

        config_path = files["config"]
        weights_path = files["weights"]
        tokenizer_path = files["tokenizer"]

        # ----------------------------------------------------
        # CHECK REQUIRED FILES
        # ----------------------------------------------------

        required_files = [
            config_path,
            weights_path,
            tokenizer_path,
        ]

        for path in required_files:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required model file not found: {path}"
                )

        # ----------------------------------------------------
        # LOAD CONFIGURATION
        # ----------------------------------------------------

        with config_path.open("r", encoding="utf-8") as file:
            config_data = json.load(file)

        # ----------------------------------------------------
        # SELECT DEVICE
        # ----------------------------------------------------

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        device = torch.device(device)

        # ----------------------------------------------------
        # INITIALIZE ARCHITECTURE
        # ----------------------------------------------------

        model_config = GPTConfig(
            vocab_size=config_data["vocab_size"],
            block_size=config_data["block_size"],
            n_embd=config_data["n_embd"],
            n_layer=config_data["n_layer"],
            n_head=config_data["n_head"],
            dropout=config_data["dropout"],
            initializer_range=config_data["initializer_range"],
        )

        model = TinyGPT(model_config)

        # ----------------------------------------------------
        # LOAD TRAINED WEIGHTS
        # ----------------------------------------------------

        state_dict = load_file(
            str(weights_path),
            device="cpu",
        )

        model.load_state_dict(
            state_dict,
            strict=True,
        )

        model.to(device)
        model.eval()

        # ----------------------------------------------------
        # LOAD TOKENIZER
        # ----------------------------------------------------

        tokenizer = BPETokenizer(
            special_tokens=["<|endoftext|>"]
        )

        tokenizer.load(str(tokenizer_path))

        # ----------------------------------------------------
        # RETURN READY-TO-USE MODEL
        # ----------------------------------------------------

        return cls(
            model=model,
            tokenizer=tokenizer,
            config=config_data,
            device=device,
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        max_new_tokens=100,
        temperature=0.8,
        top_k=50,
        device=None,
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        # Infer current device from parameters if available; fall back to self.device
        try:
            model_device = next(self.model.parameters()).device
        except StopIteration:
            model_device = torch.device(self.device)

        target_device = torch.device(device) if device is not None else model_device

        if model_device != target_device:
            self.model.to(target_device)
            self.device = target_device

        # Always construct on CPU first to avoid low-level CUDA init inside tensor()
        input_ids = torch.tensor(
            self.tokenizer.encode(prompt),
            dtype=torch.long,
            device="cpu",
        ).unsqueeze(0)

        if target_device.type != "cpu":
            input_ids = input_ids.to(target_device)

        output_ids = self.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=self.config.get("eos_token_id"),
        )

        generated_ids = output_ids[0].detach().to("cpu").tolist()
        return self.tokenizer.decode(generated_ids)
