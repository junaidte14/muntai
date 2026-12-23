import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from junaid_bpe import BPETokenizer

from .model import GPTConfig, TinyGPT
from huggingface_hub import hf_hub_download

def _resolve_model_files(
    model_path,
    revision="main",
    token=None,
):
    """
    Resolve model assets from either a local directory
    or a Hugging Face repository.
    """

    model_path = str(model_path)

    local_path = Path(model_path).expanduser()

    # ----------------------------------------------------
    # LOCAL MODEL DIRECTORY
    # ----------------------------------------------------

    if local_path.is_dir():

        return {
            "config": local_path / "config.json",
            "weights": local_path / "model.safetensors",
            "tokenizer": (
                local_path
                / "tokenizer"
                / "tinystories_tokenizer.json"
            ),
        }

    # ----------------------------------------------------
    # HUGGING FACE MODEL REPOSITORY
    # ----------------------------------------------------

    return {
        "config": Path(
            hf_hub_download(
                repo_id=model_path,
                filename="config.json",
                revision=revision,
                token=token,
            )
        ),
        "weights": Path(
            hf_hub_download(
                repo_id=model_path,
                filename="model.safetensors",
                revision=revision,
                token=token,
            )
        ),
        "tokenizer": Path(
            hf_hub_download(
                repo_id=model_path,
                filename="tokenizer/tinystories_tokenizer.json",
                revision=revision,
                token=token,
            )
        ),
    }

class Muntai:

    def __init__(self, model, tokenizer, config, device):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device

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

        if config_data["model_name"] != "Muntai":
            raise ValueError("Invalid model name.")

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
    ):

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        input_ids = self.tokenizer.encode(prompt)

        input_ids = torch.tensor(
            input_ids,
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(0)

        output_ids = self.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=self.config["eos_token_id"],
        )

        generated_ids = output_ids[0].tolist()

        return self.tokenizer.decode(generated_ids)
