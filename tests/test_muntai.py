
import json
from pathlib import Path
from unittest.mock import call, patch

import pytest
import torch
from safetensors import safe_open

from muntai import Muntai
from muntai.api import _resolve_model_files


# ============================================================
# SHARED PATHS AND CONFIGURATION
# ============================================================

MODEL_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = MODEL_DIR / "config.json"
WEIGHTS_PATH = MODEL_DIR / "model.safetensors"

REPO_ID = "junaidte14/muntai"
REVISION = "main"
TOKEN = "test-token"

EXPECTED_PARAMETERS = 5_322_240


# Load the model once and reuse it across tests.
@pytest.fixture(scope="session")
def model():
    return Muntai.from_pretrained(
        model_path=MODEL_DIR,
        device="cpu",
    )


# ============================================================
# 1. MODEL LOADING
# ============================================================

def test_model_loading(model):
    parameter_count = sum(
        parameter.numel()
        for parameter in model.model.parameters()
    )

    assert parameter_count == EXPECTED_PARAMETERS
    assert model.device == "cpu" or "cuda"
    assert not model.model.training
    assert model.tokenizer is not None


# ============================================================
# 2. GENERATION
# ============================================================

def test_generation(model):
    prompt = "Once upon a time, there was a little girl"

    generated_text = model.generate(
        prompt=prompt,
        max_new_tokens=150,
        temperature=0.8,
        top_k=50,
    )

    assert isinstance(generated_text, str)
    assert len(generated_text.strip()) > 0
    assert generated_text.startswith(prompt)


# ============================================================
# 3. GENERATION CONTROLS
# ============================================================

def test_generation_reproducibility(model):
    prompt = "Once upon a time,"

    torch.manual_seed(1234)
    output_1 = model.generate(
        prompt=prompt,
        max_new_tokens=60,
        temperature=0.8,
        top_k=50,
    )

    torch.manual_seed(1234)
    output_2 = model.generate(
        prompt=prompt,
        max_new_tokens=60,
        temperature=0.8,
        top_k=50,
    )

    assert output_1 == output_2


def test_generation_with_different_seed(model):
    prompt = "Once upon a time,"

    torch.manual_seed(1234)
    output_1 = model.generate(
        prompt=prompt,
        max_new_tokens=60,
        temperature=0.8,
        top_k=50,
    )

    torch.manual_seed(9999)
    output_2 = model.generate(
        prompt=prompt,
        max_new_tokens=60,
        temperature=0.8,
        top_k=50,
    )

    assert isinstance(output_1, str)
    assert isinstance(output_2, str)
    assert output_1.startswith(prompt)
    assert output_2.startswith(prompt)


@pytest.mark.parametrize(
    "generation_args",
    [
        {"temperature": 0},
        {"max_new_tokens": -1},
        {"top_k": 0},
    ],
)
def test_invalid_generation_parameters(model, generation_args):
    with pytest.raises(ValueError):
        model.generate(
            prompt="Once upon a time,",
            **generation_args,
        )


# ============================================================
# 4. CONFIGURATION AND CHECKPOINT VALIDATION
# ============================================================

def test_model_configuration():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    assert config["model_name"] == "Muntai"
    assert config["model_version"] == "0.1.0"
    assert config["vocab_size"] == 8192
    assert config["block_size"] == 256
    assert config["n_embd"] == 256
    assert config["n_layer"] == 4
    assert config["n_head"] == 4
    assert config["eos_token_id"] == 0
    assert config["tie_word_embeddings"] is True


def test_checkpoint_tensor_shapes():
    expected_shapes = {
        (8192, 256),
        (256, 256),
    }

    with safe_open(
        str(WEIGHTS_PATH),
        framework="pt",
        device="cpu",
    ) as checkpoint:

        actual_shapes = {
            tuple(checkpoint.get_slice(key).get_shape())
            for key in checkpoint.keys()
        }

    assert expected_shapes.issubset(actual_shapes)


# ============================================================
# 5. HUGGING FACE MODEL FILE RESOLUTION
# ============================================================

@patch("muntai.api.hf_hub_download")
def test_remote_model_resolution(mock_download):
    mock_download.side_effect = [
        "/cache/config.json",
        "/cache/model.safetensors",
        "/cache/tokenizer.json",
    ]

    files = _resolve_model_files(
        model_path=REPO_ID,
        revision=REVISION,
        token=TOKEN,
    )

    assert files["config"] == Path("/cache/config.json")
    assert files["weights"] == Path("/cache/model.safetensors")
    assert files["tokenizer"] == Path("/cache/tokenizer.json")

    assert mock_download.call_args_list == [
        call(
            repo_id=REPO_ID,
            filename="config.json",
            revision=REVISION,
            token=TOKEN,
        ),
        call(
            repo_id=REPO_ID,
            filename="model.safetensors",
            revision=REVISION,
            token=TOKEN,
        ),
        call(
            repo_id=REPO_ID,
            filename="tokenizer/tinystories_tokenizer.json",
            revision=REVISION,
            token=TOKEN,
        ),
    ]


@patch("muntai.api.hf_hub_download")
def test_local_model_resolution_does_not_download(
    mock_download,
    tmp_path,
):
    local_directory = tmp_path / "local-model"
    local_directory.mkdir()

    files = _resolve_model_files(local_directory)

    assert files["config"] == local_directory / "config.json"
    assert files["weights"] == local_directory / "model.safetensors"
    assert (
        files["tokenizer"]
        == local_directory / "tokenizer" / "tinystories_tokenizer.json"
    )

    mock_download.assert_not_called()
