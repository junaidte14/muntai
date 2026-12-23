
import json
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = ROOT / "config.json"
WEIGHTS_PATH = ROOT / "model.safetensors"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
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

with safe_open(WEIGHTS_PATH, framework="pt", device="cpu") as file:
    token_shape = file.get_tensor("token_embedding.weight").shape
    position_shape = file.get_tensor("position_embedding.weight").shape
    output_shape = file.get_tensor("lm_head.weight").shape

assert token_shape == (config["vocab_size"], config["n_embd"])
assert position_shape == (config["block_size"], config["n_embd"])
assert output_shape == (config["vocab_size"], config["n_embd"])

print("Configuration:", CONFIG_PATH)
print("Token embedding:", tuple(token_shape))
print("Position embedding:", tuple(position_shape))
print("Output projection:", tuple(output_shape))
print("\nCONFIGURATION VALIDATION: PASSED")
