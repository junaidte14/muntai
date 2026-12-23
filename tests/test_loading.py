import torch
from pathlib import Path

from muntai import Muntai

MODEL_DIR = Path(__file__).resolve().parent.parent

print("=" * 65)
print("MUNTAI v0.1.0 — MODEL LOADING TEST")
print("=" * 65)

# ------------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------------

print("\nLoading model...")

muntai = Muntai.from_pretrained(
    model_path=MODEL_DIR,
    device="cpu",
)

print("Model loaded successfully.")

# ------------------------------------------------------------
# VERIFY MODEL CONFIGURATION
# ------------------------------------------------------------

print("\nMODEL CONFIGURATION")
print("-" * 65)

print("Name:", muntai.config["model_name"])
print("Version:", muntai.config["model_version"])
print("Vocabulary:", muntai.config["vocab_size"])
print("Context length:", muntai.config["block_size"])
print("Embedding dimension:", muntai.config["n_embd"])
print("Transformer layers:", muntai.config["n_layer"])
print("Attention heads:", muntai.config["n_head"])

# ------------------------------------------------------------
# VERIFY MODEL PARAMETERS
# ------------------------------------------------------------

parameter_count = muntai.model.count_parameters()

print("\nMODEL PARAMETERS")
print("-" * 65)
print(f"Total parameters: {parameter_count:,}")

assert parameter_count == 5_322_240

# ------------------------------------------------------------
# VERIFY DEVICE AND EVALUATION MODE
# ------------------------------------------------------------

print("\nRUNTIME")
print("-" * 65)

print("Device:", muntai.device)
print("Training mode:", muntai.model.training)

assert muntai.device.type == "cpu"
assert muntai.model.training is False

# ------------------------------------------------------------
# VERIFY TOKENIZER
# ------------------------------------------------------------

print("\nTOKENIZER")
print("-" * 65)

print("Tokenizer loaded:", muntai.tokenizer is not None)

assert muntai.tokenizer is not None

print("\nMODEL LOADING TEST: PASSED")
