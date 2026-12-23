
import torch
from pathlib import Path

from muntai import Muntai

MODEL_DIR = Path(__file__).resolve().parents[1]

print("=" * 65)
print("MUNTAI v0.1.0 — GENERATION SMOKE TEST")
print("=" * 65)

# Fixed seed for reproducibility within the same environment.
torch.manual_seed(42)

# ------------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------------

muntai = Muntai.from_pretrained(
    model_path=MODEL_DIR,
    device="cpu",
)

# ------------------------------------------------------------
# GENERATE TEXT
# ------------------------------------------------------------

prompt = "Once upon a time, there was a little girl"

print("\nPROMPT")
print("-" * 65)
print(prompt)

print("\nGENERATING...")
print("-" * 65)

generated_text = muntai.generate(
    prompt=prompt,
    max_new_tokens=150,
    temperature=0.8,
    top_k=50,
)

# ------------------------------------------------------------
# DISPLAY OUTPUT
# ------------------------------------------------------------

print("\nGENERATED TEXT")
print("-" * 65)
print(generated_text)

# ------------------------------------------------------------
# BASIC VALIDATION
# ------------------------------------------------------------

assert isinstance(generated_text, str)
assert len(generated_text.strip()) > 0
assert generated_text.startswith(prompt)

print("\nGENERATION VALIDATION")
print("-" * 65)
print("Output is a string: PASSED")
print("Output is non-empty: PASSED")
print("Prompt is preserved: PASSED")

print("\nGENERATION SMOKE TEST: PASSED")
