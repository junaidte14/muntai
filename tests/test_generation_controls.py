
import torch
from pathlib import Path

from muntai import Muntai

MODEL_DIR = Path(__file__).resolve().parents[1]

print("=" * 65)
print("MUNTAI v0.1.0 — GENERATION CONTROL TESTS")
print("=" * 65)

muntai = Muntai.from_pretrained(
    model_path=MODEL_DIR,
    device="cpu",
)

prompt = "Once upon a time, there was a little girl"

# ------------------------------------------------------------
# TEST 1 — REPRODUCIBILITY
# ------------------------------------------------------------

print("\nTEST 1 — REPRODUCIBILITY")
print("-" * 65)

torch.manual_seed(1234)

output_1 = muntai.generate(
    prompt,
    max_new_tokens=50,
    temperature=0.8,
    top_k=50,
)

torch.manual_seed(1234)

output_2 = muntai.generate(
    prompt,
    max_new_tokens=50,
    temperature=0.8,
    top_k=50,
)

assert output_1 == output_2

print("Same seed produces identical output: PASSED")

# ------------------------------------------------------------
# TEST 2 — DIFFERENT RANDOM SEED
# ------------------------------------------------------------

print("\nTEST 2 — DIFFERENT RANDOM SEED")
print("-" * 65)

torch.manual_seed(9999)

output_3 = muntai.generate(
    prompt,
    max_new_tokens=50,
    temperature=0.8,
    top_k=50,
)

print("Seed 1234 output:")
print(output_1)

print("\nSeed 9999 output:")
print(output_3)

print("\nOutputs identical:", output_1 == output_3)
print("Different-seed sampling executed: PASSED")

# Note: Different seeds are allowed to produce identical
# outputs by chance. We do not assert inequality.

# ------------------------------------------------------------
# TEST 3 — INVALID TEMPERATURE
# ------------------------------------------------------------

print("\nTEST 3 — INVALID TEMPERATURE")
print("-" * 65)

try:
    muntai.generate(
        prompt,
        temperature=0,
    )
except ValueError:
    print("Invalid temperature rejected: PASSED")
else:
    raise AssertionError("Invalid temperature was accepted.")

# ------------------------------------------------------------
# TEST 4 — INVALID TOKEN COUNT
# ------------------------------------------------------------

print("\nTEST 4 — INVALID TOKEN COUNT")
print("-" * 65)

try:
    muntai.generate(
        prompt,
        max_new_tokens=-1,
    )
except ValueError:
    print("Negative token count rejected: PASSED")
else:
    raise AssertionError("Negative token count was accepted.")

# ------------------------------------------------------------
# TEST 5 — INVALID TOP-K
# ------------------------------------------------------------

print("\nTEST 5 — INVALID TOP-K")
print("-" * 65)

try:
    muntai.generate(
        prompt,
        top_k=0,
    )
except ValueError:
    print("Invalid top-k rejected: PASSED")
else:
    raise AssertionError("Invalid top-k was accepted.")

print("\nGENERATION CONTROL TESTS: PASSED")
