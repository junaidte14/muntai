import os
import json
import time
import getpass
from pathlib import Path

import torch

from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from muntai.model import GPTConfig, TinyGPT
from junaid_bpe import BPETokenizer

# ============================================================
# 1. CONFIGURATION
# ============================================================

REPO_ID = "junaidte14/muntai-sft-tool-use"

DATA_DIR = Path("data")
MODEL_DIR = DATA_DIR / "muntai-sft-tool-use"

CONFIG_PATH = MODEL_DIR / "config.json"
WEIGHTS_PATH = MODEL_DIR / "model.safetensors"
TOKENIZER_PATH = (
    MODEL_DIR / "tokenizer.json"
)

EXPECTED_PARAMETERS = 34_657_280

MAX_NEW_TOKENS = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EXPECTED_FILES = [
    CONFIG_PATH,
    WEIGHTS_PATH,
    TOKENIZER_PATH,
]


# ============================================================
# 2. HUGGING FACE AUTHENTICATION
# ============================================================

def get_hf_token():
    """
    Read token from environment or request it interactively.
    Never save the token in this script.
    """

    token = os.environ.get("HF_TOKEN")

    if token:
        return token

    print("\nPrivate Hugging Face repository authentication required.")

    token = getpass.getpass(
        "Enter Hugging Face read-access token: "
    )

    if not token.strip():
        raise RuntimeError("Hugging Face token was not provided.")

    return token.strip()


# ============================================================
# 3. DOWNLOAD MODEL IF NECESSARY
# ============================================================

def ensure_model_downloaded():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    missing_files = [
        path for path in EXPECTED_FILES
        if not path.is_file()
    ]

    if not missing_files:
        print("\n[DOWNLOAD] Model already exists locally.")
        print("[DOWNLOAD] Skipping download.")
        return

    print("\n[DOWNLOAD] Model files missing.")

    token = get_hf_token()

    print(f"[DOWNLOAD] Downloading {REPO_ID} ...")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="model",
        local_dir=str(MODEL_DIR),
        token=token,
    )

    del token

    missing_files = [
        path for path in EXPECTED_FILES
        if not path.is_file()
    ]

    if missing_files:
        raise RuntimeError(
            "Download completed but required files are missing:\n"
            + "\n".join(str(p) for p in missing_files)
        )

    print("[DOWNLOAD] Model downloaded successfully.")


# ============================================================
# 4. LOAD CONFIGURATION
# ============================================================

def load_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        raw_config = json.load(f)

    required_keys = [
        "vocab_size",
        "block_size",
        "n_embd",
        "n_layer",
        "n_head",
        "dropout",
        "initializer_range",
    ]

    missing = [
        key for key in required_keys
        if key not in raw_config
    ]

    if missing:
        raise ValueError(
            f"Missing model configuration keys: {missing}"
        )

    model_config = GPTConfig(
        **{
            key: raw_config[key]
            for key in required_keys
        }
    )

    return raw_config, model_config


# ============================================================
# 5. LOAD MODEL
# ============================================================

def load_model(config):

    print("\n[MODEL] Loading model architecture...")

    model = TinyGPT(config)

    print("[MODEL] Loading Safetensors weights...")

    state_dict = load_file(
        str(WEIGHTS_PATH),
        device="cpu",
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print("\n[MODEL] Loaded successfully.")
    print(f"[MODEL] Device: {DEVICE}")
    print(f"[MODEL] Parameters: {parameter_count:,}")

    if parameter_count != EXPECTED_PARAMETERS:
        raise RuntimeError(
            f"Unexpected parameter count: {parameter_count:,}"
        )

    return model


# ============================================================
# 6. LOAD TOKENIZER
# ============================================================

def load_tokenizer():

    print("\n[TOKENIZER] Loading Muntai BPE tokenizer...")

    tokenizer = BPETokenizer()
    tokenizer.load(str(TOKENIZER_PATH))

    print("[TOKENIZER] Loaded successfully.")

    return tokenizer


# ============================================================
# 7. GENERATION
# ============================================================

SYSTEM_INSTRUCTION = (
    "Use action names, not permission IDs. "
    "Never guess arguments. "
    "Ask if required details are missing. "
    "Output one JSON object: tool_call, final, or clarification."
)

TOOL_DEFINITIONS = [
    {
        "name": "calculator",
        "description": "Evaluate a mathematical expression.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string"}
            },
            "required": ["expression"]
        }
    },
    {
        "name": "get_current_datetime",
        "description": "Retrieve the current date and time.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "analyze_text",
        "description": "Analyze text provided by the user.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string"}
            },
            "required": ["text"]
        }
    },
    {
        "name": "send_message",
        "description": "Send a message to a specified recipient.",
        "parameters": {
            "type": "object",
            "properties": {
                "recipient": {"type": "string"},
                "message": {"type": "string"}
            },
            "required": ["recipient", "message"]
        }
    },
    {
        "name": "create_note",
        "description": "Create a note with a title and content.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["title", "content"]
        }
    },
    {
        "name": "get_note",
        "description": "Retrieve a note using its UUID.",
        "parameters": {
            "type": "object",
            "properties": {
                "note_id": {"type": "string"}
            },
            "required": ["note_id"]
        }
    },
    {
        "name": "update_note",
        "description": "Update either the title or content of an existing note.",
        "parameters": {
            "type": "object",
            "properties": {
                "note_id": {"type": "string"},
                "title": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["note_id"],
            "oneOf": [
                {"required": ["note_id", "title"]},
                {"required": ["note_id", "content"]}
            ]
        }
    },
    {
        "name": "delete_note",
        "description": "Delete an existing note using its UUID.",
        "parameters": {
            "type": "object",
            "properties": {
                "note_id": {"type": "string"}
            },
            "required": ["note_id"]
        }
    },
    {
        "name": "list_notes",
        "description": "List saved notes with optional pagination.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer"},
                "offset": {"type": "integer"}
            },
            "required": []
        }
    },
    {
        "name": "search_notes",
        "description": "Search saved notes using a query, with optional pagination.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
                "offset": {"type": "integer"}
            },
            "required": ["query"]
        }
    }
]


def build_prompt(user_request, condition="A"):

    prompt = (
        f"{SYSTEM_INSTRUCTION}\n"
    )

    if condition == "B":

        tool_context = json.dumps(
            TOOL_DEFINITIONS,
            ensure_ascii=False,
            separators=(",", ":")
        )

        prompt += (
            f"AVAILABLE_TOOLS:\n"
            f"{tool_context}\n"
        )

    elif condition != "A":
        raise ValueError(
            f"Unknown experimental condition: {condition}"
        )

    prompt += (
        f"CURRENT_REQUEST:\n"
        f"{user_request}\n"
        f"ASSISTANT_RESPONSE:\n"
    )

    return prompt


def generate_response(
    model,
    tokenizer,
    user_request,
    condition="A",
    max_new_tokens=MAX_NEW_TOKENS,
):

    prompt = build_prompt(
        user_request,
        condition=condition
    )

    input_ids = tokenizer.encode(prompt)

    if not input_ids:
        raise ValueError("Tokenizer returned an empty prompt.")

    block_size = model.config.block_size

    if len(input_ids) >= block_size:
        raise ValueError(
            f"Prompt length {len(input_ids)} reaches "
            f"model context limit {block_size}."
        )

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE,
    )

    start = time.perf_counter()

    with torch.inference_mode():

        generated = model.generate(
            input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            top_k=1,
            eos_token_id=0,
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    generated_ids = generated[0].tolist()

    if generated_ids[:len(input_ids)] == input_ids:
        generated_ids = generated_ids[len(input_ids):]

    if 0 in generated_ids:
        generated_ids = generated_ids[:generated_ids.index(0)]

    response = tokenizer.decode(generated_ids).strip()

    return response, elapsed

# ============================================================
# 8. BASIC RESPONSE INSPECTION
# ============================================================

def inspect_response(response):

    try:
        parsed = json.loads(response)

    except json.JSONDecodeError:
        return {
            "valid_json": False,
            "valid_protocol": False,
            "predicted_type": None,
            "action_id": None,
        }

    if not isinstance(parsed, dict):
        return {
            "valid_json": True,
            "valid_protocol": False,
            "predicted_type": None,
            "action_id": None,
        }

    response_type = parsed.get("type")

    expected_keys = {
        "tool_call": {"type", "action_id", "arguments"},
        "final": {"type", "content"},
        "clarification": {"type", "question"},
    }

    valid = (
        response_type in expected_keys
        and set(parsed.keys()) == expected_keys[response_type]
    )

    if response_type == "tool_call" and valid:
        valid = (
            isinstance(parsed["action_id"], str)
            and bool(parsed["action_id"].strip())
            and isinstance(parsed["arguments"], dict)
        )

    elif response_type == "final" and valid:
        valid = isinstance(parsed["content"], str)

    elif response_type == "clarification" and valid:
        valid = isinstance(parsed["question"], str)

    return {
        "valid_json": True,
        "valid_protocol": valid,
        "predicted_type": response_type,
        "action_id": parsed.get("action_id"),
    }


# ============================================================
# 9. PREDEFINED SMOKE TESTS
# ============================================================

TEST_CASES = [
    {
        "name": "Calculator",
        "request": "Calculate 125 multiplied by 8.",
        "expected_type": "tool_call",
        "expected_action": "calculator",
    },
    {
        "name": "Text analysis",
        "request": (
            "Analyze this text: "
            "Artificial intelligence is changing software development."
        ),
        "expected_type": "tool_call",
        "expected_action": "analyze_text",
    },
    {
        "name": "Create note",
        "request": (
            "Create a note titled Research Ideas "
            "with content about reliable AI agents."
        ),
        "expected_type": "tool_call",
        "expected_action": "create_note",
    },
    {
        "name": "Missing information",
        "request": "Update my note.",
        "expected_type": "clarification",
        "expected_action": None,
    },
    {
        "name": "Current datetime",
        "request": "What is the current date and time?",
        "expected_type": "tool_call",
        "expected_action": "get_current_datetime",
    },
    {
        "name": "Search notes",
        "request": "Search my notes for machine learning.",
        "expected_type": "tool_call",
        "expected_action": "search_notes",
    },
    {
        "name": "Send message",
        "request": (
            "Send a message to Emma saying "
            "I will arrive tomorrow."
        ),
        "expected_type": "tool_call",
        "expected_action": "send_message",
    },
    {
        "name": "Final response",
        "request": "What does API stand for?",
        "expected_type": "final",
        "expected_action": None,
    },
]

def run_ab_experiment(model, tokenizer):

    conditions = {
        "A": "WITHOUT_TOOL_DEFINITIONS",
        "B": "WITH_TOOL_DEFINITIONS",
    }

    all_results = []

    print("\n" + "=" * 75)
    print("MUNTAI V2 SFT — TOOL CONTEXT A/B EXPERIMENT")
    print("=" * 75)

    for condition, condition_name in conditions.items():

        print("\n" + "#" * 75)
        print(f"CONDITION {condition}: {condition_name}")
        print("#" * 75)

        condition_results = []

        for index, test in enumerate(TEST_CASES, start=1):

            print(
                f"\n[{index}/{len(TEST_CASES)}] "
                f"{test['name']}"
            )
            print("-" * 75)

            try:
                response, elapsed = generate_response(
                    model,
                    tokenizer,
                    test["request"],
                    condition=condition,
                )

                inspection = inspect_response(response)

                expected_type = test["expected_type"]
                expected_action = test["expected_action"]

                predicted_type = inspection["predicted_type"]
                predicted_action = inspection["action_id"]

                type_correct = (
                    predicted_type == expected_type
                )

                if expected_type == "tool_call":
                    action_correct = (
                        predicted_type == "tool_call"
                        and predicted_action == expected_action
                    )

                    overall_correct = (
                        inspection["valid_protocol"]
                        and type_correct
                        and action_correct
                    )

                else:
                    action_correct = None

                    overall_correct = (
                        inspection["valid_protocol"]
                        and type_correct
                    )

                result = {
                    "condition": condition,
                    "condition_name": condition_name,
                    "name": test["name"],
                    "request": test["request"],
                    "expected_type": expected_type,
                    "expected_action": expected_action,
                    "response": response,
                    "valid_json": inspection["valid_json"],
                    "valid_protocol": inspection["valid_protocol"],
                    "predicted_type": predicted_type,
                    "predicted_action": predicted_action,
                    "type_correct": type_correct,
                    "action_correct": action_correct,
                    "overall_correct": overall_correct,
                    "generation_seconds": elapsed,
                }

                condition_results.append(result)

                print("Generated response:")
                print(response)

                print("\nValid JSON:", inspection["valid_json"])
                print("Valid protocol:", inspection["valid_protocol"])
                print("Expected type:", expected_type)
                print("Predicted type:", predicted_type)

                if expected_type == "tool_call":
                    print("Expected action:", expected_action)
                    print("Predicted action:", predicted_action)
                    print("Action correct:", action_correct)

                print("Overall correct:", overall_correct)
                print(f"Generation time: {elapsed:.3f}s")

            except Exception as exc:

                print("ERROR:", repr(exc))

                condition_results.append({
                    "condition": condition,
                    "name": test["name"],
                    "request": test["request"],
                    "error": repr(exc),
                })

        all_results.extend(condition_results)

        # Condition-level metrics.
        completed = [
            r for r in condition_results
            if "error" not in r
        ]

        total = len(completed)

        if total == 0:
            print("\nNo successful inferences.")
            continue

        valid_json = sum(
            r["valid_json"] for r in completed
        )

        valid_protocol = sum(
            r["valid_protocol"] for r in completed
        )

        type_correct = sum(
            r["type_correct"] for r in completed
        )

        tool_results = [
            r for r in completed
            if r["expected_type"] == "tool_call"
        ]

        action_correct = sum(
            r["action_correct"] for r in tool_results
        )

        overall_correct = sum(
            r["overall_correct"] for r in completed
        )

        print("\n" + "-" * 75)
        print(f"CONDITION {condition} SUMMARY")
        print("-" * 75)

        print(f"Completed: {total}/{len(TEST_CASES)}")
        print(f"Valid JSON: {valid_json}/{total}")
        print(f"Valid protocol: {valid_protocol}/{total}")
        print(f"Response type accuracy: {type_correct}/{total}")

        print(
            f"Tool action accuracy: "
            f"{action_correct}/{len(tool_results)}"
        )

        print(
            f"Overall correctness: "
            f"{overall_correct}/{total}"
        )

    # Save complete A/B results.
    output_dir = DATA_DIR / "muntai-v2-sft-evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "local_tool_context_ab_results.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            all_results,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 75)
    print("A/B EXPERIMENT COMPLETED")
    print("=" * 75)

    print("Total inference attempts:", len(all_results))
    print("Results saved to:", output_path)

    # Side-by-side comparison.
    print("\n" + "=" * 75)
    print("CONDITION COMPARISON")
    print("=" * 75)

    for condition in conditions:

        rows = [
            r for r in all_results
            if r["condition"] == condition
            and "error" not in r
        ]

        total = len(rows)

        if not total:
            continue

        valid_json = sum(r["valid_json"] for r in rows)
        valid_protocol = sum(r["valid_protocol"] for r in rows)
        overall = sum(r["overall_correct"] for r in rows)

        tools = [
            r for r in rows
            if r["expected_type"] == "tool_call"
        ]

        actions = sum(
            r["action_correct"] for r in tools
        )

        mean_latency = sum(
            r["generation_seconds"] for r in rows
        ) / total

        print(f"\nCondition {condition}:")
        print(f"  Valid JSON: {valid_json}/{total}")
        print(f"  Valid protocol: {valid_protocol}/{total}")
        print(f"  Tool action accuracy: {actions}/{len(tools)}")
        print(f"  Overall correctness: {overall}/{total}")
        print(f"  Mean latency: {mean_latency:.3f}s")

# ============================================================
# 10. INTERACTIVE TESTING
# ============================================================

def interactive_test(model, tokenizer):

    print("\n" + "=" * 75)
    print("INTERACTIVE MUNTAI V2 SFT")
    print("Enter 'exit' to stop.")
    print("=" * 75)

    while True:

        request = input("\nUser: ").strip()

        if request.lower() in {"exit", "quit"}:
            break

        if not request:
            continue

        try:
            response, elapsed = generate_response(
                model,
                tokenizer,
                request,
            )

            print("\nMuntai:")
            print(response)
            print(f"\nGeneration time: {elapsed:.3f}s")

            print("\nInspection:")
            print(
                json.dumps(
                    inspect_response(response),
                    indent=2,
                )
            )

        except Exception as exc:
            print("\nInference error:", repr(exc))


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("MUNTAI V2 SFT — LOCAL MODEL TESTING")
    print("=" * 75)

    print("Repository:", REPO_ID)
    print("Data directory:", MODEL_DIR.resolve())
    print("Device:", DEVICE)

    ensure_model_downloaded()

    raw_config, config = load_config()

    print("\nMODEL CONFIGURATION")
    print(json.dumps(raw_config, indent=2))

    model = load_model(config)
    tokenizer = load_tokenizer()

    run_ab_experiment(model, tokenizer)

    #interactive_test(model, tokenizer)

    print("\nTesting session completed.")


if __name__ == "__main__":
    main()
