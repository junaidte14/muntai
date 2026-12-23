# Muntai

**A small language model built from scratch using PyTorch.**

Muntai is a compact, decoder-only Transformer language model trained from scratch on the TinyStories dataset. The project explores the implementation, training, evaluation, and deployment of a small language model using a custom Byte Pair Encoding (BPE) tokenizer and a minimal PyTorch architecture.

**Version:** 0.1.0  
**Architecture:** TinyGPT  
**Parameters:** 5,322,240  
**Vocabulary size:** 8,192  
**Context length:** 256 tokens  
**Training steps:** 10,000

> **Release status:** Research release documentation. Model-weight distribution and licensing are pending review.

## Installation

**Important:** Muntai v0.1.0's Python package and pretrained model assets are separate. Installing the package does not download the pretrained weights or tokenizer JSON.

### Environment setup

Python 3.9 or later is required.

Clone the repository:

```bash
git clone https://github.com/junaidte14/muntai.git
cd muntai
```

Create and activate a virtual environment:

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install Muntai and its declared dependencies:

```bash
python -m pip install .
```

### Pretrained model availability

The pretrained model assets are not currently publicly distributed.

To run inference, an authorized user must have the following files:

```text
model-assets/
├── config.json
├── model.safetensors
└── tokenizer/
    └── tinystories_tokenizer.json
```

Once these assets are available, load the model:

```python
from muntai import Muntai

model = Muntai.from_pretrained("path/to/model-assets")

output = model.generate(
    "Once upon a time",
    max_new_tokens=100,
    temperature=0.8,
    top_k=50
)

print(output)
```

**Distribution notice:** The source code and model weights do not currently have a finalized license. These installation instructions do not grant additional rights to use, modify, or redistribute the project. See [Licensing and Distribution Status](#11-licensing-and-distribution-status).

---

## 1. Project Overview

Muntai was developed to explore the complete lifecycle of a small language model, from tokenizer integration and Transformer implementation to pretraining, checkpoint evaluation, and inference packaging.

The model uses a decoder-only Transformer architecture with causal self-attention and autoregressive text generation.

The primary goals of this project are:

- Understand and implement the fundamental components of a language model.
- Train a compact Transformer from scratch.
- Evaluate language-model performance using held-out data.
- Develop a reusable inference interface.
- Establish a foundation for future research into fine-tuning and structured tool-use capabilities.

Muntai is an experimental research project, not a production-ready conversational assistant.

## 2. Architecture

Muntai uses a pre-layer-normalized Transformer architecture.

| Component | Configuration |
|---|---:|
| Vocabulary size | 8,192 |
| Context length | 256 |
| Embedding dimension | 256 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Dropout | 0.1 |
| Activation | GELU |
| Normalization | LayerNorm |
| Embeddings | Tied input/output |
| Total parameters | 5,322,240 |

The implementation includes:

- Token embeddings
- Learned positional embeddings
- Causal multi-head self-attention
- Feed-forward networks
- Residual connections
- Layer normalization
- Autoregressive generation

The model implementation is based on a custom PyTorch implementation rather than a pretrained Transformer checkpoint.

## 3. Training

### Dataset

Muntai was pretrained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), a dataset of short synthetic stories designed for research into language modeling with smaller models.

The training pipeline used a custom BPE tokenizer with a vocabulary of 8,192 tokens.

### Training configuration

| Setting | Value |
|---|---:|
| Training steps | 10,000 |
| Batch size | 32 |
| Learning rate | 0.0003 |
| Warmup steps | 300 |
| Optimizer | AdamW |
| Training hardware | NVIDIA Tesla T4 |
| Training duration | Approximately 24.34 minutes |

The tokenizer uses `<|endoftext|>` as its end-of-sequence token, with token ID `0`.

### Dataset attribution

TinyStories is distributed under the Community Data License Agreement – Sharing, Version 1.0 (CDLA-Sharing-1.0).

Original dataset: https://huggingface.co/datasets/roneneldan/TinyStories

License information: https://cdla.dev/sharing-1-0/

The original dataset is not redistributed as part of this repository.

## 4. Evaluation

Muntai was evaluated using a held-out TinyStories test split.

### Validation results

| Metric | Result |
|---|---:|
| Validation loss | 2.281218 |
| Validation perplexity | 9.788598 |

### Held-out test results

| Metric | Result |
|---|---:|
| Test loss | 2.260713 |
| Test perplexity | 9.589923 |
| Evaluated target tokens | 154,514 |
| Evaluation batches | 100 |
| Batch size | 8 |
| Context length | 256 |
| Evaluation seed | 20261223 |

**Evaluation methodology:** Test metrics were calculated using 100 deterministic batches sampled from the held-out test split. They do not represent evaluation over every token in the complete test corpus.

### Generation evaluation

Five controlled prompts were used to inspect the model's text-generation behaviour.

Generation configuration:

- Maximum new tokens: 150
- Temperature: 0.8
- Top-k: 50
- Random seed: 20261223

The generated samples demonstrate basic story continuation capabilities, but also reveal limitations in semantic consistency, repetition, and long-range narrative coherence.

None of the five samples terminated through the EOS token within the generation limit.

## 5. Example Generation

**Prompt:**

> Once upon a time, there was a little girl

**Generated continuation:**

> Once upon a time, there was a little girl named Lily. She loved to play outside in the snow. One day, she saw a big, shiny brown cloud in the sky. It was very big and bright.

This example illustrates the model's ability to produce a recognizable story continuation. It also demonstrates that the model can generate semantically inconsistent content.

Generated text is provided as an example of model behaviour, not as evidence of general reasoning or factual reliability.

## 6. Tokenizer

Muntai uses the custom [`junaid-bpe-tokenizer`](https://github.com/junaidte14/junaid-bpe-tokenizer) package.

Tokenizer specifications:

| Property | Value |
|---|---:|
| Algorithm | Byte Pair Encoding |
| Vocabulary size | 8,192 |
| End-of-sequence token | `<|endoftext|>` |
| EOS token ID | 0 |

The tokenizer is distributed separately as a Python package.

## 7. Intended Use

Muntai is intended for:

- Educational exploration of Transformer language models.
- Research and experimentation with compact language models.
- Studying autoregressive text generation.
- Investigating fine-tuning strategies.
- Exploring the minimum capabilities required for structured language-model interactions.

Potential future research directions include instruction fine-tuning, structured action generation, and integration with externally controlled agent systems.

These future capabilities are not included in the current pretrained release.

## 8. Limitations

Muntai v0.1.0 has several known limitations:

- Limited long-range narrative coherence.
- Repetition of phrases and concepts.
- Semantic inconsistencies in generated stories.
- No instruction fine-tuning.
- No validated question-answering capability.
- No trained tool-calling capability.
- No validation for autonomous agent execution.
- Limited context window of 256 tokens.

Muntai should not be treated as a reliable assistant, decision-making system, or autonomous agent.

Its outputs may be incorrect, incomplete, or nonsensical.

## 9. Safety and Reliability

Muntai v0.1.0 is a pretrained language model. It has not undergone safety alignment or instruction fine-tuning.

It must not be given direct authority to execute external actions, access sensitive resources, or make consequential decisions.

Future tool-use research involving Muntai is intended to separate model-generated proposals from external execution and authorization mechanisms.

## 10. Repository Structure

The repository contains the Muntai inference implementation, configuration, evaluation records, and verification tests.

```text
muntai/
├── src/
│   └── muntai/
│       ├── __init__.py
│       ├── api.py
│       └── model.py
├── tests/
│   ├── test_loading.py
│   ├── test_generation.py
│   ├── test_generation_controls.py
│   └── validate_config.py
├── evaluation/
│   └── evaluation_results.json
├── config.json
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

**Model assets not included:**

- Trained model weights (`model.safetensors`)
- Tokenizer JSON (`tinystories_tokenizer.json`)

These artifacts are retained separately and are not currently distributed through this repository.

## 11. Licensing and Distribution Status

Muntai is documented as a research-oriented project.

The licensing and redistribution terms for the original source code and trained model weights have not yet been finalized.

No license is currently granted for redistribution, modification, or commercial use of Muntai's source code or model weights through this repository.

The tokenizer is maintained as a separate package with its own licensing terms.

The TinyStories dataset retains its original license and attribution requirements. The dataset itself is not included in this repository.

## 12. Future Work

Planned research directions include:

- Instruction fine-tuning.
- Structured output generation.
- Tool-use capability training.
- Evaluation of action-generation reliability.
- Integration with externally enforced authorization and execution controls.
- Research into reliable language-model behaviour in agentic systems.

These are future research objectives, not existing capabilities of Muntai v0.1.0.

---

**Project:** Muntai  
**Version:** 0.1.0  
**Author:** Junaid Hassan  
**GitHub:** https://github.com/junaidte14/muntai  
**Tokenizer:** https://github.com/junaidte14/junaid-bpe-tokenizer
