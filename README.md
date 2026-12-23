
# Muntai

**A small language-model training and inference framework built from scratch using PyTorch.**

Muntai is a compact, decoder-only Transformer language-model project. It provides a reusable Python package for dataset preparation, tokenizer training, model training, checkpointing, evaluation, inference export, and text generation.

**Package version:** 0.2.0  
**Architecture:** TinyGPT  
**Framework:** PyTorch  
**Tokenizer:** junaid-bpe-tokenizer  
**Primary dataset:** TinyStories

## Features

- Custom decoder-only Transformer implementation.
- Byte Pair Encoding tokenizer integration.
- Hugging Face and local dataset sources.
- Deterministic dataset preparation and caching.
- Training configuration through JSON or YAML.
- AdamW optimization and learning-rate scheduling.
- Automatic mixed-precision support.
- Periodic evaluation and checkpointing.
- Training recovery from saved checkpoints.
- Held-out test evaluation.
- Inference model export using SafeTensors.
- Python API and command-line interface.

## Installation

Muntai requires Python 3.10 or later.

Install from PyPI:

```bash
pip install muntai==0.2.0
```

For development:

```bash
git clone https://github.com/junaidte14/muntai.git
cd muntai
pip install -e ".[dev]"
```

## Pretrained model

The pretrained model assets are distributed separately from the Python package.

The original model is hosted at:

https://huggingface.co/junaidte14/muntai

Access requires permission to the repository.

Authenticate with Hugging Face:

```bash
hf auth login
```

Load and generate:

```python
from muntai import Muntai

model = Muntai.from_pretrained("junaidte14/muntai")

output = model.generate(
    "Once upon a time",
    max_new_tokens=100,
    temperature=0.8,
    top_k=50,
)

print(output)
```

A local exported model directory can also be loaded:

```python
model = Muntai.from_pretrained("path/to/inference")
```

Installing Muntai does not download or include the pretrained weights or tokenizer JSON.

## Training from scratch

Muntai provides a unified training interface.

```python
from muntai import ExperimentConfig, MuntaiTrainer

config = ExperimentConfig.from_file("config.yaml")

trainer = MuntaiTrainer(config)

results = trainer.fit()

print(results)
```

The training workflow includes:

1. Dataset loading.
2. Dataset preparation and caching.
3. Tokenizer initialization or training.
4. Model construction.
5. Optimizer and scheduler construction.
6. Training and periodic evaluation.
7. Checkpoint creation.
8. Optional held-out test evaluation.
9. Inference model export.

### Dataset sources

Muntai supports:

- Hugging Face datasets.
- Local text, JSON, and JSONL files.
- Saved Hugging Face datasets.
- Custom dataset sources supplied through the Python API.

For Hugging Face datasets, Muntai can retain official `train`, `validation`, and `test` splits. If validation or test splits are missing, the preparation pipeline can deterministically create the missing partitions from training documents.

Prepared datasets are cached separately from experiment outputs.

### Example configuration

```yaml
experiment_name: muntai_tinystories

output_dir: ./muntai_runs/tinystories

model:
  vocab_size: 8192
  block_size: 256
  n_embd: 256
  n_layer: 4
  n_head: 4
  dropout: 0.1
  initializer_range: 0.02

tokenizer:
  backend: junaid_bpe
  pretrained_path: null
  train_new_tokenizer: true
  vocab_size: 8192
  special_tokens:
    - "<|endoftext|>"
  eos_token: "<|endoftext|>"
  eos_token_id: null
  num_merges: null
  min_pair_count: 2

dataset:
  source: huggingface
  name: roneneldan/TinyStories
  revision: null
  dataset_config: null
  data_dir: null
  text_column: text
  validation_ratio: 0.05
  test_ratio: 0.01
  seed: 42
  max_samples: null
  min_text_length: 1
  streaming: false
  cache_dir: ./muntai_hf_cache
  output_dir: ./muntai_data

training:
  steps: 10000
  batch_size: 32
  learning_rate: 0.0003
  min_learning_rate_ratio: 0.1
  warmup_steps: 300
  weight_decay: 0.1
  beta1: 0.9
  beta2: 0.95
  gradient_clip: 1.0
  eval_interval: 500
  eval_batches: 10
  precision: auto
  device: auto
  seed: 42
  num_workers: 0
  log_interval: 10

checkpoint:
  enabled: true
  save_interval: 500
  save_latest: true
  save_best: true
  resume: false
  resume_from: null
  keep_last_n: 3
```

Save the configuration as `config.yaml`.

Validate it:

```bash
muntai validate-config --config config.yaml
```

Start training:

```bash
muntai train --config config.yaml
```

Resume from the configured checkpoint:

```bash
muntai train --config config.yaml --resume
```

Specify an explicit checkpoint:

```bash
muntai train --config config.yaml --resume-from path/to/checkpoint.pt
```

## Checkpointing and recovery

Training checkpoints are stored in the experiment directory:

```text
muntai_runs/
└── tinystories/
    ├── checkpoints/
    │   ├── latest.pt
    │   ├── best.pt
    │   └── step_*.pt
    ├── config.json
    ├── run_metadata.json
    └── inference/
        ├── config.json
        ├── model.safetensors
        └── tokenizer/
            └── tinystories_tokenizer.json
```

The checkpoint manager saves model and optimizer state, scheduler state, training progress, and relevant random-number generator state.

Resume compatibility is checked against the saved experiment configuration. Keep the model, tokenizer, dataset, and training schedule unchanged when resuming an experiment.

Checkpoint recovery has been tested for exact model-parameter continuation in a controlled CPU test. This does not imply bitwise reproducibility across different hardware, software versions, or CUDA environments.

## Evaluation

Muntai provides evaluation utilities for masked cross-entropy and perplexity.

The training workflow evaluates validation data periodically and can evaluate a held-out test split after training.

An exported model can also be evaluated separately:

```bash
muntai evaluate \
    --model-dir ./muntai_runs/tinystories/inference \
    --dataset-dir ./muntai_data \
    --config config.yaml \
    --split test
```

Save evaluation results:

```bash
muntai evaluate \
    --model-dir ./muntai_runs/tinystories/inference \
    --dataset-dir ./muntai_data \
    --config config.yaml \
    --split test \
    --output ./evaluation_results.json
```

## Text generation

```bash
muntai generate \
    --model-dir ./muntai_runs/tinystories/inference \
    --prompt "Once upon a time" \
    --max-new-tokens 100 \
    --temperature 0.8 \
    --top-k 50 \
    --device auto
```

The inference API is also available in Python:

```python
from muntai import Muntai

model = Muntai.from_pretrained(
    "./muntai_runs/tinystories/inference"
)

print(
    model.generate(
        "Once upon a time",
        max_new_tokens=100,
    )
)
```

## Original model experiment

The original Muntai model used the following configuration:

| Setting | Value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Parameters | 5,322,240 |
| Vocabulary size | 8,192 |
| Context length | 256 |
| Embedding dimension | 256 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Dropout | 0.1 |
| Training steps | 10,000 |
| Batch size | 32 |
| Learning rate | 0.0003 |
| Warmup steps | 300 |
| Optimizer | AdamW |

The original experiment was trained on an NVIDIA Tesla T4.

Historical evaluation results:

| Metric | Result |
|---|---:|
| Validation loss | 2.281218 |
| Validation perplexity | 9.788598 |
| Test loss | 2.260713 |
| Test perplexity | 9.589923 |

The test result was calculated over 100 deterministic batches, not over every token in the complete test corpus.

These results describe the original model experiment. A new training run may produce different results due to dataset revisions, tokenizer construction, software versions, hardware, and training conditions.

## Architecture

Muntai uses a pre-layer-normalized decoder-only Transformer.

| Component | Configuration |
|---|---:|
| Vocabulary size | 8,192 |
| Context length | 256 |
| Embedding dimension | 256 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Activation | GELU |
| Normalization | LayerNorm |
| Embeddings | Tied input/output |

The implementation includes token embeddings, learned positional embeddings, causal multi-head self-attention, feed-forward layers, residual connections, layer normalization, and autoregressive generation.

## Repository structure

```text
muntai/
├── src/
│   └── muntai/
│       ├── __init__.py
│       ├── __main__.py
│       ├── api.py
│       ├── cli.py
│       ├── config.py
│       ├── experiment.py
│       ├── model.py
│       ├── checkpointing/
│       ├── data/
│       ├── evaluation/
│       ├── export/
│       ├── tokenizers/
│       └── training/
├── pyproject.toml
├── LICENSE
├── README.md
└── .gitignore
```

## Licensing

The Muntai Python source code is distributed under the MIT License. See `LICENSE`.

The MIT license for the source code does not automatically apply to separately distributed model weights, tokenizer assets, or datasets. Those components remain subject to their respective licenses and terms.

The original TinyStories dataset is distributed under the Community Data License Agreement – Sharing, Version 1.0 (CDLA-Sharing-1.0).

Dataset: https://huggingface.co/datasets/roneneldan/TinyStories

Dataset license: https://cdla.dev/sharing-1-0/

The dataset is not redistributed as part of this repository.

The tokenizer is maintained separately:

https://github.com/junaidte14/junaid-bpe-tokenizer

## Limitations and intended use

Muntai is an educational and research-oriented language-model project.

The original pretrained model has not undergone instruction fine-tuning or safety alignment. It is not a validated conversational assistant, autonomous agent, or reliable decision-making system.

Known limitations include:

- Limited long-range narrative coherence.
- Repetition and semantic inconsistencies.
- No validated question-answering capability.
- No trained tool-calling capability.
- No validated autonomous-agent execution capability.
- A context window of 256 tokens in the original model configuration.

Do not give the model direct authority to execute external actions or access sensitive resources.

## Development and testing

Install development dependencies:

```bash
pip install -e ".[dev]"
```

Run the test suite:

```bash
python -m pytest -v
```

## Project

**Project:** Muntai  
**Package version:** 0.2.0  
**Author:** Junaid Hassan  
**GitHub:** https://github.com/junaidte14/muntai  
**Tokenizer:** https://github.com/junaidte14/junaid-bpe-tokenizer
