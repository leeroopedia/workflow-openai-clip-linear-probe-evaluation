# CLIP Linear Probe Evaluation

> Evaluate the quality of CLIP visual representations by training a simple linear classifier on frozen image features.

## Overview

### What is this?

This workflow measures how good CLIP image embeddings are as general-purpose visual features. Instead of using CLIP's zero-shot text-matching capabilities, it extracts image feature vectors from the frozen vision encoder and trains a logistic regression classifier on top. The resulting classification accuracy tells you how much visual understanding is captured in the features.

### Why use this?

Linear probe evaluation is the standard protocol in representation learning research for assessing feature quality. It answers the question: "If I freeze these features and only train a simple classifier, how well can I distinguish between classes?" This avoids the confounds of fine-tuning and provides a fair comparison across different pretrained models.

Without this workflow, you would need to manually coordinate feature extraction across dataset splits, handle GPU/CPU data movement, configure scikit-learn correctly, and manage the evaluation pipeline yourself.

### When to use this?

Use this workflow when you need to:

- **Benchmark CLIP features** on a specific labeled dataset
- **Compare CLIP variants** (e.g., ViT-B/32 vs ViT-L/14) on downstream tasks
- **Evaluate representation quality** without GPU-intensive fine-tuning
- **Reproduce linear probe results** from the CLIP paper

**Example use cases:**
- Measuring ViT-B/32 accuracy on CIFAR-100 to compare against published benchmarks
- Sweeping regularization strength (C) to find the optimal classifier configuration
- Evaluating whether a larger CLIP model justifies its compute cost for your task

---

## Quick Start

### Prerequisites

- Python 3.10+
- GPU recommended for feature extraction (CPU works but is slower)
- ~170 MB disk space for CIFAR-100 dataset download
- ~340 MB for ViT-B/32 model weights (downloaded automatically)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openai-clip-linear-probe-evaluation.git
cd workflow-openai-clip-linear-probe-evaluation
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

### Basic Usage

```bash
# Run with default settings (ViT-B/32 on CIFAR-100)
python scripts/evaluate.py

# Specify a different model
python scripts/evaluate.py --model ViT-L/14

# Custom regularization strength
python scripts/evaluate.py --C 1.0

# Force CPU
python scripts/evaluate.py --device cpu
```

---

## Project Structure

```
workflow-openai-clip-linear-probe-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py          # Dataset loading (CIFAR-100, etc.)
│   ├── features/
│   │   ├── __init__.py
│   │   └── extractor.py        # CLIP model loading and feature extraction
│   └── evaluation/
│       ├── __init__.py
│       └── classifier.py       # Logistic regression training and evaluation
└── scripts/
    ├── evaluate.py             # Main evaluation entry point
    └── sweep.py                # Hyperparameter sweep over C values
```

**Why this structure?** The workflow has three distinct stages — data loading, feature extraction, and classifier evaluation — each placed in its own module under `src/`. Entry-point scripts in `scripts/` orchestrate the pipeline and handle CLI arguments. Configuration is separated into `config/` so experiments can be reproduced by sharing YAML files.

---

## Configuration

All settings can be specified in `config/default.yaml` and overridden via CLI flags.

### Key Parameters

| Parameter | Description | Default | CLI Flag |
|-----------|-------------|---------|----------|
| `model.name` | CLIP model variant | `ViT-B/32` | `--model` |
| `model.device` | Compute device | `auto` | `--device` |
| `dataset.name` | Target dataset | `cifar100` | `--dataset` |
| `dataset.batch_size` | Batch size for feature extraction | `100` | `--batch-size` |
| `classifier.C` | Inverse regularization strength | `0.316` | `--C` |
| `classifier.max_iter` | Max solver iterations | `1000` | `--max-iter` |
| `features.normalize` | L2-normalize features | `true` | — |

### Available CLIP Models

| Model | Embedding Dim | Expected CIFAR-100 Accuracy |
|-------|--------------|----------------------------|
| `RN50` | 1024 | ~72% |
| `RN101` | 512 | ~74% |
| `ViT-B/32` | 512 | ~78% |
| `ViT-B/16` | 512 | ~80% |
| `ViT-L/14` | 768 | ~85% |

---

## Detailed Usage

### Step-by-Step Guide

The evaluation pipeline follows these steps:

1. **Load CLIP model** — Downloads and initializes the pretrained CLIP vision encoder
2. **Prepare dataset** — Loads CIFAR-100 (or other supported dataset) with CLIP preprocessing
3. **Extract features** — Passes all images through the frozen encoder to get feature vectors
4. **Train classifier** — Fits a logistic regression model on training features
5. **Evaluate** — Measures classification accuracy on the test set

### Hyperparameter Sweep

The regularization parameter `C` significantly affects accuracy. Use the sweep script to find the optimal value:

```bash
# Default sweep over common C values
python scripts/sweep.py

# Custom C values
python scripts/sweep.py --C-values 0.01 0.1 0.316 1.0 10.0 100.0

# Sweep with a specific model
python scripts/sweep.py --model ViT-L/14 --C-values 0.1 0.316 1.0 3.16
```

The sweep extracts features once and reuses them across all C values.

### Using a Custom Config

```bash
# Copy and modify the default config
cp config/default.yaml config/my_experiment.yaml
# Edit config/my_experiment.yaml as needed

python scripts/evaluate.py --config config/my_experiment.yaml
```

### Feature Caching

To avoid re-extracting features across runs, enable caching in the config:

```yaml
features:
  cache_dir: "~/.cache/clip_features"
```

---

## References

- [OpenAI CLIP Repository](https://github.com/openai/CLIP)
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (Radford et al., 2021)
- [CIFAR-100 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009)

---

## License

MIT License
