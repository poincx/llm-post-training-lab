# LLM Post-Training Lab

A reproducible experimental project for studying and implementing LLM post-training under limited GPU resources.

## Goals

- Implement supervised fine-tuning (SFT) for a small language model.
- Implement and evaluate Group Relative Policy Optimization (GRPO).
- Build a reproducible evaluation pipeline.
- Compare model performance across different training stages.

## Hardware

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- VRAM: 8 GB
- OS: CachyOS Linux

## Environment

- Python 3.14
- PyTorch
- Transformers
- Hugging Face Datasets
- uv

## Project Structure

```text
configs/       Experiment configurations
data/          Local datasets (not tracked by Git)
scripts/       Experiment entry points
src/           Core implementation
tests/         Unit tests
experiments/   Experiment outputs (not tracked by Git)
reports/       Experiment reports
```

## Current Progress

### M0: Baseline Evaluation

Model: `Qwen/Qwen3-0.6B-Base`

Dataset: GSM8K, first 50 examples from the test split.

| Metric          |   Result |
| --------------- | -------: |
| Examples        |       50 |
| Correct         |       30 |
| Incorrect       |       20 |
| Accuracy        |   60.00% |
| Peak GPU memory | 1.204 GB |

This is an initial smoke-test baseline, not a statistically robust benchmark result.

## Reproducibility

Dataset revision and selection metadata are stored alongside the local dataset.

Experiment predictions and metrics are stored under `experiments/` and are excluded from Git by default.

## License

To be determined.
