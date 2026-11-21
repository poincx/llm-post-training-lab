# Baseline Evaluation: Qwen3-0.6B-Base

## Overview

This experiment establishes the initial evaluation baseline for `Qwen/Qwen3-0.6B-Base` before post-training.

- Experiment: `baseline_050`
- Model: `Qwen/Qwen3-0.6B-Base`
- Data type: FP16
- Evaluation sample size: 50 per task
- Random seed: 42
- Decoding: Greedy (`do_sample: false`)

## Evaluation Tasks

| Task     | Dataset                        | Split | Samples | Primary Metric               |
| -------- | ------------------------------ | ----- | ------: | ---------------------------- |
| GSM8K    | `openai/gsm8k`                 | test  |      50 | Accuracy                     |
| IFEval   | `google/IFEval`                | train |      50 | Prompt-level strict accuracy |
| ARC-Easy | `allenai/ai2_arc` (`ARC-Easy`) | test  |      50 | Accuracy                     |

Each subset contains the first 50 examples from its original split.

## Results

| Task     | Metric                   | Result |
| -------- | ------------------------ | -----: |
| GSM8K    | Accuracy                 | 60.00% |
| IFEval   | Prompt-level strict      | 10.00% |
| IFEval   | Instruction-level strict | 23.68% |
| IFEval   | Prompt-level loose       | 16.00% |
| IFEval   | Instruction-level loose  | 27.63% |
| ARC-Easy | Accuracy                 | 78.00% |

These results are preliminary small-sample baselines, not full benchmark results.

## Directory Structure

- `config.yaml`: experiment configuration
- `environment.json`: runtime environment and Git commit
- `<task>/dataset_metadata.json`: dataset revision and subset metadata
- `<task>/predictions.jsonl`: model predictions
- `<task>/evaluation.json`: evaluation results

## Reproduction

The configuration, environment record, dataset metadata, predictions, and evaluation outputs are stored in this directory.

The original dataset preparation details are documented in `data/README.md`. Evaluation implementations and scripts are maintained in `src/post_training/evaluation/` and `scripts/`.

## Notes

- IFEval uses the official Google Research evaluation implementation vendored under `vendor/ifeval/`.
- The model is a Base model, not an instruction-tuned model. Its IFEval performance should be interpreted in that context.
- A sample size of 50 is intended for pipeline validation and initial comparison. Larger evaluation sets and statistical analysis are required for stronger conclusions.
