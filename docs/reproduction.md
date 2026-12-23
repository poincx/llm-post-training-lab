# Reproduction Guide

This guide describes how to reproduce the experiments in the LLM Post-Training Lab, including environment setup, model training, evaluation, and result verification.

## 1. Requirements

### Hardware

The experiments were conducted with:

- NVIDIA GeForce RTX 4060 Laptop GPU
- 8 GB GPU memory
- BF16 support
- Linux

The training scripts require CUDA.

### Software

The project uses:

- Python 3.14.10
- PyTorch 2.15.0+cu134
- Transformers 5.23.0
- TRL 1.19.0
- PEFT 0.22.0
- uv for Python environment and dependency management

Dependency constraints are recorded in `pyproject.toml`; exact resolved versions are recorded in `uv.lock`.

## 2. Environment Setup

Clone the repository and enter the project directory:

```bash
git clone <repository-url>
cd llm-post-training-lab
```

Install the project dependencies using uv:

```bash
uv sync
```

Verify the Python and CUDA environment:

```bash
uv run python --version

uv run python -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
"
```

The training scripts require a CUDA-enabled PyTorch installation and a compatible NVIDIA driver.

## 3. Model Preparation

The base model is:

```text
Qwen/Qwen3-0.6B-Base
```

The training and evaluation configs pin the base-model Hub revision:

```text
da87bfb608c14b7cf20ba1ce41287e8de496c0cd
```

Both training scripts load the model with `local_files_only=True`. Ensure the model and tokenizer for that revision are available in the local Hugging Face cache before starting training.

The SFT and GRPO adapters are stored separately:

```text
experiments/runs/
├── sft_lora/train/          # archived SFT adapter
└── grpo_gsm8k/train/        # archived GRPO adapter
```

These adapters are **independent branches** trained from the same base model:
`scripts/train/sft.py` and `scripts/train/grpo.py` both load
`Qwen/Qwen3-0.6B-Base` directly, and the GRPO run does not load the SFT adapter.
No SFT → GRPO chained experiment is included in this repository.

Each formal run stores committed evidence (`README.md`, `metadata.json`,
`summary.json`, `config/*.yaml`, `eval/<task>/metrics.json`) alongside ignored
local outputs (`train/` and per-task predictions/evaluation files). See
`experiments/README.md` for the full layout and schema.

## 4. Dataset Preparation

The repository includes the following preparation scripts:

| Script                                  | Purpose                              |
| --------------------------------------- | ------------------------------------ |
| `scripts/prepare/tulu3.py`      | Prepare the Tulu 3 SFT dataset       |
| `scripts/prepare/grpo_gsm8k.py` | Prepare the GRPO GSM8K training data |
| `scripts/prepare/gsm8k.py`      | Prepare GSM8K evaluation data        |
| `scripts/prepare/ifeval.py`     | Prepare IFEval data                  |
| `scripts/prepare/arc_easy.py`   | Prepare ARC-Easy data                |

Inspect each script's supported arguments before execution. This guide does not assume undocumented command-line options.

### 4.1 Evaluation Datasets

The evaluation pipeline uses the following datasets:

| Task     | Dataset           | Configuration | Split   |
| -------- | ----------------- | ------------- | ------- |
| GSM8K    | `openai/gsm8k`    | `main`        | `test`  |
| IFEval   | `google/IFEval`   | —             | `train` |
| ARC-Easy | `allenai/ai2_arc` | `ARC-Easy`    | `test`  |

The evaluation configuration uses `sample_size: 0`, which selects the complete configured split file. For IFEval this is the full `train` split.

Prepare the evaluation files with:

```bash
uv run python -m scripts.prepare.gsm8k --limit 0
uv run python -m scripts.prepare.ifeval --limit 0
uv run python -m scripts.prepare.arc_easy --limit 0
```

The prepared evaluation files are expected at:

```text
data/
├── gsm8k/
│   └── test-all.jsonl
├── ifeval/
│   └── test-all.jsonl
└── arc_easy/
    └── test-all.jsonl
```

Each prepared evaluation JSONL file has a matching `*.metadata.json` provenance file.

The Hub-backed preparation scripts resolve the current dataset revision at run time; they do not pin the historical revisions. To reproduce the archived datasets exactly, compare the generated revisions and files with the revisions and SHA-256 checksums in the [Evaluation Protocol](evaluation-protocol.md).

### 4.2 SFT Dataset

The SFT dataset is prepared from the Tulu 3 SFT mixture.

The completed experiment used the local snapshot at `/data/datasets/tulu-3-sft-mixture`. Prepare the subset with:

```bash
uv run python -m scripts.prepare.tulu3 \
    --dataset-path /path/to/tulu-3-sft-mixture
```

Expected files:

```text
data/tulu3/
├── train.jsonl
├── validation.jsonl
└── metadata.json
```

The completed experiment used:

- 4,500 training samples
- 500 validation samples
- 10 selected data sources
- 450 training and 50 validation samples per source

The SFT training script defaults to these data paths.

### 4.3 GRPO Dataset

GRPO uses a prepared GSM8K training file:

```text
data/grpo/gsm8k_train.jsonl
```

The completed experiment used 7,473 training samples.

The GSM8K training split and test split are separate. The test split contains 1,319 samples and is reserved for evaluation.

Prepare the GRPO training file with:

```bash
uv run python -m scripts.prepare.gsm8k --split train --limit 0
uv run python -m scripts.prepare.grpo_gsm8k
```

The first command writes `data/gsm8k/train.jsonl`; the second reads it and writes `data/grpo/gsm8k_train.jsonl` plus its metadata file, including SHA-256 checksums and their source markers for the input and output JSONL files. The checksum for the archived training JSONL was computed after the completed experiment and is marked as `retroactive_file_hash`.

## 5. Supervised Fine-Tuning

The SFT branch trains a LoRA adapter from `Qwen/Qwen3-0.6B-Base`.

The SFT training entry point is:

```text
scripts/train/sft.py
```

Run training with the default paths and parameters, choosing a fresh run id
because the archived `sft_lora` run is immutable:

```bash
uv run python -m scripts.train.sft \
    --config configs/train/sft.yaml \
    --run-id sft_lora_repro
```

This loads `configs/train/sft.yaml` by default. Running without `--run-id`
targets the archived `sft_lora` run and is rejected instead of overwriting it.
All entry points in this repository are invoked as modules (`python -m ...`).

The configuration defaults include:

| Parameter                | Value                         |
| ------------------------ | ----------------------------- |
| Config file              | `configs/train/sft.yaml`      |
| Training data            | `data/tulu3/train.jsonl`      |
| Validation data          | `data/tulu3/validation.jsonl` |
| Run output               | `experiments/runs/sft_lora/train` (archived) |
| Epochs                   | 2                             |
| Learning rate            | 2e-4                          |
| Per-device batch size    | 1                             |
| Gradient accumulation    | 16                            |
| Maximum sequence length  | 2,048                         |
| LoRA rank                | 16                            |
| BF16                     | enabled                       |
| Activation checkpointing | enabled                       |

The script also supports selecting another configuration and optional CLI overrides:

```bash
uv run python -m scripts.train.sft \
    --config configs/train/sft.yaml \
    --run-id sft_lora_repro \
    --max-steps 100 \
    --max-train-samples 500 \
    --max-eval-samples 100

uv run python -m scripts.train.sft --help
```

`experiment.run_id` defaults to the archived `sft_lora`; reruns must pass a new
`--run-id` (or edit the config) because published runs are immutable. The
resulting adapter, config snapshot, and metadata are saved under:

```text
experiments/runs/<run_id>/
├── config/train.yaml
├── metadata.json
├── summary.json
└── train/
```

## 6. GRPO Training

GRPO is an independent branch that trains a fresh LoRA adapter directly from
`Qwen/Qwen3-0.6B-Base`. This section does not continue from the SFT adapter
produced in Section 5.

The GRPO training entry point is:

```text
scripts/train/grpo.py
```

The training configuration is stored in:

```text
configs/train/grpo.yaml
```

Important settings include:

| Parameter                 |   Value |
| ------------------------- | ------: |
| Maximum steps             |     100 |
| Learning rate             |    1e-5 |
| Per-device batch size     |       1 |
| Gradient accumulation     |       4 |
| Number of generations     |       4 |
| Maximum completion length |     512 |
| Temperature               |     0.7 |
| Top-p                     |     0.9 |
| Repetition penalty        |     1.1 |
| LoRA rank                 |       8 |
| KL coefficient            |     0.0 |
| Clipping parameter        |     0.2 |
| Loss type                 |    DAPO |
| Reward scaling            |   group |
| BF16                      | enabled |
| Activation checkpointing  | enabled |

The reward function evaluates the final numerical answer against the GSM8K reference answer.

The completed experiment produced the adapter under:

```text
experiments/runs/grpo_gsm8k/train/
```

Run training with:

```bash
uv run python -m scripts.train.grpo \
    --config configs/train/grpo.yaml \
    --run-id grpo_gsm8k_repro
```

The archived run uses `run_id: grpo_gsm8k`; reruns must use a new `run_id` so
the archived evidence is not overwritten.

Supported command-line options:

```bash
uv run python -m scripts.train.grpo --help
```

| Option                | Purpose                         |
| --------------------- | ------------------------------- |
| `--config`            | Select training configuration   |
| `--run-id`            | Override `experiment.run_id`    |
| `--max-steps`         | Override maximum training steps |
| `--max-train-samples` | Limit training samples          |

The configuration sets `max_steps: 100` and writes training outputs to
`experiments/runs/<run_id>/train/`. The `--max-steps` and `--max-train-samples`
options can override the configured limits for shorter runs.

## 7. Evaluation

All evaluations use the unified entry point:

```text
scripts/eval/run.py
```

Before a full run, use the dry-run option to inspect the commands:

```bash
uv run python -m scripts.eval.run --dry-run
```

### 7.1 Base Model

```bash
uv run python -m scripts.eval.run \
    --config configs/eval/baseline.yaml \
    --run-id baseline_full_repro
```

Output:

```text
experiments/runs/baseline_full_repro/
├── config/eval.yaml
├── metadata.json
├── summary.json
└── eval/{gsm8k,ifeval,arc_easy}/metrics.json
```

**Archived-run note:** `experiments/runs/baseline_full` was produced with
`float16` and a plain completion-style GSM8K prompt. The current
`configs/eval/baseline.yaml` specifies `bfloat16`, and the current inference
code renders GSM8K prompts with the chat template. Re-running the current Base
configuration will therefore not exactly reproduce the archived baseline; the
archived run keeps its historical config snapshot and rejects overwriting under
the same `run_id`. See [Evaluation Protocol](evaluation-protocol.md).

### 7.2 SFT Model

```bash
uv run python -m scripts.eval.run \
    --config configs/eval/sft.yaml \
    --run-id sft_lora_eval_rerun
```

Output:

```text
experiments/runs/sft_lora_eval_rerun/
```

The archived evaluation lives in `experiments/runs/sft_lora/eval/`. The
evaluation loads the base model with the adapter at
`experiments/runs/sft_lora/train/`. Running with a new `--run-id` creates a
`kind: eval_only` run whose `metadata.json` references `source_run_id:
sft_lora` and the adapter SHA-256 instead of modifying the training run.

### 7.3 GRPO Model

```bash
uv run python -m scripts.eval.run \
    --config configs/eval/grpo.yaml \
    --run-id grpo_gsm8k_eval_rerun
```

Output:

```text
experiments/runs/grpo_gsm8k_eval_rerun/
```

The archived evaluation lives in `experiments/runs/grpo_gsm8k/eval/`. The
evaluation loads the base model with the adapter at
`experiments/runs/grpo_gsm8k/train/`. Use a new `--run-id` for eval-only reruns,
for example when changing evaluation settings such as repetition penalty.

### 7.4 Evaluation Configuration

All three experiments use the full configured evaluation splits and greedy decoding (`do_sample: false`).

| Task     | Maximum new tokens |
| -------- | -----------------: |
| GSM8K    |                512 |
| IFEval   |              1,024 |
| ARC-Easy |                 16 |

Protocol differences between model variants must be preserved when interpreting the results:

- Base and SFT GSM8K evaluation use the default repetition penalty of 1.0.
- GRPO GSM8K evaluation uses a repetition penalty of 1.1.
- IFEval and ARC-Easy use the same generation limits and repetition penalty across all three models.
- The archived Base run used `float16` and a plain GSM8K prompt, whereas SFT and GRPO used `bfloat16` and a ChatML-rendered GSM8K prompt. Stop-token handling also differed.

See [Evaluation Protocol](evaluation-protocol.md) for the complete evaluation specification.

## 8. Tests and Code Verification

Run the test suite:

```bash
uv run pytest -v
```

Check Python syntax:

```bash
uv run python -m compileall -q scripts src
```

The test suite includes tests for the GRPO objective implementation and its alignment with the installed TRL version.

## 9. Expected Outputs

After completing the experiments, the relevant output directories should include:

```text
experiments/runs/
├── baseline_full/
│   ├── README.md
│   ├── metadata.json
│   ├── summary.json
│   ├── config/eval.yaml
│   └── eval/{gsm8k,ifeval,arc_easy}/metrics.json
├── sft_lora/
│   ├── README.md
│   ├── metadata.json
│   ├── summary.json
│   ├── config/{train,eval}.yaml
│   ├── eval/{gsm8k,ifeval,arc_easy}/metrics.json
│   └── train/                       # ignored: adapter, checkpoints, logs
└── grpo_gsm8k/
    ├── README.md
    ├── metadata.json
    ├── summary.json
    ├── config/{train,eval}.yaml
    ├── eval/{gsm8k,ifeval,arc_easy}/metrics.json
    └── train/                       # ignored: adapter, checkpoints, logs
```

Each committed `eval/<task>/` directory contains `metrics.json`; ignored local
artifacts there include `predictions.jsonl`, `evaluation.json`, and
`run_metadata.json`. Ignored `train/` outputs include the adapter, checkpoints,
and trainer state (new runs also write `training_metadata.json`). Ignored artifact paths,
sizes, and SHA-256 hashes are recorded in each run's `metadata.json`; migrated
runs also keep the legacy `experiment_metadata.json` as an ignored artifact.
Metadata records the base model revision, model dtype, device map, evaluation or
training seed, and input dataset SHA-256 checksums. Provenance fields such as
`model_revision_source`, `dataset_sha256_source`, and `sha256_source` distinguish
values recorded at run time (`runtime_config`, `resolved_from_local_cache`,
`runtime_evaluation`, `runtime_training_start`, `runtime_preparation`) from
retroactive backfills (`retroactive_local_cache`, `retroactive_file_hash`). For
the archived runs, the base model revision was inferred from the local Hugging
Face cache and marked as `retroactive_local_cache`.

Human-readable reports are available under:

```text
reports/
├── analysis/
│   ├── gsm8k_failure_analysis.md
│   ├── gsm8k_rule4_audit_summary.md
│   ├── gsm8k_rule4_audit_base_summary.md
│   ├── gsm8k_rule4_audit_sft_summary.md
│   └── gsm8k_rule4_cross_model_audit.md
├── gsm8k_paired_analysis.md
├── ifeval_paired_analysis.md
├── arc_easy_paired_analysis.md
├── baseline_full.md
├── sft_comparison.md
└── grpo_results.md
```

Generated machine-readable analysis artifacts are stored separately:

```text
experiments/analysis/
├── README.md
├── gsm8k_paired_analysis.json        # committed lightweight summary
├── ifeval_paired_analysis.json       # committed lightweight summary
├── arc_easy_paired_analysis.json     # committed lightweight summary
├── gsm8k_rule4_audit_base.{csv,jsonl}   # ignored local per-sample data
├── gsm8k_rule4_audit_sft.{csv,jsonl}    # ignored local per-sample data
├── gsm8k_rule4_audit_grpo.{csv,jsonl}   # ignored local per-sample data
├── gsm8k_rule4_audit.{csv,jsonl}        # ignored legacy GRPO aliases
└── gsm8k_transition_cases.jsonl         # ignored local per-sample data
```

Validate the migrated evidence and report links before committing:

```bash
uv run python -m scripts.utils.validate_experiments
uv run python -m scripts.utils.validate_experiments --require-artifacts
uv run python -m scripts.utils.check_report_links
```

## 10. Reproducibility Considerations

Reproducing the experiment requires more than matching the model and training hyperparameters.

Pay attention to:

1. Dataset versions and prepared data files.
2. Exact dependency versions.
3. Tokenizer and chat-template configuration.
4. EOS and padding token configuration.
5. Generation parameters, including repetition penalty.
6. Training seeds and data seeds.
7. GPU architecture, driver, and CUDA environment.

Greedy decoding removes sampling randomness, but does not guarantee bitwise-identical results across different hardware and software environments.

The evaluation configuration's `model.dtype`, `model.device_map`, and `evaluation.seed` are passed to every inference subprocess. Greedy decoding still does not guarantee bitwise-identical results across different hardware and software environments.

## 11. Further Reading

- [Training Methodology](training.md)
- [Evaluation Protocol](evaluation-protocol.md)
- [GSM8K Failure Analysis](../reports/analysis/gsm8k_failure_analysis.md)
- [GSM8K Rule 4 Cross-Model Audit](../reports/analysis/gsm8k_rule4_cross_model_audit.md)
- [GSM8K Paired Statistical Analysis](../reports/gsm8k_paired_analysis.md)
- [IFEval Paired Statistical Analysis](../reports/ifeval_paired_analysis.md)
- [ARC-Easy Paired Statistical Analysis](../reports/arc_easy_paired_analysis.md)
- [Project README](../README.md)
