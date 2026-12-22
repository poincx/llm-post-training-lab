# LLM Post-Training Lab

A reproducible experimental study of LLM post-training, evaluation, and failure analysis under constrained GPU resources.

This project implements and evaluates supervised fine-tuning (SFT) and Group Relative Policy Optimization (GRPO) on a small language model. It emphasizes reproducible experiments, explicit evaluation protocols, statistical comparisons, and critical analysis of failure cases.

## Project Overview

**Base model:** `Qwen/Qwen3-0.6B-Base`

**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)

**Framework:** PyTorch, Hugging Face Transformers, TRL, PEFT

The project follows four stages:

1. Build a multi-task evaluation pipeline.
2. Establish a full-dataset baseline.
3. Fine-tune the model using LoRA-based SFT and GRPO.
4. Compare model performance and analyze statistical significance and failure cases.

## Key Results

The following table summarizes the full evaluation results across three model stages.

| Benchmark                 |       Base |        SFT |       GRPO |
| ------------------------- | ---------: | ---------: | ---------: |
| GSM8K Accuracy            | **66.11%** |     51.55% |     59.89% |
| IFEval Prompt Strict      |     15.90% |      9.43% | **16.27%** |
| IFEval Instruction Strict |     28.54% |     15.59% | **29.14%** |
| IFEval Prompt Loose       |     17.56% |      9.98% | **18.48%** |
| IFEval Instruction Loose  |     30.22% |     16.07% | **31.18%** |
| ARC-Easy Accuracy         |     77.69% | **78.45%** |     77.78% |

Evaluation sample sizes:

- GSM8K: 1,319
- IFEval: 541
- ARC-Easy: 2,376

### Main Findings

- **SFT showed substantial regression on GSM8K and IFEval.** The model's instruction-following and mathematical performance both declined.
- **GRPO recovered part of the regression.** GSM8K accuracy improved by 8.34 percentage points over SFT. IFEval scores also recovered and slightly exceeded Base, although these small IFEval differences were not tested for statistical significance.
- **GRPO did not outperform Base on GSM8K.** Its accuracy remained 6.22 percentage points below the baseline.
- **ARC-Easy remained relatively stable** across all three stages, with differences under one percentage point.

All results come from a single training run per stage. Only the GSM8K comparisons have paired significance tests; IFEval and ARC-Easy results are descriptive. These results demonstrate that post-training does not guarantee improvements across tasks. The outcomes depend on training data, optimization settings, reward design, and evaluation methodology.

## Statistical Analysis

Because all three models were evaluated on the same GSM8K test examples, the GSM8K comparisons use paired statistical methods.

- Exact McNemar tests for paired accuracy comparisons.
- Holm correction for multiple comparisons.
- Paired bootstrap with 10,000 resamples and a fixed random seed of 42.
- 95% percentile confidence intervals for accuracy differences.

**Protocol note:** The completed evaluations differ between stages: GRPO GSM8K uses `repetition_penalty: 1.1` while Base and SFT use 1.0; Base was run in `float16` with a plain GSM8K prompt, whereas SFT and GRPO used `bfloat16` with a ChatML-rendered GSM8K prompt and dual stop-token IDs. These differences may partly explain the observed gaps. See [Evaluation Protocol](docs/evaluation-protocol.md) for details. The statistical tests below cover only the three GSM8K comparisons; IFEval and ARC-Easy were not tested for significance.

| Comparison  | Accuracy Difference | 95% Bootstrap CI | Holm-adjusted p |
| ----------- | ------------------: | ---------------: | --------------: |
| SFT − Base  |           -14.56 pp | [-17.36, -11.60] |        1.24e-21 |
| GRPO − SFT  |            +8.34 pp |  [+5.38, +11.30] |         1.05e-7 |
| GRPO − Base |            -6.22 pp |   [-8.72, -3.64] |         2.97e-6 |

All three differences are statistically significant after Holm correction.

A sensitivity analysis examined two confirmed GRPO evaluation false positives. Excluding these cases reduced GRPO accuracy from 59.89% to 59.74%, without changing the overall conclusion. This check adjusted point estimates only; p-values and confidence intervals were not recomputed.

See [GSM8K Paired Statistical Analysis](reports/gsm8k_paired_analysis.md) for details.

## Technical Implementation

### Evaluation Pipeline

- Multi-task evaluation for GSM8K, IFEval, and ARC-Easy.
- Reproducible dataset selection and evaluation configuration.
- Prediction and metric serialization.
- Consistent evaluation inputs across model stages.
- Task-specific answer extraction and scoring.

### Supervised Fine-Tuning

- LoRA-based parameter-efficient fine-tuning.
- Tulu 3 SFT mixture as the training data source.
- 10 selected data sources, with 4,500 training and 500 validation examples.
- Chat-template configuration and assistant-only loss.
- Training with TRL's `SFTTrainer`, Transformers, and PEFT.

### Group Relative Policy Optimization

- GRPO training with TRL's `GRPOTrainer` and a LoRA adapter.
- Standalone reference implementation of core GRPO components in `src/llm_post_training_lab/objectives/grpo.py`, with unit tests.
- Group-relative advantage normalization, clipped policy objective and importance ratios, and KL divergence estimation.
- GSM8K verifiable reward based on extracted numerical answers.
- DAPO-style clipped loss with group reward scaling (`beta=0`), configured in `configs/train/grpo.yaml`.

The GRPO experiment used 100 training steps in a single run. Training reward did not exhibit sustained improvement, and the final model did not surpass the Base model on GSM8K.

## Failure Analysis

A dedicated audit of GRPO GSM8K predictions examines the limitations of numerical exact-match evaluation and generation behavior. The rule-4 audit covers the 904 predictions that reached the fallback numeric extractor (903 of which contained a number).

Key findings include:

- Among the 903 audited predictions, 29 completions were flagged by heuristic checks for repetitive or abnormal text patterns.
- Some generations echoed the prompt or instruction instead of answering the original question.
- The fallback answer extractor could extract numbers from echoed prompts or generated replacement questions.
- Two confirmed false positives were identified in the GRPO evaluation: example 666 (number taken from the echoed question) and example 166 (number taken from a generated replacement question).
- Some responses reached the correct final number despite containing incorrect intermediate reasoning.

These findings highlight an important distinction: matching the reference answer does not necessarily imply correct reasoning.

Detailed analysis and audit artifacts:

- [GSM8K Failure Analysis](reports/analysis/gsm8k_failure_analysis.md)
- [Rule 4 Audit Summary](reports/analysis/gsm8k_rule4_audit_summary.md)
- Rule 4 audit data: `experiments/analysis/gsm8k_rule4_audit.csv`, `experiments/analysis/gsm8k_rule4_audit.jsonl`
- Transition cases: `experiments/analysis/gsm8k_transition_cases.jsonl`

## Project Structure

```text
.
├── configs/
│   ├── eval/                # Evaluation manifests
│   ├── train/               # Training configurations
│   └── templates/           # Chat template resources
├── data/                    # Local datasets (not tracked; see data/README.md)
├── docs/                    # Evaluation protocol and methodology documentation
├── experiments/
│   ├── runs/                # Formal runs: committed lightweight evidence plus
│   │                        # ignored train/eval large artifacts
│   ├── analysis/            # Committed paired-analysis JSON + ignored audit data
│   └── scratch/             # Ignored smoke tests, backups, temporary runs
├── reports/
│   ├── analysis/            # Human-readable failure analysis reports
│   ├── baseline_full.md
│   ├── sft_comparison.md
│   ├── grpo_results.md
│   └── gsm8k_paired_analysis.md
├── scripts/                 # Training, inference, evaluation, and analysis scripts
├── src/                     # Core evaluation, reward, and GRPO objective code
├── tests/                   # Unit tests (including GRPO objective checks)
├── vendor/                  # Vendored official IFEval evaluator (pinned upstream)
├── LICENSE
├── pyproject.toml
└── uv.lock
```

## Reproducibility

### Environment

The experiments were conducted with:

- OS: CachyOS Linux
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
- Python: 3.14.10
- PyTorch: 2.15.0+cu134
- Transformers: 5.23.0
- TRL: 1.19.0
- PEFT: 0.22.0

Dependencies are managed with `uv`.

### Setup

Prerequisites: Linux with an NVIDIA CUDA GPU that supports BF16. The training scripts require CUDA. The base model weights must be available in the local Hugging Face cache because the training scripts load the model with `local_files_only=True`.

```bash
git clone <repository-url>
cd llm-post-training-lab

uv sync

# Pre-download the pinned base model revision into the local Hugging Face cache
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B-Base', revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd')"
```

### Tests

```bash
uv run pytest -v
```

### Experiment Reproduction

Evaluation manifests live in `configs/eval/` (`baseline.yaml`, `sft.yaml`, `grpo.yaml`). Training configurations live in `configs/train/` (`sft.yaml`, `grpo.yaml`). Executable scripts are grouped by stage under `scripts/` (`prepare/`, `train/`, `eval/`, `analysis/`, `utils/`) and invoked as modules with `python -m scripts.<stage>.<module>`.

The main experiment stages are:

```bash
# 1. Prepare the full evaluation datasets
uv run python -m scripts.prepare.gsm8k --limit 0
uv run python -m scripts.prepare.ifeval --limit 0
uv run python -m scripts.prepare.arc_easy --limit 0

# 2. Run Base model evaluation (choose a new run_id; archived run_id is baseline_full)
uv run python -m scripts.eval.run --config configs/eval/baseline.yaml --run-id baseline_full_repro

# 3. Prepare Tulu 3 SFT data (pass --dataset-path to a local allenai/tulu-3-sft-mixture snapshot) and train the LoRA adapter
uv run python -m scripts.prepare.tulu3 --dataset-path /path/to/tulu-3-sft-mixture
uv run python -m scripts.train.sft --config configs/train/sft.yaml --run-id sft_lora_repro

# 4. Prepare GSM8K GRPO data and train the GRPO adapter
uv run python -m scripts.prepare.gsm8k --split train --limit 0
uv run python -m scripts.prepare.grpo_gsm8k
uv run python -m scripts.train.grpo --config configs/train/grpo.yaml --max-steps 100 --run-id grpo_gsm8k_repro

# 5. Evaluate the fine-tuned stages on the same benchmark examples
#    (Archived adapters in train/ are not committed; set model.adapter_run_id in
#     configs/eval/{sft,grpo}.yaml to your new training run_id before running)
uv run python -m scripts.eval.run --config configs/eval/sft.yaml --run-id sft_lora_eval_rerun
uv run python -m scripts.eval.run --config configs/eval/grpo.yaml --run-id grpo_gsm8k_eval_rerun

# 6. Run paired statistical analysis and failure audits
uv run python -m scripts.analysis.paired_gsm8k
uv run python -m scripts.analysis.audit_gsm8k_rule4
uv run python -m scripts.analysis.export_transition_cases

# 7. Validate committed run evidence and report links
uv run python -m scripts.utils.validate_experiments
uv run python -m scripts.utils.validate_experiments --require-artifacts
uv run python -m scripts.utils.check_report_links
```

`scripts/prepare/tulu3.py` defaults `--dataset-path` to `/data/datasets/tulu-3-sft-mixture`; pass `--dataset-path` pointing to a local `allenai/tulu-3-sft-mixture` disk snapshot saved via `datasets` (`save_to_disk`). Published runs under `experiments/runs/<run_id>/` are immutable; use a new `--run-id` for reruns or eval-only evaluations. See [Experiments Guide](experiments/README.md) for the run layout and metadata schema. Use `--overwrite` with `scripts/eval/run.py` only within a new/scratch run_id to regenerate predictions.

See [Reproduction Guide](docs/reproduction.md), [Evaluation Protocol](docs/evaluation-protocol.md), and the individual experiment reports for full setup details, dataset revisions, evaluation settings, and results.

Dataset files, model checkpoints, and large experiment outputs are kept outside version control. Model revisions and dataset/input SHA-256 checksums are recorded in configs and run metadata where available. The archived runs did not capture the base-model Hub revision at run time; the recorded revision (`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`) was inferred from the local Hugging Face cache after the fact. The GRPO training JSONL checksum was computed from the surviving prepared file after the experiment. Both cases use structured provenance fields (`model_revision_source: "retroactive_local_cache"`, `output_sha256_source: "retroactive_file_hash"`) to distinguish them from values recorded at run time.

## Limitations

- Experiments use a relatively small 0.6B-parameter model and limited GPU resources.
- Each model stage was trained once; reported confidence intervals reflect test-set sampling uncertainty, not training-seed variance.
- The GRPO run is limited to 100 training steps and does not establish the effectiveness of GRPO under broader training conditions.
- The archived Base evaluation used `float16` and a plain GSM8K prompt, while SFT/GRPO used `bfloat16`, a ChatML-rendered GSM8K prompt, dual stop-token IDs, and (for GRPO GSM8K) `repetition_penalty: 1.1`.
- GSM8K exact-match evaluation does not verify reasoning correctness.
- Numerical answer extraction can produce false positives, particularly when generations contain prompt echoes or unrelated numbers.
- The experiments do not establish generalization beyond the evaluated benchmarks.
- Potential overlap between pretraining data and evaluation datasets cannot be ruled out.

## Project Status

| Milestone | Description                                                       | Status   |
| --------- | ----------------------------------------------------------------- | -------- |
| M1        | Multi-task evaluation framework                                   | Complete |
| M2        | Full baseline evaluation                                          | Complete |
| M3        | LoRA-based supervised fine-tuning                                 | Complete |
| M4        | GRPO implementation, training, and evaluation                     | Complete |
| M5        | Statistical analysis, failure analysis, and release documentation | Complete |

## License

This project is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the full license text. Vendored IFEval code under `vendor/ifeval/` retains its original Apache-2.0 copyright notices (see `vendor/ifeval/UPSTREAM.md`). Datasets and model weights are not redistributed in this repository and remain subject to their respective upstream licenses.
