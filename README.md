# LLM Post-Training Lab

A reproducible experimental study of LLM post-training, evaluation, and failure analysis under constrained GPU resources.

This project implements and evaluates supervised fine-tuning (SFT) and Group Relative Policy Optimization (GRPO) on a small language model. It emphasizes reproducible experiments, explicit evaluation protocols, statistical comparisons, and critical analysis of failure cases.

## Project Overview

**Base model:** `Qwen/Qwen3-0.6B-Base`

**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)

**Framework:** PyTorch, Hugging Face Transformers, TRL, PEFT

The project follows four steps:

1. Build a multi-task evaluation pipeline.
2. Establish a full-dataset baseline.
3. Fine-tune the model using LoRA-based SFT and GRPO.
4. Compare model performance and analyze statistical significance and failure cases.

## Experimental Topology

SFT and GRPO are **independent branches** trained from the same base model:

```text
Qwen/Qwen3-0.6B-Base
├── + LoRA SFT  (rank 16) → sft_lora
└── + LoRA GRPO (rank 8)  → grpo_gsm8k
```

The GRPO adapter is **not** initialized from the SFT adapter, and no SFT → GRPO
chained experiment was run. Comparisons between SFT and GRPO therefore compare
two independently trained model branches rather than sequential post-training
stages. Training GRPO directly from Base is a controlled design choice for this
small-scale study, not the standard SFT-then-RL pipeline.

## Key Results

The following table summarizes the full evaluation results for the three
model variants (Base and the two independent fine-tuned branches).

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

- **SFT showed substantial regression on GSM8K and IFEval.** The model's instruction-following and mathematical performance both declined; both regression directions remained significant after Holm correction.
- **The independent GRPO branch scored higher than SFT.** GSM8K accuracy was 8.34 percentage points above SFT, and IFEval scores were also higher than SFT on all four metrics. This compares two branches trained separately from Base; it does not represent recovery from an SFT checkpoint.
- **GRPO did not outperform Base on GSM8K.** Its accuracy remained 6.22 percentage points below the baseline. On IFEval, the small positive GRPO − Base differences were not statistically significant, and equivalence at ±2 pp was not established.
- **ARC-Easy remained relatively stable** across all three model variants: no pairwise accuracy difference was statistically significant, all three comparisons were equivalent within a ±2 pp margin, but only GRPO vs Base was equivalent within ±1 pp.

The same Rule 4 extraction audit was applied to Base, SFT, and GRPO. Two confirmed GRPO false positives (example IDs 166 and 666) were set to zero and all paired inference was recomputed; no Base or SFT false positives were found. The corrected results keep the same conclusions (GRPO − SFT = +8.19 pp, Holm p = 1.85 × 10⁻⁷; GRPO − Base = −6.37 pp, Holm p = 1.54 × 10⁻⁶).

All results come from a single training run per model variant. Paired significance analyses cover all three benchmarks (with cluster-aware inference for IFEval instruction-level metrics and equivalence tests for ARC-Easy); they capture test-set sampling uncertainty, not training-seed variance. These results demonstrate that post-training does not guarantee improvements across tasks. The outcomes depend on training data, optimization settings, reward design, and evaluation methodology.

## Statistical Analysis

Because all three models were evaluated on the same benchmark examples, comparisons use paired statistical methods across all three tasks.

- Exact McNemar tests for paired example-level accuracy comparisons.
- Holm-Bonferroni correction within task-specific pre-specified comparison families.
- Paired bootstrap with 10,000 resamples and a fixed random seed of 42, reporting 95% confidence intervals for differences.
- Effect sizes (absolute differences, matched-pairs odds ratios, NNT).
- For IFEval instruction-level metrics, prompt-clustered inference: cluster-robust paired t tests, prompt-cluster bootstrap, and design-effect diagnostics.
- For ARC-Easy, paired TOST equivalence tests at ±1 pp (primary) and ±2 pp (sensitivity), plus a secondary paired analysis of unparsed-answer rates.
- For IFEval, paired TOST equivalence tests at ±2 pp (primary) and ±1 pp (sensitivity).

**Protocol note:** The completed evaluations differ between model variants: GRPO GSM8K uses `repetition_penalty: 1.1` while Base and SFT use 1.0; Base was run in `float16` with a plain GSM8K prompt, whereas SFT and GRPO used `bfloat16` with a ChatML-rendered GSM8K prompt and dual stop-token IDs. These differences may partly explain the observed gaps. See [Evaluation Protocol](docs/evaluation-protocol.md) for details.

| Comparison  | Accuracy Difference | 95% Bootstrap CI | Holm-adjusted p |
| ----------- | ------------------: | ---------------: | --------------: |
| SFT − Base  |           -14.56 pp | [-17.36, -11.60] |        1.24e-21 |
| GRPO − SFT  |            +8.34 pp |  [+5.38, +11.37] |         1.05e-7 |
| GRPO − Base |            -6.22 pp |   [-8.79, -3.64] |         2.97e-6 |

All three GSM8K differences are statistically significant after Holm correction. On IFEval, SFT−Base and GRPO−SFT differences are significant after Holm correction, while GRPO−Base differences are not significant and are not equivalent within ±2 pp. On ARC-Easy, no accuracy difference is significant; all three comparisons are equivalent within ±2 pp, but only GRPO vs Base is equivalent within ±1 pp.

The GSM8K Rule 4 audit was applied with the same rules to all three model variants. It found no confirmed Base or SFT false positives, retained the one SFT review candidate (example 664) as correct, and confirmed two GRPO false positives (examples 166 and 666). Setting only those two GRPO scores to zero and recomputing all three comparisons gives GRPO accuracy 59.74%, GRPO − SFT = +8.19 pp (95% CI [+5.23, +11.14], Holm p = 1.85 × 10⁻⁷), and GRPO − Base = −6.37 pp (95% CI [−8.87, −3.79], Holm p = 1.54 × 10⁻⁶). The sensitivity analysis therefore supports the same conclusions as the primary analysis.

See [GSM8K Paired Statistical Analysis](reports/gsm8k_paired_analysis.md), [IFEval Paired Statistical Analysis](reports/ifeval_paired_analysis.md), and [ARC-Easy Paired Statistical Analysis](reports/arc_easy_paired_analysis.md) for details.

## Technical Implementation

### Evaluation Pipeline

- Multi-task evaluation for GSM8K, IFEval, and ARC-Easy.
- Reproducible dataset selection and evaluation configuration.
- Prediction and metric serialization.
- Consistent evaluation inputs across model variants.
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

Dedicated audits of GSM8K predictions examine the limitations of numerical exact-match evaluation and generation behavior. The Rule 4 audit now applies the same extraction and review rules to Base, SFT, and GRPO predictions: Base had 258 audited Rule 4 samples with a number, SFT reached Rule 4 on 913 predictions (910 with a number), and GRPO reached Rule 4 on 904 predictions (903 with a number).

Key findings include:

- Among the 903 GRPO audited predictions, 29 completions were flagged by heuristic checks for repetitive or abnormal text patterns; SFT had 4 flagged completions, while Base had none.
- Some generations echoed the prompt or instruction instead of answering the original question.
- The fallback answer extractor could extract numbers from echoed prompts or generated replacement questions.
- Two confirmed false positives were identified in the GRPO evaluation: example 666 (number taken from the echoed question) and example 166 (number from a generated replacement question). The single SFT review candidate (example 664) was retained as correct; Base had no review candidates or false positives.
- Some responses reached the correct final number despite containing incorrect intermediate reasoning.

These findings highlight an important distinction: matching the reference answer does not necessarily imply correct reasoning.

Detailed analysis and audit artifacts:

- [GSM8K Failure Analysis](reports/analysis/gsm8k_failure_analysis.md)
- [Rule 4 Cross-Model Audit](reports/analysis/gsm8k_rule4_cross_model_audit.md)
- [GRPO Rule 4 Audit Summary](reports/analysis/gsm8k_rule4_audit_summary.md)
- Base and SFT audit summaries: `reports/analysis/gsm8k_rule4_audit_base_summary.md`, `reports/analysis/gsm8k_rule4_audit_sft_summary.md`
- Rule 4 audit data: `experiments/analysis/gsm8k_rule4_audit_{base,sft,grpo}.{csv,jsonl}` and the legacy GRPO paths `experiments/analysis/gsm8k_rule4_audit.{csv,jsonl}`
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
│   ├── analysis/            # Failure analysis and cross-model Rule 4 audit reports
│   ├── baseline_full.md
│   ├── sft_comparison.md
│   ├── grpo_results.md
│   ├── gsm8k_paired_analysis.md
│   ├── ifeval_paired_analysis.md
│   └── arc_easy_paired_analysis.md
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

The main experiment workflow is:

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

# 4. Prepare GSM8K GRPO data and train the GRPO adapter directly from Base
#    (an independent branch; do not load the SFT adapter from step 3)
uv run python -m scripts.prepare.gsm8k --split train --limit 0
uv run python -m scripts.prepare.grpo_gsm8k
uv run python -m scripts.train.grpo --config configs/train/grpo.yaml --max-steps 100 --run-id grpo_gsm8k_repro

# 5. Evaluate the fine-tuned branches on the same benchmark examples
#    (Archived adapters in train/ are not committed; set model.adapter_run_id in
#     configs/eval/{sft,grpo}.yaml to your new training run_id before running)
uv run python -m scripts.eval.run --config configs/eval/sft.yaml --run-id sft_lora_eval_rerun
uv run python -m scripts.eval.run --config configs/eval/grpo.yaml --run-id grpo_gsm8k_eval_rerun

# 6. Run paired statistical analysis and failure audits
uv run python -m scripts.analysis.paired_gsm8k
uv run python -m scripts.analysis.paired_ifeval
uv run python -m scripts.analysis.paired_arc_easy
uv run python -m scripts.analysis.audit_gsm8k_rule4
uv run python -m scripts.analysis.export_transition_cases

# 7. Validate committed run evidence and report links
uv run python -m scripts.utils.validate_experiments
uv run python -m scripts.utils.validate_experiments --require-artifacts
uv run python -m scripts.utils.check_report_links
```

Steps 3 and 4 are parallel branches from `Qwen/Qwen3-0.6B-Base`: the GRPO
training script loads the base model directly and does not load the SFT adapter
produced in step 3.

`scripts/prepare/tulu3.py` defaults `--dataset-path` to `/data/datasets/tulu-3-sft-mixture`; pass `--dataset-path` pointing to a local `allenai/tulu-3-sft-mixture` disk snapshot saved via `datasets` (`save_to_disk`). Published runs under `experiments/runs/<run_id>/` are immutable; use a new `--run-id` for reruns or eval-only evaluations. See [Experiments Guide](experiments/README.md) for the run layout and metadata schema. Use `--overwrite` with `scripts/eval/run.py` only within a new/scratch run_id to regenerate predictions.

See [Reproduction Guide](docs/reproduction.md), [Evaluation Protocol](docs/evaluation-protocol.md), and the individual experiment reports for full setup details, dataset revisions, evaluation settings, and results.

Dataset files, model checkpoints, and large experiment outputs are kept outside version control. Model revisions and dataset/input SHA-256 checksums are recorded in configs and run metadata where available. The archived runs did not capture the base-model Hub revision at run time; the recorded revision (`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`) was inferred from the local Hugging Face cache after the fact. The GRPO training JSONL checksum was computed from the surviving prepared file after the experiment. Both cases use structured provenance fields (`model_revision_source: "retroactive_local_cache"`, `output_sha256_source: "retroactive_file_hash"`) to distinguish them from values recorded at run time.

## Limitations

- Experiments use a relatively small 0.6B-parameter model and limited GPU resources.
- Each model variant was trained once; reported confidence intervals reflect test-set sampling uncertainty, not training-seed variance.
- The GRPO adapter was trained directly from Base without SFT initialization; no SFT → GRPO chained experiment was run, so the results do not characterize the standard SFT-then-RL pipeline.
- Multiple-comparison corrections and equivalence margins are pre-specified per task family; equivalence conclusions depend on the chosen practical margin (see the paired-analysis reports).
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
