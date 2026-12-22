# Reports

This directory contains **human-readable Markdown reports** only. Machine-generated
data artifacts (statistical JSON, audit CSV/JSONL, transition cases, predictions,
and metadata) belong under `experiments/` and should not be committed here.

## Report-to-artifact map

| Report | Source artifacts | Generating script / inputs |
| --- | --- | --- |
| `baseline_full.md` | `experiments/runs/baseline_full/` (committed: `README.md`, `metadata.json`, `summary.json`, `config/eval.yaml`, `eval/<task>/metrics.json`) | `scripts/eval/run.py` with the archived `float16` configuration preserved at `experiments/runs/baseline_full/config/eval.yaml` (current `configs/eval/baseline.yaml` differs; see run README) |
| `sft_comparison.md` | `experiments/runs/sft_lora/` and `experiments/runs/baseline_full/` | SFT training/evaluation scripts and configs under `configs/{train,eval}/sft.yaml` |
| `grpo_results.md` | `experiments/runs/grpo_gsm8k/`, `data/grpo/gsm8k_train.metadata.json` | GRPO training/evaluation scripts and configs under `configs/{train,eval}/grpo.yaml` |
| `gsm8k_paired_analysis.md` | `experiments/analysis/gsm8k_paired_analysis.json` (committed) | `scripts/analysis/paired_gsm8k.py` |
| `ifeval_paired_analysis.md` | `experiments/analysis/ifeval_paired_analysis.json` (committed) | `scripts/analysis/paired_ifeval.py` |
| `arc_easy_paired_analysis.md` | `experiments/analysis/arc_easy_paired_analysis.json` (committed) | `scripts/analysis/paired_arc_easy.py` |
| `analysis/gsm8k_failure_analysis.md` | `experiments/analysis/gsm8k_rule4_audit.{csv,jsonl}`, `experiments/analysis/gsm8k_transition_cases.jsonl` (ignored local artifacts), `experiments/runs/grpo_gsm8k/eval/gsm8k/` | `scripts/analysis/audit_gsm8k_rule4.py`, `scripts/analysis/export_transition_cases.py` |
| `analysis/gsm8k_rule4_audit_summary.md` | Generated from `experiments/runs/grpo_gsm8k/eval/gsm8k/{predictions.jsonl,evaluation.json}` (ignored local artifacts) | `scripts/analysis/audit_gsm8k_rule4.py` |
| `analysis/gsm8k_rule4_audit_base_summary.md` | Generated from `experiments/runs/baseline_full/eval/gsm8k/{predictions.jsonl,evaluation.json}` (ignored local artifacts) | `scripts/analysis/audit_gsm8k_rule4.py` |
| `analysis/gsm8k_rule4_audit_sft_summary.md` | Generated from `experiments/runs/sft_lora/eval/gsm8k/{predictions.jsonl,evaluation.json}` (ignored local artifacts) | `scripts/analysis/audit_gsm8k_rule4.py` |
| `analysis/gsm8k_rule4_cross_model_audit.md` | Generated from all three runs' GSM8K `{predictions.jsonl,evaluation.json}` (ignored local artifacts) and `scripts/analysis/gsm8k_audit_decisions.py` | `scripts/analysis/audit_gsm8k_rule4.py` |

## Link and provenance rules

- Markdown links from `reports/` may only point to files tracked by Git
  (lightweight evidence such as run `README.md`, `metadata.json`, `summary.json`,
  `config/*.yaml`, `eval/<task>/metrics.json`, or committed analysis JSON).
- Per-sample or ignored artifacts (`predictions.jsonl`, `evaluation.json`,
  `run_metadata.json`, adapters, checkpoints, audit CSV/JSONL) must be referenced
  as inline code paths, with their SHA-256 recorded in the owning run's
  `metadata.json` or a regeneration command, never as clickable links.
- `experiments/scratch/` and local `train/` outputs are never linked from reports.

When a script-generated table or number changes, rerun the analysis script and
update the Markdown report from the regenerated artifact rather than editing the
data file.

Run both checks before committing experiment evidence:

```bash
uv run python -m scripts.utils.validate_experiments
uv run python -m scripts.utils.validate_experiments --require-artifacts
uv run python -m scripts.utils.check_report_links
```
