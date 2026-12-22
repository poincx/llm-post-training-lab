# Analysis Artifacts

This directory holds cross-run analysis outputs that are not owned by a single
experiment run under `experiments/runs/`.

## Version-control policy

Only lightweight summaries are committed:

- `README.md`
- `*.json` (for example `gsm8k_paired_analysis.json`)
- `*.md`

Per-sample or large analysis outputs (`*.csv`, `*.jsonl`, etc.) are ignored by
Git and must be regenerated with the scripts listed below. Reports must refer
to them as inline code paths (with input `run_id`s or regeneration commands),
never as clickable links to ignored files.

## Artifacts and regeneration

| Artifact | Committed? | Script | Inputs |
| --- | --- | --- | --- |
| `gsm8k_paired_analysis.json` | yes | `scripts/analysis/paired_gsm8k.py` | `experiments/runs/{baseline_full,sft_lora,grpo_gsm8k}/eval/gsm8k/evaluation.json` |
| `gsm8k_rule4_audit.csv`, `gsm8k_rule4_audit.jsonl` | no | `scripts/analysis/audit_gsm8k_rule4.py` | `experiments/runs/grpo_gsm8k/eval/gsm8k/{predictions.jsonl,evaluation.json}` |
| `gsm8k_transition_cases.jsonl` | no | `scripts/analysis/export_transition_cases.py` | GSM8K eval directories of `baseline_full`, `sft_lora`, and `grpo_gsm8k` |

```bash
uv run python -m scripts.analysis.paired_gsm8k
uv run python -m scripts.analysis.audit_gsm8k_rule4
uv run python -m scripts.analysis.export_transition_cases
```

Committed analysis JSON records the input run IDs, input artifact paths and
SHA-256 hashes, generating script name, and Git commit in its `provenance`
block. When a report quotes regenerated numbers, rerun the analysis script and
update the Markdown report from the regenerated output instead of editing data
files by hand.
