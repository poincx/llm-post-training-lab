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
| `gsm8k_paired_analysis.json` | yes | `scripts/analysis/paired_gsm8k.py` | `experiments/runs/{baseline_full,sft_lora,grpo_gsm8k}/eval/gsm8k/evaluation.json`, `scripts/analysis/gsm8k_audit_decisions.py` |
| `ifeval_paired_analysis.json` | yes | `scripts/analysis/paired_ifeval.py` | `experiments/runs/{baseline_full,sft_lora,grpo_gsm8k}/eval/ifeval/evaluation.json` |
| `arc_easy_paired_analysis.json` | yes | `scripts/analysis/paired_arc_easy.py` | `experiments/runs/{baseline_full,sft_lora,grpo_gsm8k}/eval/arc_easy/evaluation.json` |
| `gsm8k_rule4_audit_{base,sft,grpo}.csv`, `gsm8k_rule4_audit_{base,sft,grpo}.jsonl` | no | `scripts/analysis/audit_gsm8k_rule4.py` | `experiments/runs/{baseline_full,sft_lora,grpo_gsm8k}/eval/gsm8k/{predictions.jsonl,evaluation.json}` |
| `gsm8k_rule4_audit.csv`, `gsm8k_rule4_audit.jsonl` | no | `scripts/analysis/audit_gsm8k_rule4.py` | Legacy GRPO aliases regenerated from `experiments/runs/grpo_gsm8k/eval/gsm8k/{predictions.jsonl,evaluation.json}` |
| `gsm8k_transition_cases.jsonl` | no | `scripts/analysis/export_transition_cases.py` | GSM8K eval directories of `baseline_full`, `sft_lora`, and `grpo_gsm8k` |

```bash
uv run python -m scripts.analysis.paired_gsm8k
uv run python -m scripts.analysis.paired_ifeval
uv run python -m scripts.analysis.paired_arc_easy
uv run python -m scripts.analysis.audit_gsm8k_rule4
uv run python -m scripts.analysis.export_transition_cases
```

`paired_gsm8k.py`, `paired_ifeval.py`, and `paired_arc_easy.py` share
paired/cluster-robust/bootstrap helpers in `scripts/analysis/paired_stats.py`.
GSM8K Rule 4 adjudication decisions are centralized in
`scripts/analysis/gsm8k_audit_decisions.py` and consumed by both the audit
script and the paired-analysis sensitivity re-inference.

Committed analysis JSON records the input run IDs, input artifact paths and
SHA-256 hashes, generating script name, and Git commit in its `provenance`
block. When a report quotes regenerated numbers, rerun the analysis script and
update the Markdown report from the regenerated output instead of editing data
files by hand.
