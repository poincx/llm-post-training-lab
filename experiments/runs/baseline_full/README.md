# baseline_full

- **Kind**: `baseline`
- **Base model**: `Qwen/Qwen3-0.6B-Base` (revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, inferred retroactively from the local Hugging Face cache)
- **Tasks**: `gsm8k`, `ifeval`, `arc_easy` (full configured splits, `sample_size: 0`)

## Results

| Task | Examples | Primary metric | Score |
| --- | ---: | --- | ---: |
| GSM8K | 1,319 | Accuracy | 66.11% |
| IFEval | 541 | Instruction-level strict accuracy | 28.54% |
| ARC-Easy | 2,376 | Accuracy | 77.69% |

Full discussion is in [the baseline report](../../../reports/baseline_full.md).

Committed evidence lives in this directory (`metadata.json`, `summary.json`,
`config/eval.yaml`, and `eval/<task>/metrics.json`). Per-sample predictions,
full evaluation details, runtime metadata, and the preserved legacy
`experiment_metadata.json` are ignored local artifacts whose paths and SHA-256
hashes are recorded in `metadata.json` (`artifacts`).

## Archived-run note

This run was produced before the current evaluation protocol: it used
`float16` and a plain completion-style GSM8K prompt. `config/eval.yaml` is the exact archived
configuration from the completion commit `53d5748c8edbfa3f8f744d1c8b152f9e24c0e0b3`
(including its legacy `output_dir` field), kept for provenance. The current
`configs/eval/baseline.yaml` specifies `bfloat16` and the current inference
code renders GSM8K prompts with the chat template, so rerunning it under the
same `run_id` will be rejected by the config-snapshot conflict check. Use a new
`run_id` for a new evaluation:

```bash
uv run python -m scripts.eval.run \
    --config configs/eval/baseline.yaml \
    --run-id baseline_full_repro
```
