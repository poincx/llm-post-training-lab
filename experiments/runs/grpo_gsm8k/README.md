# grpo_gsm8k

- **Kind**: `grpo`
- **Base model**: `Qwen/Qwen3-0.6B-Base` (revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, inferred retroactively from the local Hugging Face cache)
- **Branch**: Independent LoRA GRPO branch trained directly from the base model; it does not load the SFT adapter and is not a continuation of `sft_lora`
- **Training**: LoRA GRPO on GSM8K train (7,473 samples, 100 optimizer steps, DAPO loss, group reward scaling, `beta=0`)
- **Evaluation tasks**: `gsm8k`, `ifeval`, `arc_easy` (full configured splits, `sample_size: 0`)

## Results

| Task | Examples | Primary metric | Score |
| --- | ---: | --- | ---: |
| GSM8K | 1,319 | Accuracy | 59.89% |
| IFEval | 541 | Instruction-level strict accuracy | 29.14% |
| ARC-Easy | 2,376 | Accuracy | 77.78% |

Full discussion is in [the GRPO report](../../../reports/grpo_results.md) and the
failure-mode analysis in [the GSM8K failure analysis](../../../reports/analysis/gsm8k_failure_analysis.md).

The LoRA adapter, checkpoints, tokenizer files, trainer state, and preserved
legacy training/evaluation metadata live under `train/` and as
`experiment_metadata.json`; they are ignored local artifacts whose hashes and
sizes are recorded in `metadata.json`. The adapter is
`train/adapter_model.safetensors` and its SHA-256 is recorded in both
`metadata.json` (`adapter` and `artifacts`). Committed evidence is limited to
`README.md`, `metadata.json`, `summary.json`, `config/*.yaml`, and
`eval/<task>/metrics.json`.

## Reproduction

Training and evaluation together use `experiment.run_id: grpo_gsm8k` in
`configs/train/grpo.yaml` and `configs/eval/grpo.yaml`. To reproduce into a
fresh run, choose a new run id:

```bash
uv run python -m scripts.train.grpo \
    --config configs/train/grpo.yaml \
    --max-steps 100 \
    --run-id <new_run_id>
```

For an eval-only rerun against this archived adapter (for example with a
different repetition penalty), keep the archived run untouched and create a new
`kind: eval_only` run:

```bash
uv run python -m scripts.eval.run \
    --config configs/eval/grpo.yaml \
    --run-id grpo_gsm8k_eval_rerun
```

## Configuration provenance

`config/train.yaml` is the legacy `configs/grpo.yaml` adapted to the current
run schema, and `config/eval.yaml` is the legacy `configs/grpo_eval.yaml`
adapted the same way (`output_dir`/`adapter_id` replaced by
`run_id`/`adapter_run_id`, with the retroactively inferred base-model revision
and default-valued fields added). These files preserve the recorded settings
but are not byte-for-byte run-time snapshots.
