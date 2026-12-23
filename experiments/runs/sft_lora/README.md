# sft_lora

- **Kind**: `sft`
- **Base model**: `Qwen/Qwen3-0.6B-Base` (revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, inferred retroactively from the local Hugging Face cache)
- **Branch**: Independent LoRA SFT branch trained directly from the base model; GRPO is a separate branch and does not continue from this adapter
- **Training**: LoRA SFT on the selected Tulu 3 mixture (4,500 train / 500 validation samples, 2 epochs, 564 optimizer steps)
- **Evaluation tasks**: `gsm8k`, `ifeval`, `arc_easy` (full configured splits, `sample_size: 0`)

## Results

| Task | Examples | Primary metric | Score |
| --- | ---: | --- | ---: |
| GSM8K | 1,319 | Accuracy | 51.55% |
| IFEval | 541 | Instruction-level strict accuracy | 15.59% |
| ARC-Easy | 2,376 | Accuracy | 78.45% |

Full discussion is in [the SFT comparison report](../../../reports/sft_comparison.md).

The LoRA adapter, checkpoints, tokenizer files, trainer state, and preserved
legacy training/evaluation metadata live under `train/` and as
`experiment_metadata.json`; they are ignored local artifacts whose hashes and
sizes are recorded in `metadata.json`. The adapter is
`train/adapter_model.safetensors` and its SHA-256 is recorded in both
`metadata.json` (`adapter` and `artifacts`). Committed evidence is limited to
`README.md`, `metadata.json`, `summary.json`, `config/*.yaml`, and
`eval/<task>/metrics.json`.

## Reproduction

Training and evaluation together use `experiment.run_id: sft_lora` in
`configs/train/sft.yaml` and `configs/eval/sft.yaml`. To reproduce into a fresh
run, choose a new run id (training and evaluation must agree; create a new
evaluation config or adjust `model.adapter_run_id` for the new training run):

```bash
uv run python -m scripts.train.sft \
    --config configs/train/sft.yaml \
    --run-id <new_run_id>
```

For an eval-only rerun against this archived adapter, keep the archived run
untouched and create a new `kind: eval_only` run:

```bash
uv run python -m scripts.eval.run \
    --config configs/eval/sft.yaml \
    --run-id sft_lora_eval_rerun
```

## Configuration provenance

`config/eval.yaml` is the legacy `configs/sft.yaml` adapted to the current run
schema (`output_dir`/`adapter_id` replaced by `run_id`/`adapter_run_id`, with
the retroactively inferred base-model revision added). `config/train.yaml` was
reconstructed during archival migration from the legacy `scripts/train_sft.py`
settings in the current config schema. These files preserve the recorded
settings but are not byte-for-byte run-time snapshots.
