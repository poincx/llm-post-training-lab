# Experiments

This directory contains machine-generated experiment artifacts. Human-readable
reports live under `reports/`.

## Directory layout

```text
experiments/
├── README.md
├── runs/
│   └── <run_id>/      # one formal experiment unit (see below)
├── analysis/          # cross-run analysis artifacts referenced by reports
└── scratch/           # smoke tests, temporary runs, and backups (never reported)
```

- `runs/<run_id>/` is the only home for new formal experiments. Each directory
  is immutable once published: if an evaluation setting changes, create a new
  `run_id` instead of overwriting results.
- `analysis/` holds cross-run artifacts that do not belong to a single run. Only
  lightweight summary outputs (`*.json`, `*.md`) are committed; per-sample data
  (`*.jsonl`, `*.csv`, etc.) is ignored. Analysis outputs should record the
  input `run_id`s, artifact SHA-256 hashes, script name, and git commit that
  produced them.
- `scratch/` is fully ignored by Git. Do not link to it from reports.

The formal runs (`baseline_full/`, `sft_lora/`, `grpo_gsm8k/`) were migrated
into `runs/`. `sft_lora` and `grpo_gsm8k` are independent branches trained from
the same base model; GRPO does not continue from the SFT adapter. The archived
baseline keeps its exact historical config snapshot;
the migrated SFT and GRPO config snapshots were normalized into the current
schema and are not byte-for-byte run-time files (see each run's `README.md` and
`metadata.json`). Legacy smoke tests, backups, and single-task temporary
directories have been moved into `scratch/` and are not formal evidence; this
includes the early `baseline_050` smoke run under
`scratch/legacy_baseline_050/`. Do not create new top-level artifact
directories.

## Formal run layout

```text
experiments/runs/<run_id>/
├── README.md                  # required, committed: purpose, result summary, reproduction command
├── metadata.json              # required, committed: provenance and artifact hashes
├── summary.json               # required, committed: aggregate run-level metrics
├── config/                    # required, committed: config snapshots (*.yaml / *.yml)
│   ├── train.yaml             # training runs only
│   └── eval.yaml              # evaluation config snapshot
├── eval/
│   └── <task>/
│       ├── metrics.json       # required, committed: aggregate task metrics
│       ├── predictions.jsonl  # ignored
│       ├── evaluation.json    # ignored
│       └── run_metadata.json  # ignored
└── train/                     # optional, ignored: adapter, checkpoints, logs, trainer state
```

### `metadata.json` schema (schema_version 1)

Required fields:

- `schema_version`: integer `1`.
- `run_id`: string matching `[A-Za-z0-9][A-Za-z0-9._-]*`; must equal the
  directory name and be unique under `runs/`.
- `kind`: one of `baseline`, `sft`, `grpo`, `eval_only`.
- `created_at`: timezone-aware ISO-8601 timestamp.
- `git`: object with `commit` (40-char hex SHA) and `dirty` (boolean).
- `environment`: object with at least `python_version` (non-empty string); use
  `llm_post_training_lab.utils.environment.collect_environment()` as the base.
- `base_model`: object with `id` (non-empty string), `revision` (string or
  `null`), and `revision_source` (non-empty string).
- `configs`: non-empty list of `{ "path": <relative path>, "sha256": <hex> }`
  entries for every committed config snapshot. `path` is relative to the run
  directory, must exist, and its SHA-256 must match.
- `adapter`:
  - `baseline`: must be `null`.
  - `sft` / `grpo`: `{ "path": "train/...", "sha256": <hex> }`. The path is
    relative to the run directory and the same path/SHA-256 pair must also
    appear in `artifacts`.
  - `eval_only`: `{ "source_run_id": <run_id>, "sha256": <hex> }`. The source
    run must exist under `runs/` and expose the same adapter SHA-256.
- `evaluation`: object with a non-empty unique `tasks` list. Every task must
  have `eval/<task>/metrics.json` containing a JSON object. Optional
  `sample_size` must be a non-negative integer.
- `artifacts`: list of ignored large files with `path` (relative to the run
  directory), `sha256` (64-char lowercase hex), and `size_bytes` (non-negative
  integer). Paths must stay inside the run directory. If a file is present
  locally, its size and hash are verified; in a fresh clone it may be absent
  unless `--require-artifacts` is passed.

Additional fields are allowed, but do not remove or weaken required provenance.

### Example `metadata.json`

```json
{
  "schema_version": 1,
  "run_id": "20261217_grpo_gsm8k_full",
  "kind": "grpo",
  "created_at": "2026-12-17T17:20:00+00:00",
  "git": {
    "commit": "645dced000000000000000000000000000000000",
    "dirty": false
  },
  "environment": {
    "python_version": "3.14.10",
    "platform": "Linux-x86_64",
    "torch_version": "2.15.0+cu134",
    "cuda_version": "13.4",
    "cuda_available": true,
    "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU",
    "transformers_version": "5.23.0",
    "datasets_version": "5.2.0"
  },
  "base_model": {
    "id": "Qwen/Qwen3-0.6B-Base",
    "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    "revision_source": "runtime_config"
  },
  "configs": [
    {
      "path": "config/train.yaml",
      "sha256": "<sha256 of config/train.yaml>"
    },
    {
      "path": "config/eval.yaml",
      "sha256": "<sha256 of config/eval.yaml>"
    }
  ],
  "adapter": {
    "path": "train/adapter_model.safetensors",
    "sha256": "<sha256 of adapter>"
  },
  "evaluation": {
    "tasks": ["gsm8k", "ifeval", "arc_easy"],
    "sample_size": 0
  },
  "artifacts": [
    {
      "path": "train/adapter_model.safetensors",
      "sha256": "<sha256 of adapter>",
      "size_bytes": 20236472
    },
    {
      "path": "eval/gsm8k/predictions.jsonl",
      "sha256": "<sha256 of predictions>",
      "size_bytes": 2042608
    }
  ]
}
```

## Version-control policy

Only lightweight evidence is committed under `runs/`:

- `README.md`, `metadata.json`, `summary.json`;
- `config/*.yaml` and `config/*.yml`;
- `eval/<task>/metrics.json`.

Large or per-sample outputs (`train/`, adapters, checkpoints, optimizer state,
`predictions.jsonl`, `evaluation.json`, `run_metadata.json`, etc.) are ignored.
Their paths and SHA-256 hashes must be recorded in `metadata.json`'s `artifacts`
list.

Report link rule: Markdown links from `reports/` may only point to files tracked
by Git. Reference ignored files as inline code paths and include their SHA-256
or regeneration command instead of a clickable link.

## Producing formal runs

Scripts write directly to the layout above and generate `metadata.json`,
`summary.json`, config snapshots, task `metrics.json` files, and a starter
`README.md`:

- Training configs define `experiment.run_id` (overridable with `--run-id`).
  `scripts/train/sft.py` writes `kind: sft`; `scripts/train/grpo.py` writes
  `kind: grpo`. Training outputs go to `runs/<run_id>/train/`, and the adapter
  hash/SHA-256 values are recorded in `metadata.json`.
- Evaluation configs define `experiment.run_id` and optionally
  `model.adapter_run_id`:
  - no adapter -> `kind: baseline`;
  - `adapter_run_id` equal to `run_id` -> updates the training run's `eval/`;
  - `adapter_run_id` different from `run_id` -> creates a new `kind: eval_only`
    run that references the source adapter by `source_run_id` and SHA-256.
  Use `--run-id <new_id>` (or change the config) for a rerun with different
  evaluation settings; config snapshot conflicts are rejected instead of
  overwritten.
- Score scripts write both `evaluation.json` and the committed compact
  `metrics.json` (`task`, `num_examples`, `metrics`).

## Validation and link checks

Run both checks before committing experiment evidence:

```bash
uv run python -m scripts.utils.validate_experiments
uv run python -m scripts.utils.validate_experiments --require-artifacts
uv run python -m scripts.utils.check_report_links
```

- `validate_experiments` validates the schema above for every directory under
  `experiments/runs/`. Without `--require-artifacts`, ignored files may be
  absent (fresh clone); when present, their hashes are still checked.
  With `--require-artifacts`, every declared large artifact must exist locally
  and match its recorded size and SHA-256.
- `check_report_links` verifies that every repository-relative Markdown link in
  `reports/**/*.md` resolves to an existing Git-tracked file (or directory
  containing tracked files), preventing GitHub dead links.

## Regenerating analysis artifacts

```bash
uv run python -m scripts.analysis.paired_gsm8k
uv run python -m scripts.analysis.paired_ifeval
uv run python -m scripts.analysis.paired_arc_easy
uv run python -m scripts.analysis.audit_gsm8k_rule4
uv run python -m scripts.analysis.export_transition_cases
```
