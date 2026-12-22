# Evaluation Protocol

## 1. Purpose and Scope

This document defines the evaluation protocol used to compare three stages of the same base model:

1. Base model: `Qwen/Qwen3-0.6B-Base`
2. SFT model: Base model with a LoRA adapter trained using supervised fine-tuning.
3. GRPO model: Base model with a LoRA adapter trained using GSM8K-based GRPO.

The evaluation covers three benchmarks:

- GSM8K: mathematical problem solving
- IFEval: instruction following
- ARC-Easy: multiple-choice science reasoning

All three models are evaluated on the same complete benchmark examples. Dataset revisions, evaluation inputs, task-specific scoring procedures, and output formats are recorded to support reproducibility.

This document describes the protocol actually used in the completed experiments, including configuration differences between model stages.

## 2. Model Configuration

All experiments use the same base model:

`Qwen/Qwen3-0.6B-Base`

The current configs pin its Hub revision to
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. The archived runs did not record
the revision at run time; this value was inferred after the fact from the local
Hugging Face cache and is marked as such in the experiment metadata.

| Parameter                               | Base           | SFT          | GRPO         |
| --------------------------------------- | -------------- | ------------ | ------------ |
| Base model                              | `Qwen/Qwen3-0.6B-Base` | `Qwen/Qwen3-0.6B-Base` | `Qwen/Qwen3-0.6B-Base` |
| Base model revision                     | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | same | same |
| Adapter                                 | —              | `experiments/runs/sft_lora/train` | `experiments/runs/grpo_gsm8k/train` |
| Model dtype                             | `float16`      | `bfloat16`   | `bfloat16`   |
| Device map                              | `auto`         | `auto`       | `auto`       |
| Evaluation mode                         | Greedy decoding | Greedy decoding | Greedy decoding |
| Random seed in experiment configuration | `42`           | `42`         | `42`         |

The SFT and GRPO models load their respective LoRA adapters on top of the same base model.

The archived Base evaluation was run in `float16`, as recorded in `reports/baseline_full.md` and the code/config at the time of that run. `configs/eval/baseline.yaml` was later updated to `bfloat16` when adapter support was added, without re-running the baseline; it therefore does not reflect the original Base run configuration.

## 3. Evaluation Datasets

All datasets use their complete configured splits. No evaluation subsampling is performed (`sample_size: 0`).

| Task      | Dataset           | Config     | Split   |  Examples |
| --------- | ----------------- | ---------- | ------- | --------: |
| GSM8K     | `openai/gsm8k`    | `main`     | `test`  |     1,319 |
| IFEval    | `google/IFEval`   | —          | `train` |       541 |
| ARC-Easy  | `allenai/ai2_arc` | `ARC-Easy` | `test`  |     2,376 |
| **Total** |                   |            |         | **4,236** |

### 3.1 Dataset Revisions and Fingerprints

| Task     | Revision                                   | Fingerprint        |
| -------- | ------------------------------------------ | ------------------ |
| GSM8K    | `740312add88f781978c0658806c59bc2815b9866` | `415204891c496fb7` |
| IFEval   | `966cd89545d6b6acfd7638bc708b98261ca58e84` | `56741d62ddaff0cd` |
| ARC-Easy | `210d026faf9955653af8916fad021475a3f00453` | `e5d5843eb33ca03e` |

### 3.2 Dataset SHA-256 Checksums

| File                           | SHA-256                                                            |
| ------------------------------ | ------------------------------------------------------------------ |
| `data/gsm8k/test-all.jsonl`    | `b97b1098bf87a0bb506fd94cbd01f00578d0e67b2d4054e076df045a0d191424` |
| `data/ifeval/test-all.jsonl`   | `f341a5fec5947baf7ade74a57e2d508b9808a9b5614ac7666b966ae10d8bb527` |
| `data/arc_easy/test-all.jsonl` | `a78c31a46cbd01e5b620277204abda79b0610721d2b92f45d0496b4627d1df39` |

The local JSONL files are used as the evaluation inputs. Their checksums provide an additional integrity check beyond the upstream dataset revisions.

## 4. Generation Configuration

All tasks use greedy decoding (`do_sample: false`).

The configured generation limits are identical across the three model stages:

| Task     | Max New Tokens | Sampling |
| -------- | -------------: | -------- |
| GSM8K    |            512 | Disabled |
| IFEval   |          1,024 | Disabled |
| ARC-Easy |             16 | Disabled |

### 4.1 Repetition Penalty

The GSM8K generation configuration differs between the GRPO model and the other two models.

| Task     |          Base |           SFT |          GRPO |
| -------- | ------------: | ------------: | ------------: |
| GSM8K    | 1.0 (default) | 1.0 (default) |           1.1 |
| IFEval   | 1.0 (default) | 1.0 (default) | 1.0 (default) |
| ARC-Easy | 1.0 (default) | 1.0 (default) | 1.0 (default) |

The GRPO GSM8K evaluation uses `repetition_penalty: 1.1` to mitigate repetitive generation behavior observed during experimentation. Base and SFT use the default value of 1.0. The GRPO IFEval and ARC-Easy evaluations also use the default value of 1.0.

**This is a methodological difference that must be considered when interpreting GSM8K comparisons.** The observed performance differences cannot be attributed exclusively to post-training because the GRPO GSM8K evaluation also uses a different repetition penalty.

### 4.2 Prompt Formatting and Stop Tokens

IFEval and ARC-Easy prompts are passed directly from the benchmark records without a chat template in all three model stages.

GSM8K prompt rendering differs between the archived Base run and the fine-tuned runs:

- **Base (`baseline_full`):** plain completion-style prompt ending with `Answer:`, with no chat template.
- **SFT and GRPO:** the user message is rendered through the tokenizer's chat template into ChatML (`<|im_start|>user ... <|im_end|><|im_start|>assistant`).

The underlying GSM8K questions are identical, but the rendered model inputs are not identical between Base and SFT/GRPO.

The inference code also differed in stop-token handling: the Base run used a single `tokenizer.eos_token_id`, whereas the SFT and GRPO runs used both `<|im_end|>` and `<|endoftext|>` as stop token IDs.

These prompt, precision, stop-token, and repetition-penalty differences should be considered when interpreting cross-stage comparisons; see Section 6 and Section 7 for alignment and statistical caveats.

## 5. Evaluation Metrics and Scoring

### 5.1 GSM8K

Metric:

- Accuracy

A prediction is counted as correct when its extracted final numerical answer matches the reference answer after normalization.

Answer extraction follows this priority:

1. Official `####` answer marker.
2. Numeric content in the last `\boxed{...}` expression.
3. Explicit final-answer phrases.
4. Last numeric value as fallback.

Numeric normalization uses Python `Decimal` to avoid floating-point comparison errors.

The fallback extraction rule is intentionally permissive. It can extract numbers from prompt echoes, unrelated generated text, or replacement questions. Therefore, numerical exact-match accuracy does not guarantee that the model solved the original problem correctly.

Failure cases and extraction artifacts are documented in:

- [GSM8K Failure Analysis](../reports/analysis/gsm8k_failure_analysis.md)
- [Rule 4 Audit Summary](../reports/analysis/gsm8k_rule4_audit_summary.md)

### 5.2 IFEval

Metrics:

- Prompt-level strict accuracy
- Instruction-level strict accuracy
- Prompt-level loose accuracy
- Instruction-level loose accuracy

The original IFEval evaluation implementation is used to evaluate instruction compliance.

### 5.3 ARC-Easy

Metric:

- Accuracy

The model is prompted to output only the answer choice (`A`, `B`, `C`, or `D`).

## 6. Cross-Model Comparison Requirements

The three model stages are evaluated against the same benchmark examples.

Before comparing results, verify:

- Identical sample IDs across model stages.
- No duplicate sample IDs.
- No missing or extra examples.
- Matching benchmark inputs for corresponding sample IDs.
- Consistent task-specific scoring implementations.
- Documented protocol differences in prompt rendering, precision, stop tokens, and generation settings.

For the completed experiments, all three model stages have aligned sample IDs, ordering, and raw benchmark inputs:

| Task     | Examples per Model | ID / raw-input alignment | Rendered-prompt / precision consistency |
| -------- | -----------------: | ------------------------ | --------------------------------------- |
| GSM8K    |              1,319 | Verified                 | Differs (Base float16/plain prompt vs SFT/GRPO bfloat16/ChatML) |
| IFEval   |                541 | Verified                 | Base float16 vs SFT/GRPO bfloat16       |
| ARC-Easy |              2,376 | Verified                 | Base float16 vs SFT/GRPO bfloat16       |

The GSM8K comparison uses paired statistical methods because each model is evaluated on the same 1,319 examples. Paired tests account for shared example difficulty, but they do not remove differences caused by prompt rendering, model precision, stop-token handling, or repetition penalty.

## 7. Statistical Analysis

GSM8K accuracy comparisons use:

### 7.1 McNemar Exact Test

The exact two-sided McNemar test is implemented as an exact binomial test on the discordant paired outcomes.

It evaluates whether the two models have different probabilities of being correct on the same examples.

### 7.2 Multiple-Comparison Correction

Holm-Bonferroni correction is applied to the three pairwise comparisons:

- Base vs SFT
- SFT vs GRPO
- Base vs GRPO

### 7.3 Paired Bootstrap

Paired bootstrap estimates confidence intervals for accuracy differences.

- Bootstrap replicates: 10,000
- Random seed: 42
- Confidence level: 95%
- Resampling unit: evaluation example
- Resampling method: sample example indices with replacement, using the same sampled indices for both models in each comparison.

The resulting confidence intervals describe uncertainty in the paired accuracy differences under the observed evaluation sample.

See [GSM8K Paired Statistical Analysis](../reports/gsm8k_paired_analysis.md).

### 7.4 Sensitivity Analysis

Two confirmed GRPO evaluation false positives (example IDs 166 and 666) were examined separately.

A sensitivity analysis sets their GRPO scores to zero without modifying the original evaluation outputs.

- Original GRPO accuracy: 790 / 1,319 = 59.89%
- Adjusted GRPO accuracy: 788 / 1,319 = 59.74%

This analysis is supplementary and does not replace the official evaluation result. It adjusts point estimates only; McNemar p-values and bootstrap confidence intervals were not recomputed for the adjusted scores.

## 8. Experiment Outputs

The full evaluation outputs are stored under:

```text
experiments/runs/
├── baseline_full/
│   ├── README.md
│   ├── metadata.json
│   ├── summary.json
│   └── eval/{gsm8k,ifeval,arc_easy}/
├── sft_lora/
│   ├── README.md
│   ├── metadata.json
│   ├── summary.json
│   ├── config/
│   ├── eval/{gsm8k,ifeval,arc_easy}/
│   └── train/                       # ignored adapter/checkpoints
└── grpo_gsm8k/
    ├── README.md
    ├── metadata.json
    ├── summary.json
    ├── config/
    ├── eval/{gsm8k,ifeval,arc_easy}/
    └── train/                       # ignored adapter/checkpoints
```

Each committed `eval/<task>/` directory stores `metrics.json` (compact task
metrics). Ignored local artifacts per task include:

- `predictions.jsonl`: model predictions and sample metadata.
- `evaluation.json`: evaluation metrics and per-sample scoring details.
- `run_metadata.json`: per-task runtime metadata.

Run-level metadata (`metadata.json`) records the base model revision, revision
source, adapter SHA-256, config snapshot hashes, evaluation tasks/sample size,
and paths/sizes/SHA-256 hashes of ignored large artifacts. `README.md` and
`summary.json` provide the committed human-readable and machine-readable run
summary.

Generated analysis artifacts live under `experiments/analysis/`:
`gsm8k_paired_analysis.json` is committed, while `gsm8k_rule4_audit.csv`,
`gsm8k_rule4_audit.jsonl`, and `gsm8k_transition_cases.jsonl` are ignored local
per-sample data regenerated by scripts. Human-readable reports remain under
`reports/`; report links may point only to Git-tracked evidence.

Task-level runtime metadata (ignored local artifacts) records the base model
revision, revision source, adapter, dtype, device map, evaluation seed, and
evaluation dataset SHA-256 with its source.

Large model checkpoints, datasets, and experiment outputs are excluded from version control by default.

## 9. Reproducibility Checklist

Before reproducing or extending an evaluation:

1. Verify dataset revisions and local SHA-256 checksums.
2. Use the same base model and the appropriate trained adapter.
3. Verify model dtype and device configuration.
4. Use the complete evaluation datasets.
5. Preserve task prompts and scoring implementations, and document any prompt-format changes.
6. Record generation settings, including repetition penalty and stop tokens.
7. Verify sample ID and benchmark-input alignment across model stages.
8. Record software versions, hardware, runtime, and peak GPU memory.
9. Preserve original predictions and evaluation outputs for subsequent audits.

The evaluation entry point is:

```bash
uv run python -m scripts.eval.run --config configs/eval/baseline.yaml --run-id <new_run_id>
```

For SFT and GRPO evaluations, use a new `run_id` to create an `eval_only` run
referencing the archived adapter rather than mutating the training run:

```bash
uv run python -m scripts.eval.run --config configs/eval/sft.yaml --run-id <new_run_id>
uv run python -m scripts.eval.run --config configs/eval/grpo.yaml --run-id <new_run_id>
```

## 10. Protocol Status

- [x] Dataset revisions recorded
- [x] Dataset fingerprints recorded
- [x] Dataset SHA-256 checksums recorded
- [x] Model configuration recorded
- [x] Base model revision recorded (inferred from local cache for archived runs; pinned in current configs)
- [x] Generation configuration documented
- [x] Task-specific metrics and scoring rules documented
- [x] Full Base evaluation completed
- [x] Full SFT evaluation completed
- [x] Full GRPO evaluation completed
- [x] Cross-model sample alignment verified
- [x] Cross-model protocol differences documented
- [x] Paired statistical analysis completed
- [x] GSM8K failure analysis completed
- [x] GRPO false-positive sensitivity analysis completed
