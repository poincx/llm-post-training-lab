# Evaluation Protocol

## 1. Purpose and Scope

This document defines the evaluation protocol used to compare three model variants derived from the same base model:

1. Base model: `Qwen/Qwen3-0.6B-Base`
2. SFT model: Base model with a LoRA adapter trained using supervised fine-tuning.
3. GRPO model: Base model with a separate LoRA adapter trained directly using GSM8K-based GRPO.

The SFT and GRPO model variants are independent training branches from the same
base model; the GRPO adapter was not initialized from the SFT adapter.

The evaluation covers three benchmarks:

- GSM8K: mathematical problem solving
- IFEval: instruction following
- ARC-Easy: multiple-choice science reasoning

All three models are evaluated on the same complete benchmark examples. Dataset revisions, evaluation inputs, task-specific scoring procedures, and output formats are recorded to support reproducibility.

This document describes the protocol actually used in the completed experiments, including configuration differences between model variants.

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

The SFT and GRPO models load their respective LoRA adapters on top of the same base model. The two adapters were trained independently from that base model; GRPO did not continue from or load the SFT adapter, and no SFT → GRPO chained training was performed.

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

The configured generation limits are identical across the three model variants:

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

IFEval and ARC-Easy prompts are passed directly from the benchmark records without a chat template in all three model variants.

GSM8K prompt rendering differs between the archived Base run and the fine-tuned runs:

- **Base (`baseline_full`):** plain completion-style prompt ending with `Answer:`, with no chat template.
- **SFT and GRPO:** the user message is rendered through the tokenizer's chat template into ChatML (`<|im_start|>user ... <|im_end|><|im_start|>assistant`).

The underlying GSM8K questions are identical, but the rendered model inputs are not identical between Base and SFT/GRPO.

The inference code also differed in stop-token handling: the Base run used a single `tokenizer.eos_token_id`, whereas the SFT and GRPO runs used both `<|im_end|>` and `<|endoftext|>` as stop token IDs.

These prompt, precision, stop-token, and repetition-penalty differences should be considered when interpreting comparisons between model variants; see Section 6 and Section 7 for alignment and statistical caveats.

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
- [GSM8K Rule 4 Cross-Model Audit](../reports/analysis/gsm8k_rule4_cross_model_audit.md)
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

The three model variants are evaluated against the same benchmark examples.

Before comparing results, verify:

- Identical sample IDs across model variants.
- No duplicate sample IDs.
- No missing or extra examples.
- Matching benchmark inputs for corresponding sample IDs.
- Consistent task-specific scoring implementations.
- Documented protocol differences in prompt rendering, precision, stop tokens, and generation settings.

For the completed experiments, all three model variants have aligned sample IDs, ordering, and raw benchmark inputs:

| Task     | Examples per Model | ID / raw-input alignment | Rendered-prompt / precision consistency |
| -------- | -----------------: | ------------------------ | --------------------------------------- |
| GSM8K    |              1,319 | Verified                 | Differs (Base float16/plain prompt vs SFT/GRPO bfloat16/ChatML) |
| IFEval   |                541 | Verified                 | Base float16 vs SFT/GRPO bfloat16       |
| ARC-Easy |              2,376 | Verified                 | Base float16 vs SFT/GRPO bfloat16       |

The comparisons use paired statistical methods because each model is evaluated on the same examples: 1,319 GSM8K examples, 541 IFEval prompts (834 instructions), and 2,376 ARC-Easy examples. Paired tests account for shared example difficulty, but they do not remove differences caused by prompt rendering, model precision, stop-token handling, or repetition penalty.

## 7. Statistical Analysis

The pairwise comparisons are Base vs SFT, SFT vs GRPO, and Base vs GRPO.

### 7.1 McNemar Exact Test

The exact two-sided McNemar test is implemented as an exact binomial test on the discordant paired outcomes. It is used for GSM8K accuracy, IFEval prompt-level strict/loose accuracy, and ARC-Easy accuracy and unparsed rates.

It evaluates whether the two models have different probabilities of success on the same paired examples.

### 7.2 Multiple-Comparison Correction

Holm-Bonferroni correction is applied within pre-specified task families:

- GSM8K accuracy: 3 pairwise comparisons;
- IFEval: 4 metrics × 3 pairwise comparisons = 12 tests for primary p-values, and 12 tests per equivalence margin for TOST p-values;
- ARC-Easy: 3 pairwise comparisons for accuracy (primary) and a separate 3-comparison family for unparsed rates (secondary); 3 tests per equivalence margin for TOST p-values.

### 7.3 Paired Bootstrap

Paired bootstrap estimates confidence intervals for paired score differences.

- Bootstrap replicates: 10,000
- Random seed: 42
- Confidence levels: 95% for difference inference and 90% for equivalence checks
- Resampling unit: evaluation example for example-level metrics; prompt for IFEval instruction-level metrics
- Resampling method: sample indices with replacement, using the same sampled indices for both models in each comparison. For IFEval instruction-level metrics, whole prompt clusters are resampled so within-prompt instruction correlation is preserved.

The resulting confidence intervals describe uncertainty in the paired differences under the observed evaluation sample.

### 7.4 IFEval Clustered Instruction-Level Inference

IFEval instruction-level strict/loose accuracy is a micro average over 834 instructions nested in 541 prompts. In addition to paired bootstrap over prompt clusters, the primary test is a cluster-robust paired Wald t test using prompt-level summed differences and instruction-count weights (df = 540). Design effects and effective sample sizes are reported; for the observed paired differences the design effects are approximately 1.00–1.06.

### 7.5 Equivalence Testing

Paired TOST equivalence tests are applied with pre-specified practical margins:

- IFEval: ±2 pp primary, ±1 pp sensitivity;
- ARC-Easy accuracy: ±1 pp primary, ±2 pp sensitivity.

Equivalence is concluded when the TOST p-value (and Holm-adjusted p-value within the task/margin family) is below 0.05 and the 90% bootstrap confidence interval falls within the margin. Failure to reject the null of zero difference is not treated as evidence of equivalence.

### 7.6 ARC-Easy Unparsed Answers

ARC-Easy unparsed answers are counted as incorrect in the official accuracy metric. A secondary paired analysis tests whether unparsed-answer rates differ between model variants using the same exact McNemar and paired bootstrap approach.

### 7.7 GSM8K Sensitivity Analysis and Rule 4 Audit

The Rule 4 answer-extraction audit is applied with the same logic to Base, SFT, and GRPO predictions. It identifies Rule 4 samples, strips exact leading prompt echoes, compares normalized numeric tokens, and flags potential extraction artifacts (prompt echoes, copied questions, degenerate repetition, and `question_only` answers). Scored-correct flagged rows are manually adjudicated in `scripts/analysis/gsm8k_audit_decisions.py`.

Audit coverage:

- Base: 258 predictions reached Rule 4, all 258 contained a number; 0 confirmed false positives.
- SFT: 913 predictions reached Rule 4, 910 contained a number (3 excluded from detail); 1 scored-correct review candidate (example 664) was retained as correct.
- GRPO: 904 predictions reached Rule 4, 903 contained a number (1 excluded from detail); 2 scored-correct review candidates (examples 166 and 666) were confirmed false positives.

A supplementary sensitivity analysis sets only the confirmed false positives (GRPO example IDs 166 and 666) to zero without modifying the original evaluation outputs, then recomputes all three pairwise comparisons from scratch:

- Original GRPO accuracy: 790 / 1,319 = 59.89%
- Adjusted GRPO accuracy: 788 / 1,319 = 59.74%
- Recomputed SFT vs Base: −14.56 pp, Holm p = 1.24 × 10⁻²¹ (unchanged point estimate)
- Recomputed GRPO vs SFT: +8.19 pp, 95% CI [+5.23, +11.14], McNemar p = 9.26 × 10⁻⁸, Holm p = 1.85 × 10⁻⁷
- Recomputed GRPO vs Base: −6.37 pp, 95% CI [−8.87, −3.79], McNemar p = 1.54 × 10⁻⁶, Holm p = 1.54 × 10⁻⁶

The sensitivity analysis recomputes exact McNemar tests, Holm correction over all three comparisons, paired bootstrap confidence intervals, matched-pairs odds ratios, and NNT. It is supplementary and does not replace the official evaluation result; it covers confirmed Rule 4 false positives, not all possible extraction or scoring errors.

See the paired-analysis reports for details:

- [GSM8K Paired Statistical Analysis](../reports/gsm8k_paired_analysis.md)
- [IFEval Paired Statistical Analysis](../reports/ifeval_paired_analysis.md)
- [ARC-Easy Paired Statistical Analysis](../reports/arc_easy_paired_analysis.md)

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
`gsm8k_paired_analysis.json`, `ifeval_paired_analysis.json`, and
`arc_easy_paired_analysis.json` are committed, while the per-model Rule 4 audit
CSV/JSONL files (`gsm8k_rule4_audit_base.*`, `gsm8k_rule4_audit_sft.*`,
`gsm8k_rule4_audit_grpo.*`, and legacy GRPO paths `gsm8k_rule4_audit.*`) and
`gsm8k_transition_cases.jsonl` are ignored local per-sample data regenerated by
scripts. Human-readable reports remain under `reports/`; report links may point
only to Git-tracked evidence.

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
7. Verify sample ID and benchmark-input alignment across model variants.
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
- [x] GSM8K paired statistical analysis completed
- [x] IFEval paired and clustered statistical analysis completed
- [x] ARC-Easy paired and equivalence statistical analysis completed
- [x] GSM8K Rule 4 cross-model audit completed
- [x] GSM8K false-positive sensitivity re-inference completed
