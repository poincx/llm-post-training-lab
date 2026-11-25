# Evaluation Protocol

## 1. Purpose

This document defines the frozen evaluation protocol for the full baseline experiment (M2).

The goal is to establish a reproducible baseline for `Qwen/Qwen3-0.6B-Base` before applying post-training methods such as SFT and GRPO.

## 2. Model Configuration

| Parameter   | Value                         |
| ----------- | ----------------------------- |
| Model ID    | `Qwen/Qwen3-0.6B-Base`        |
| Dtype       | `float16`                     |
| Device map  | `auto`                        |
| Sampling    | Disabled (`do_sample: false`) |
| Random seed | `42`                          |

## 3. Evaluation Datasets

All datasets are evaluated using their complete configured splits.

| Task     | Dataset           | Config     | Split   | Examples |
| -------- | ----------------- | ---------- | ------- | -------: |
| GSM8K    | `openai/gsm8k`    | `main`     | `test`  |    1,319 |
| IFEval   | `google/IFEval`   | —          | `train` |      541 |
| ARC-Easy | `allenai/ai2_arc` | `ARC-Easy` | `test`  |    2,376 |

Total: 4,236 examples.

### Dataset revisions and fingerprints

| Task     | Revision                                   | Fingerprint        |
| -------- | ------------------------------------------ | ------------------ |
| GSM8K    | `740312add88f781978c0658806c59bc2815b9866` | `415204891c496fb7` |
| IFEval   | `966cd89545d6b6acfd7638bc708b98261ca58e84` | `56741d62ddaff0cd` |
| ARC-Easy | `210d026faf9955653af8916fad021475a3f00453` | `e5d5843eb33ca03e` |

### Dataset SHA-256

| File                           | SHA-256                                                            |
| ------------------------------ | ------------------------------------------------------------------ |
| `data/gsm8k/test-all.jsonl`    | `b97b1098bf87a0bb506fd94cbd01f00578d0e67b2d4054e076df045a0d191424` |
| `data/ifeval/test-all.jsonl`   | `f341a5fec5947baf7ade74a57e2d508b9808a9b5614ac7666b966ae10d8bb527` |
| `data/arc_easy/test-all.jsonl` | `a78c31a46cbd01e5b620277204abda79b0610721d2b92f45d0496b4627d1df39` |

## 4. Generation Configuration

| Task     | Max New Tokens | do_sample |
| -------- | -------------: | --------- |
| GSM8K    |            512 | `false`   |
| IFEval   |           1024 | `false`   |
| ARC-Easy |             16 | `false`   |

No chat template is added to the Base model prompts. Original task prompts are preserved.

## 5. Evaluation Metrics

### GSM8K

- Accuracy

Answer extraction priority:

1. Official `####` answer marker.
2. Numeric content in the last `\boxed{...}` expression.
3. Explicit final-answer phrases.
4. Last numeric value as fallback.

Numeric normalization uses Python `Decimal` to avoid floating-point comparison errors.

### IFEval

- Prompt-level strict accuracy
- Instruction-level strict accuracy
- Prompt-level loose accuracy
- Instruction-level loose accuracy

The original IFEval evaluation implementation is used.

### ARC-Easy

- Accuracy

The model is prompted to output only the answer choice (`A`, `B`, `C`, or `D`).

## 6. Experiment Output

Experiment name: `baseline_full`

Output directory:

`experiments/baseline_full/`

Each task stores its predictions and evaluation results separately:

- `gsm8k/`
- `ifeval/`
- `arc_easy/`

## 7. Reproducibility

Before running an experiment:

1. Verify dataset SHA-256 checksums.
2. Verify model ID and generation configuration.
3. Use the complete dataset files specified above.
4. Do not modify prompts, answer extraction, or evaluation metrics between baseline and post-training comparisons without documenting the protocol change.

The baseline results should record:

- Evaluation metrics
- Model loading time
- Inference time
- Total runtime
- Peak GPU memory
- Software and hardware environment

## 8. Protocol Status

- [x] Dataset revisions recorded
- [x] Dataset fingerprints recorded
- [x] Dataset SHA-256 checksums recorded
- [x] Model and generation configuration recorded
- [x] Evaluation metrics defined
- [ ] Full baseline evaluation completed
- [ ] Baseline report generated
