# Qwen3-0.6B-Base 完整评估基线

## 1. 实验目的

建立 Qwen3-0.6B-Base 在完整 GSM8K、IFEval 和 ARC-Easy 数据集上的评估基线，为后续 SFT、DPO、GRPO 等后训练实验提供统一比较依据。

## 2. 模型与环境

| 配置       | 值                             |
| ---------- | ------------------------------ |
| Model      | `Qwen/Qwen3-0.6B-Base`         |
| Dtype      | `float16`                      |
| Device map | `auto`                         |
| Sampling   | Disabled                       |
| Seed       | 42                             |
| GPU        | NVIDIA RTX 4060 Laptop GPU 8GB |

## 3. 完整评估结果

### GSM8K

| 指标     |   结果 |
| -------- | -----: |
| 样本数   |  1,319 |
| 正确     |    872 |
| 错误     |    447 |
| Accuracy | 66.11% |

### IFEval

| 指标                              |   结果 |
| --------------------------------- | -----: |
| 样本数                            |    541 |
| Prompt-level strict accuracy      | 15.90% |
| Instruction-level strict accuracy | 28.54% |
| Prompt-level loose accuracy       | 17.56% |
| Instruction-level loose accuracy  | 30.22% |

### ARC-Easy

| 指标       |   结果 |
| ---------- | -----: |
| 样本数     |  2,376 |
| 正确       |  1,846 |
| 错误       |    530 |
| 未解析答案 |     98 |
| Accuracy   | 77.69% |

未解析答案计为错误，包含在 530 个错误中。

## 4. 推理性能

| 任务     | 模型加载 |   推理时间 |     总时间 |    峰值显存 |
| -------- | -------: | ---------: | ---------: | ----------: |
| GSM8K    |  10.62 s | 4,939.31 s | 4,949.93 s | 1,232.93 MB |
| IFEval   |   7.89 s | 4,706.79 s | 4,714.68 s | 1,297.29 MB |
| ARC-Easy |   5.87 s |   332.67 s |   338.54 s | 1,173.49 MB |

总运行时间：10,003.15 秒，约 2 小时 46 分 43 秒。

## 5. 数据集

| 任务     | 数据集                         | Split   | 样本数 |
| -------- | ------------------------------ | ------- | -----: |
| GSM8K    | `openai/gsm8k` (`main`)        | `test`  |  1,319 |
| IFEval   | `google/IFEval`                | `train` |    541 |
| ARC-Easy | `allenai/ai2_arc` (`ARC-Easy`) | `test`  |  2,376 |

数据集 revision、fingerprint 和 SHA-256 见 `docs/evaluation-protocol.md`。

## 6. 结果文件

实验输出目录：

`experiments/runs/baseline_full/`

每个 `eval/<task>/` 目录包含：

- `metrics.json`（已入库的紧凑指标）
- `predictions.jsonl`（ignored，SHA-256 记录在 `metadata.json`）
- `evaluation.json`（ignored，SHA-256 记录在 `metadata.json`）
- `run_metadata.json`（ignored，SHA-256 记录在 `metadata.json`）

实验汇总文件：

- 已入库证据：`experiments/runs/baseline_full/metadata.json`、`summary.json`、`config/eval.yaml` 与 `eval/<task>/metrics.json`
- 迁移保留的历史运行时元数据：`experiments/runs/baseline_full/experiment_metadata.json`（ignored；路径与 SHA-256 记录在 `metadata.json` 的 `artifacts` 中）

## 7. 基线结论

本次完整评估成功完成，共评估 4,236 条样本。

该结果作为 Base 模型基线冻结。后续后训练实验应沿用相同的数据集、prompt、生成参数和评估实现；如有协议变更，必须单独记录。

## 8. M2 状态

- [x] 完整数据集准备
- [x] 数据集校验值记录
- [x] 统一推理与评估入口
- [x] 运行时间与峰值显存测量
- [x] 三个任务完整评估
- [x] 基线报告生成

# Full Baseline Evaluation Report

## 1. Overview

This report documents the full baseline evaluation of `Qwen/Qwen3-0.6B-Base` before post-training.

The purpose of this baseline is to establish reproducible reference metrics for subsequent experiments involving supervised fine-tuning (SFT), preference optimization, and reinforcement learning.

All three evaluation tasks were run on their complete configured datasets.

| Task      |  Examples | Primary Metric                    |  Score |
| --------- | --------: | --------------------------------- | -----: |
| GSM8K     |     1,319 | Accuracy                          | 66.11% |
| IFEval    |       541 | Instruction-level strict accuracy | 28.54% |
| ARC-Easy  |     2,376 | Accuracy                          | 77.69% |
| **Total** | **4,236** |                                   |        |

## 2. Model and Environment

| Parameter   | Value                              |
| ----------- | ---------------------------------- |
| Model       | `Qwen/Qwen3-0.6B-Base`             |
| Dtype       | `float16`                          |
| Device map  | `auto`                             |
| Sampling    | Disabled                           |
| Random seed | 42                                 |
| GPU         | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU memory  | 8 GB                               |

The Base model was evaluated without applying a chat template. Original task prompts were preserved.

## 3. Dataset Configuration

| Task     | Dataset           | Configuration | Split   | Examples |
| -------- | ----------------- | ------------- | ------- | -------: |
| GSM8K    | `openai/gsm8k`    | `main`        | `test`  |    1,319 |
| IFEval   | `google/IFEval`   | —             | `train` |      541 |
| ARC-Easy | `allenai/ai2_arc` | `ARC-Easy`    | `test`  |    2,376 |

### Dataset Revisions

| Task     | Revision                                   | Fingerprint        |
| -------- | ------------------------------------------ | ------------------ |
| GSM8K    | `740312add88f781978c0658806c59bc2815b9866` | `415204891c496fb7` |
| IFEval   | `966cd89545d6b6acfd7638bc708b98261ca58e84` | `56741d62ddaff0cd` |
| ARC-Easy | `210d026faf9955653af8916fad021475a3f00453` | `e5d5843eb33ca03e` |

### Dataset SHA-256 Checksums

| Dataset File                   | SHA-256                                                            |
| ------------------------------ | ------------------------------------------------------------------ |
| `data/gsm8k/test-all.jsonl`    | `b97b1098bf87a0bb506fd94cbd01f00578d0e67b2d4054e076df045a0d191424` |
| `data/ifeval/test-all.jsonl`   | `f341a5fec5947baf7ade74a57e2d508b9808a9b5614ac7666b966ae10d8bb527` |
| `data/arc_easy/test-all.jsonl` | `a78c31a46cbd01e5b620277204abda79b0610721d2b92f45d0496b4627d1df39` |

## 4. Generation Settings

| Task     | Max New Tokens | Sampling |
| -------- | -------------: | -------- |
| GSM8K    |            512 | Disabled |
| IFEval   |          1,024 | Disabled |
| ARC-Easy |             16 | Disabled |

## 5. Evaluation Results

### 5.1 GSM8K

| Metric    | Result |
| --------- | -----: |
| Accuracy  | 66.11% |
| Correct   |    872 |
| Incorrect |    447 |
| Total     |  1,319 |

The evaluator extracts the final numeric answer using the following priority:

1. Official `####` answer marker
2. Numeric content in the last `\boxed{...}` expression
3. Explicit final-answer phrases
4. Last numeric value as a fallback

Numeric normalization uses Python `Decimal`.

### 5.2 IFEval

| Metric                            | Result |
| --------------------------------- | -----: |
| Prompt-level strict accuracy      | 15.90% |
| Instruction-level strict accuracy | 28.54% |
| Prompt-level loose accuracy       | 17.56% |
| Instruction-level loose accuracy  | 30.22% |

IFEval was evaluated using the original evaluation implementation and all 541 examples.

### 5.3 ARC-Easy

| Metric           | Result |
| ---------------- | -----: |
| Accuracy         | 77.69% |
| Correct          |  1,846 |
| Incorrect        |    530 |
| Unparsed answers |     98 |
| Total            |  2,376 |

The model was prompted to output only the answer choice (`A`, `B`, `C`, or `D`).

Unparsed answers were counted as incorrect.

## 6. Runtime and GPU Memory

| Task      | Model Loading |      Inference |           Total | Peak GPU Memory |
| --------- | ------------: | -------------: | --------------: | --------------: |
| GSM8K     |       10.62 s |     4,939.31 s |      4,949.93 s |     1,232.93 MB |
| IFEval    |        7.89 s |     4,706.79 s |      4,714.68 s |     1,297.29 MB |
| ARC-Easy  |        5.87 s |       332.67 s |        338.54 s |     1,173.49 MB |
| **Total** |   **24.38 s** | **9,978.77 s** | **10,003.15 s** | **1,297.29 MB** |

The total experiment runtime was approximately **2 hours, 46 minutes, and 43 seconds**.

Peak GPU memory usage across all tasks was approximately **1.30 GB**.

Runtime measurements include model loading and inference as recorded by each task's `run_metadata.json`. Inference time includes prediction generation and output writing.

## 7. Interpretation

This baseline establishes the reference performance of the pretrained Base model under the current evaluation protocol.

The GSM8K and ARC-Easy scores provide reference measurements for mathematical reasoning and multiple-choice knowledge evaluation. IFEval measures instruction-following behavior, which is expected to be limited for a Base model that has not undergone instruction tuning.

These results should not be interpreted as a comparison against instruction-tuned models, since no instruction tuning or preference optimization was applied.

The 98 unparsed ARC-Easy answers are an important diagnostic signal. Future experiments should preserve the same answer extraction and scoring protocol so that changes in accuracy remain comparable.

## 8. Reproducibility

The experiment used the frozen configuration preserved in:

`experiments/runs/baseline_full/config/eval.yaml`

That archived snapshot records `float16` and the legacy `output_dir` path. The
current `configs/eval/baseline.yaml` specifies `bfloat16` and the current
inference code renders GSM8K prompts with the chat template, so rerunning the
current Base configuration will not exactly reproduce this archived run; see
`experiments/runs/baseline_full/README.md`.

The evaluation protocol is documented in:

`docs/evaluation-protocol.md`

The full experiment outputs are stored in:

`experiments/runs/baseline_full/`

Each `eval/<task>/` directory contains the committed `metrics.json` plus ignored
local `predictions.jsonl`, `evaluation.json`, and `run_metadata.json` artifacts
(hashes recorded in `metadata.json`). The run-level metadata records the model,
sample size, and task measurements.

For subsequent post-training experiments, the following should remain unchanged unless a protocol revision is explicitly documented:

- Dataset revisions and checksums
- Prompt formats
- Generation settings
- Answer extraction and scoring logic
- Evaluation metrics

## 9. M2 Completion Status

- [x] Full GSM8K evaluation
- [x] Full IFEval evaluation
- [x] Full ARC-Easy evaluation
- [x] Runtime measurement
- [x] Peak GPU memory measurement
- [x] Dataset revisions and checksums recorded
- [x] Baseline evaluation report generated

**Full Baseline Evaluation — Completed.**
