# Training Methodology

## 1. Overview

This document describes the supervised fine-tuning (SFT) and Group Relative Policy Optimization (GRPO) experiments conducted in this project.

Both experiments use `Qwen/Qwen3-0.6B-Base` as the base model and parameter-efficient fine-tuning with LoRA adapters.

The two runs are **independent branches** from the same base model:

```text
Qwen/Qwen3-0.6B-Base
├── + LoRA SFT  (rank 16) → sft_lora
└── + LoRA GRPO (rank 8)  → grpo_gsm8k
```

The GRPO adapter is **not** initialized from the SFT adapter, and no SFT → GRPO
chained experiment was run. All comparisons between SFT and GRPO are therefore
between independently trained model branches, not sequential post-training
stages. Training GRPO directly from Base is a controlled design choice for this
small-scale study, not the standard SFT-then-RL pipeline.

The experiments were conducted on a resource-constrained GPU environment:

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- VRAM: 8 GB
- Training precision: BF16
- Activation checkpointing: enabled

The objective was to investigate how supervised instruction tuning and verifiable-reward-based policy optimization affect mathematical reasoning and general task performance.

## 2. Supervised Fine-Tuning (SFT)

### 2.1 Training Data

The SFT dataset was constructed from the Tulu 3 SFT mixture.

The original cached dataset contained approximately 939,343 records. After filtering and source selection, a smaller training dataset was constructed.

| Property                        |        Value |
| ------------------------------- | -----------: |
| Selected sources                |           10 |
| Training samples                |        4,500 |
| Validation samples              |          500 |
| Samples per source (train)      |          450 |
| Samples per source (validation) |           50 |
| Maximum sequence length         | 2,048 tokens |

Selected sources:

- Aya
- FLAN
- WildChat
- WildGuardMix
- PersonaHub IFData
- Coconot
- SciRIFF
- No Robots
- OASST1
- TableGPT

Data preparation included deduplication using record IDs and hashes of the first user message.

Conversations were formatted using a Qwen-compatible ChatML template. The training objective applied loss only to assistant-generated tokens through `assistant_only_loss`.

### 2.2 Model and LoRA Configuration

| Parameter               | Value                                                         |
| ----------------------- | ------------------------------------------------------------- |
| Base model              | `Qwen/Qwen3-0.6B-Base`                                        |
| Precision               | BF16                                                          |
| LoRA rank               | 16                                                            |
| LoRA alpha              | 32                                                            |
| LoRA dropout            | 0.05                                                          |
| Bias                    | none                                                          |
| Task type               | CAUSAL_LM                                                     |
| Target modules          | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Packing                 | disabled                                                      |
| Maximum sequence length | 2,048                                                         |

The model's EOS and padding token IDs were explicitly synchronized with the tokenizer configuration before training.

### 2.3 Optimization Configuration

The SFT configuration for the completed run is in `configs/train/sft.yaml` and was executed by `scripts/train/sft.py`. It specifies:

| Parameter                      |                               Value |
| ------------------------------ | ----------------------------------: |
| Epochs                         |                                   2 |
| Per-device training batch size |                                   1 |
| Gradient accumulation steps    |                                  16 |
| Effective batch size           |                                  16 |
| Learning rate                  |                                2e-4 |
| Scheduler                      |                              cosine |
| Warmup steps                   |                                  20 |
| Weight decay                   |                                0.01 |
| Maximum training steps         |          -1 (no explicit step limit) |
| BF16                           |                             enabled |
| Activation checkpointing       |                             enabled |
| Optimizer seed                 |                                  42 |
| Data seed                      |                                  42 |

Evaluation and checkpoint saving were configured at 100-step intervals. Logging was configured every 10 steps. The saved training arguments in `experiments/runs/sft_lora/train/training_args.bin` record `warmup_steps=20`.

### 2.4 Training Result

The completed SFT run produced:

| Metric          |                 Result |
| --------------- | ---------------------: |
| Optimizer steps |                    564 |
| Validation loss |                   1.52 |
| Runtime         |          1,865 seconds |
| Adapter output  | `experiments/runs/sft_lora/train/` |

The resulting adapter was evaluated against the base model using GSM8K, IFEval, and ARC-Easy.

SFT improved ARC-Easy accuracy slightly but substantially reduced GSM8K and IFEval performance in this experiment. The observed regression is analyzed in the evaluation and failure-analysis reports.

## 3. Group Relative Policy Optimization (GRPO)

### 3.1 Training Data and Reward

GRPO training used the GSM8K training split.

| Property                 |                           Value |
| ------------------------ | ------------------------------: |
| Dataset                  |                           GSM8K |
| Training samples         |                           7,473 |
| Maximum training samples | 0 (no limit; full split used)   |
| Evaluation split         |                     GSM8K test |
| Test samples             |                           1,319 |

The training and evaluation samples came from separate dataset splits.

A verifiable reward function evaluated the final numerical answer against the reference answer. This provided an automatically checkable reward signal without requiring a learned reward model.

The GSM8K test split was not used as GRPO training data.

### 3.2 Model and LoRA Configuration

| Parameter      | Value                                                         |
| -------------- | ------------------------------------------------------------- |
| Base model     | `Qwen/Qwen3-0.6B-Base`                                        |
| Precision      | BF16                                                          |
| LoRA rank      | 8                                                             |
| LoRA alpha     | 16                                                            |
| LoRA dropout   | 0.05                                                          |
| Bias           | none                                                          |
| Task type      | CAUSAL_LM                                                     |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |

GRPO used a smaller LoRA rank than SFT. It trains a fresh adapter directly from
`Qwen/Qwen3-0.6B-Base` without loading the SFT adapter.

### 3.3 Optimization Configuration

| Parameter                      |   Value |
| ------------------------------ | ------: |
| Maximum training steps         |     100 |
| Per-device training batch size |       1 |
| Gradient accumulation steps    |       4 |
| Steps per generation           |       4 |
| Number of generations          |       4 |
| Maximum completion length      |     512 |
| Learning rate                  |    1e-5 |
| Scheduler                      |  cosine |
| Warmup steps                   |      10 |
| Weight decay                   |     0.0 |
| Maximum gradient norm          |     1.0 |
| BF16                           | enabled |
| Activation checkpointing       | enabled |
| Training seed                  |      42 |
| Data seed                      |      42 |

Generation configuration:

| Parameter          | Value |
| ------------------ | ----: |
| Temperature        |   0.7 |
| Top-p              |   0.9 |
| Repetition penalty |   1.1 |

GRPO objective configuration:

| Parameter                         | Value    |
| --------------------------------- | -------- |
| KL coefficient (`beta`)           | 0.0      |
| Clipping parameter (`epsilon`)    | 0.2      |
| Loss type                         | DAPO     |
| Reward scaling                    | group    |
| Number of optimization iterations | 1        |
| vLLM                              | disabled |

The zero KL coefficient means that no explicit KL penalty was applied through this objective configuration.

### 3.4 Training Result

| Metric         |                   Result |
| -------------- | -----------------------: |
| Training steps |                      100 |
| Runtime        |            1,149.37 seconds |
| Training loss  |                 0.016317 |
| Throughput     |       0.087 steps/second |
| Adapter output | `experiments/runs/grpo_gsm8k/train/` |

The training loss is TRL's aggregated GRPO/DAPO objective value and is not directly comparable to SFT cross-entropy loss.

The observed mean reward varied across training, taking values such as 0, 0.25, 0.5, 0.75, and 1.0. It did not show a sustained upward trend; average reward was 0.47 in both the first and second halves of training.

This result does not establish that the policy converged or that additional training would necessarily improve performance.

## 4. Hardware and Memory Constraints

The experiments were conducted on an NVIDIA RTX 4060 Laptop GPU with 8 GB of VRAM.

To accommodate the hardware constraints, both training pipelines used:

- BF16 mixed-precision training.
- LoRA instead of full-parameter fine-tuning.
- Activation checkpointing.
- Small per-device batch sizes.
- Gradient accumulation.

These choices reduced memory requirements while allowing the experiments to run on a consumer laptop GPU.

## 5. Training and Evaluation Separation

The project distinguishes training outputs from evaluation outputs.

| Experiment | Training artifact                    | Evaluation artifact                         |
| ---------- | ------------------------------------ | ------------------------------------------- |
| Base       | Pretrained model                     | `experiments/runs/baseline_full/eval/`      |
| SFT        | `experiments/runs/sft_lora/train/`   | `experiments/runs/sft_lora/eval/`           |
| GRPO       | `experiments/runs/grpo_gsm8k/train/` | `experiments/runs/grpo_gsm8k/eval/`         |

All three models were evaluated on the same complete configured benchmark splits:

- GSM8K test split: 1,319 samples
- IFEval train split: 541 samples
- ARC-Easy test split: 2,376 samples

The evaluation protocol documents the generation settings and protocol differences between model variants: the archived Base evaluation used `float16` and a plain GSM8K prompt, whereas SFT and GRPO used `bfloat16` and a ChatML-rendered GSM8K prompt; stop-token handling also differed, and GRPO GSM8K used a repetition penalty of 1.1.

## 6. Observed Limitations

Several limitations should be considered when interpreting the results:

1. **Small model scale:** The experiments use a 0.6B-parameter model. Results may not generalize to larger models.
2. **Limited training budget:** GRPO was trained for only 100 steps.
3. **Reward limitations:** Exact numerical answer matching does not verify the correctness of the reasoning process.
4. **Reward instability:** The observed GRPO reward did not exhibit a sustained upward trend.
5. **Evaluation protocol confounds:** The archived Base evaluation used `float16` and a plain GSM8K prompt, whereas SFT and GRPO used `bfloat16` and a ChatML-rendered GSM8K prompt; Base used a single EOS stop token, whereas SFT and GRPO used both `<|im_end|>` and `<|endoftext|>`. GRPO GSM8K evaluation also used a repetition penalty of 1.1, whereas Base and SFT used the default value of 1.0. These differences should be considered when interpreting comparisons between model variants (see [Evaluation Protocol](evaluation-protocol.md)).
6. **Potential pretraining contamination:** Separate training and test splits prevent direct split overlap, but cannot rule out contamination during the base model's pretraining.
7. **Pipeline scope:** The GRPO branch was trained directly from Base without SFT initialization. No SFT → GRPO chained experiment was conducted, so these results do not establish the effect of a standard SFT-then-RL pipeline.

## 7. Related Documentation

- [Evaluation Protocol](evaluation-protocol.md)
- [GSM8K Failure Analysis](../reports/analysis/gsm8k_failure_analysis.md)
- [GSM8K Paired Statistical Analysis](../reports/gsm8k_paired_analysis.md)
- [IFEval Paired Statistical Analysis](../reports/ifeval_paired_analysis.md)
- [ARC-Easy Paired Statistical Analysis](../reports/arc_easy_paired_analysis.md)
- [Project README](../README.md)
