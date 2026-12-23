# Base vs. LoRA SFT Comparison

> This SFT adapter is an independent branch trained from
> `Qwen/Qwen3-0.6B-Base`. The GRPO adapter is a separate branch from the same
> base model and is not initialized from this SFT adapter.

## 1. Experimental Setup

- Base model: `Qwen/Qwen3-0.6B-Base`
- SFT method: LoRA
- Training dataset: Tulu 3 selected subset
- Training samples: 4,500
- Validation samples: 500
- Epochs: 2
- Random seed / data seed: 42 / 42
- Model precision: bfloat16
- Maximum sequence length: 2,048 tokens; sequence packing disabled
- Loss: assistant tokens only (`assistant_only_loss=true`)
- Effective batch size: 16 sequences per optimizer step (per-device batch 1 × gradient accumulation 16; single-device run assumed from the training configuration)
- Optimizer settings: learning rate `2e-4`, cosine schedule, 20 warmup steps, weight decay `0.01`
- Evaluation/checkpoint cadence: every 100 steps; retain up to 2 checkpoints
- LoRA: rank 16, alpha 32, dropout 0.05, bias `none`; target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- Assistant response terminator: `<|endoftext|>` (151643)
- Evaluation tasks, dataset splits, generation limits, and greedy decoding: same as M2 baseline
- Protocol differences from the archived Base run: SFT used `bfloat16` and a ChatML-rendered GSM8K prompt with dual stop tokens, whereas Base used `float16`, a plain GSM8K prompt, and a single EOS stop token (see `docs/evaluation-protocol.md`)
- Decoding: Greedy

Training configuration is defined in `configs/train/sft.yaml` and executed by
`scripts/train/sft.py`; the evaluation manifest is `configs/eval/sft.yaml`. The
adapter is saved at `experiments/runs/sft_lora/train/`.

## 2. Training Results

| Metric                   |         Value |
| ------------------------ | ------------: |
| Train loss               |         1.552 |
| Eval loss                |         1.520 |
| Eval mean token accuracy |        65.27% |
| Training runtime         | 1,865 seconds |
| Epochs                   |             2 |

## 3. Evaluation Run Metadata

The full evaluation used `sample_size: 0` (full configured test split) with
seed 42. All tasks used greedy decoding (`do_sample: false`). Generation
limits were 512 new tokens for GSM8K, 1,024 for IFEval, and 16 for ARC-Easy.
The recorded example counts and runtimes below come from
`experiments/runs/sft_lora/experiment_metadata.json` (ignored local artifact; hash in `metadata.json`).

| Task     | Examples | Model load (s) | Inference (s) | Total (s) | Peak GPU memory (MB) |
| -------- | -------: | -------------: | ------------: | --------: | -------------------: |
| GSM8K    |    1,319 |           8.74 |      4,885.23 |  4,893.97 |             1,271.45 |
| IFEval   |      541 |         134.29 |      3,852.52 |  3,986.81 |             1,335.79 |
| ARC-Easy |    2,376 |           3.10 |        207.05 |    210.15 |             1,215.44 |

Evaluation manifest model: `Qwen/Qwen3-0.6B-Base` with adapter
`experiments/runs/sft_lora/train/`. `sample_size: 0` means no subsampling was requested;
the recorded counts reflect each task's evaluated split.

## 4. Downstream Evaluation

### GSM8K

| Metric   |   Base |    SFT |     Delta |
| -------- | -----: | -----: | --------: |
| Accuracy | 66.11% | 51.55% | -14.56 pp |
| Correct  |    872 |    680 |      -192 |

### IFEval

| Metric             |   Base |    SFT |     Delta |
| ------------------ | -----: | -----: | --------: |
| Prompt strict      | 15.90% |  9.43% |  -6.47 pp |
| Instruction strict | 28.54% | 15.59% | -12.95 pp |
| Prompt loose       | 17.56% |  9.98% |  -7.58 pp |
| Instruction loose  | 30.22% | 16.07% | -14.15 pp |

### ARC-Easy

| Metric   |   Base |    SFT |    Delta |
| -------- | -----: | -----: | -------: |
| Accuracy | 77.69% | 78.45% | +0.76 pp |
| Correct  |   1846 |   1864 |      +18 |
| Unparsed |     98 |     86 |      -12 |

## 5. Analysis

The SFT run reduced evaluation loss from 1.812 to 1.520,
but this improvement did not translate into broad downstream
performance gains.

- GSM8K accuracy dropped substantially.
- All four IFEval metrics declined.
- ARC-Easy improved slightly.

The results suggest that the selected Tulu 3 SFT mixture and
training configuration did not improve general task performance.
The model may have experienced capability regression or
distributional interference.

Subsequent paired testing ([ARC-Easy Paired Statistical Analysis](arc_easy_paired_analysis.md))
confirmed that this small ARC-Easy difference is not statistically significant
(Holm-adjusted p = 0.512) and falls within the ±2 pp equivalence margin
(though ±1 pp equivalence was not established).

## 6. Generation Behavior

A 20-question GSM8K smoke test showed that 16 responses
terminated normally with `<|endoftext|>`. Four responses
reached the 512-token generation limit, exhibiting repetition
or incomplete answers.

Changing the assistant terminator from `<|im_end|>` to
`<|endoftext|>` resolved the primary stopping-token issue,
but did not eliminate repetitive generation.

## 7. Conclusion

This SFT experiment is not considered a successful general
capability improvement.

Key findings:

1. Lower token-level evaluation loss does not guarantee better
   downstream task performance.
2. The choice of assistant termination token affects generation
   behavior.
3. The selected instruction-tuning mixture may interfere with
   existing mathematical reasoning and instruction-following
   capabilities.
4. Negative results should be retained as part of the experiment
   history and used to guide subsequent experiments.
