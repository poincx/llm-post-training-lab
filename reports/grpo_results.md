# GRPO on GSM8K: Training and Evaluation Results

> **Branch note:** This GRPO run is an independent branch trained directly from
> `Qwen/Qwen3-0.6B-Base`. It does not load or continue from the SFT adapter. SFT
> vs GRPO comparisons below compare two independently trained branches.

## 1. Experimental Setup

| Setting                 | Value                                                                           |
| ----------------------- | ------------------------------------------------------------------------------- |
| Base model              | `Qwen/Qwen3-0.6B-Base`                                                          |
| Method                  | GRPO with LoRA                                                                  |
| Training dataset        | `openai/gsm8k`, `main`, `train`                                                 |
| Training examples       | 7,473 (full split)                                                              |
| Dataset revision        | `740312add88f781978c0658806c59bc2815b9866`                                      |
| Random seed / data seed | 42 / 42                                                                         |
| Precision / GPU         | BF16 / NVIDIA RTX 4060 Laptop GPU (8 GB)                                        |
| Optimizer               | Learning rate `1e-5`, cosine schedule, 10 warmup steps, weight decay 0          |
| Batch and sampling      | Per-device batch 1, gradient accumulation 4, 4 generations per prompt           |
| Completion limit        | 512 tokens                                                                      |
| GRPO settings           | `beta=0`, `epsilon=0.2`, `loss_type=dapo`, `scale_rewards=group`, one iteration |
| Generation settings     | Temperature 0.7, top-p 0.9, repetition penalty 1.1                              |
| LoRA                    | Rank 8, alpha 16, dropout 0.05; attention and MLP projection modules            |

The run configuration is `configs/train/grpo.yaml`; data conversion is performed by
`scripts/prepare/grpo_gsm8k.py`. Dataset preparation metadata records all 7,473
training examples, the source revision, and input/output JSONL SHA-256 checksums
in `data/grpo/gsm8k_train.metadata.json`, with source fields marked
`retroactive_file_hash`. The checksums were computed after the completed
experiment from the surviving local files.
The training prompt contains the question; the `answer` column contains the
reference final answer used by the binary exact-match reward. The reference
reasoning text is not included in the reward target.

The reward is 1 for an extracted final answer that exactly matches the normalized
reference answer, and 0 otherwise. It does not assess the validity of intermediate
reasoning. With group reward scaling, groups whose completions all receive the
same reward have zero relative advantages and provide no policy-gradient signal.

## 2. Training Results

| Metric                            |                                   Value |
| --------------------------------- | --------------------------------------: |
| Optimizer steps                   |                                     100 |
| Training runtime                  |                        1,149.37 seconds |
| Training loss (trainer aggregate) |                                 0.01632 |
| Samples per second                |                                   0.348 |
| Steps per second                  |                                   0.087 |
| Final epoch fraction              |                                 0.01338 |
| Final checkpoint                  | `experiments/runs/grpo_gsm8k/train/checkpoint-100` |

The trainer state is saved in `experiments/runs/grpo_gsm8k/train/trainer_state.json`.
The reported epoch fraction means that 100 optimizer steps covered only about
1.34% of a pass over the dataset under this run's sampling configuration. The
training loss is the trainer's GRPO objective value and is not directly
comparable to SFT cross-entropy loss.

### Training dynamics

Rewards varied across steps, with no sustained upward trend. The last logged
step had reward 0.75 and reward standard deviation 0.5; the preceding step had
zero reward variance, zero loss, and zero gradient norm. Across the run, some
steps had zero-variance groups while others had non-zero gradient norms. This is
consistent with the sparse binary reward, but does not by itself establish why
the final benchmark score remained below Base.

Completion lengths varied substantially. Some reached the 512-token limit, and
the final logged step had a clipped-completion ratio of 0.25. This indicates
that truncation occurred at least occasionally; it should be considered when
interpreting answer extraction and reward behavior.

## 3. Evaluation Run Metadata

All evaluations used the full configured splits with greedy decoding. The
dataset sizes and timing below come from
`experiments/runs/grpo_gsm8k/experiment_metadata.json` (ignored local artifact; hash in `metadata.json`).

| Task     | Examples | Model load (s) | Inference (s) | Total (s) | Peak GPU memory (MB) |
| -------- | -------: | -------------: | ------------: | --------: | -------------------: |
| GSM8K    |    1,319 |           4.29 |      8,788.39 |  8,792.68 |             1,252.20 |
| IFEval   |      541 |           5.05 |      8,833.81 |  8,838.86 |             1,316.54 |
| ARC-Easy |    2,376 |           3.25 |        629.82 |    633.07 |             1,196.19 |

Evaluation settings are defined in `configs/eval/grpo.yaml`: generation limits
are 512, 1,024, and 16 new tokens for GSM8K, IFEval, and ARC-Easy respectively.
GSM8K additionally uses repetition penalty 1.1. The Base and SFT manifests do
not set a repetition penalty, so their GSM8K decoding settings are not
identical in this respect; IFEval and ARC-Easy use the default 1.0 in all
three runs. Scores below are the recorded results; comparisons that depend on
small differences should account for this protocol variation.

## 4. Downstream Evaluation

### GSM8K

| Metric   |      Base |       SFT |      GRPO | GRPO − Base | GRPO − SFT |
| -------- | --------: | --------: | --------: | ----------: | ---------: |
| Accuracy |    66.11% |    51.55% |    59.89% |    −6.22 pp |   +8.34 pp |
| Correct  | 872/1,319 | 680/1,319 | 790/1,319 |         −82 |       +110 |

The independent GRPO branch scored 8.34 pp above SFT in this evaluation, but
remained 6.22 pp below Base.

### IFEval

| Metric             |   Base |    SFT |   GRPO | GRPO − Base | GRPO − SFT |
| ------------------ | -----: | -----: | -----: | ----------: | ---------: |
| Prompt strict      | 15.90% |  9.43% | 16.27% |    +0.37 pp |   +6.84 pp |
| Instruction strict | 28.54% | 15.59% | 29.14% |    +0.60 pp |  +13.55 pp |
| Prompt loose       | 17.56% |  9.98% | 18.48% |    +0.92 pp |   +8.50 pp |
| Instruction loose  | 30.22% | 16.07% | 31.18% |    +0.96 pp |  +15.11 pp |

GRPO scored above Base and SFT on all four recorded metrics. These are
observed single-run differences, not evidence of statistically reliable gains.

### ARC-Easy

| Metric   |        Base |         SFT |        GRPO | GRPO − Base | GRPO − SFT |
| -------- | ----------: | ----------: | ----------: | ----------: | ---------: |
| Accuracy |      77.69% |      78.45% |      77.78% |    +0.09 pp |   −0.67 pp |
| Correct  | 1,846/2,376 | 1,864/2,376 | 1,848/2,376 |          +2 |        −16 |
| Unparsed |          98 |          86 |          97 |          −1 |        +11 |

ARC-Easy accuracy was close to Base. The evaluator counts unparsed answers as
incorrect.

Prediction and evaluation artifacts are stored per task in
`experiments/runs/grpo_gsm8k/eval/{gsm8k,ifeval,arc_easy}/` as `predictions.jsonl`
and `evaluation.json`.

## 5. Interpretation and Limitations

The run demonstrates that the GRPO training and evaluation pipeline completed,
and the GSM8K score was higher than the SFT score in this run. It does not
demonstrate a GSM8K improvement over the Base model. Reward logs fluctuated
without a sustained rise, and the training budget covered a small fraction of
one dataset pass.

The experiment has several limitations:

- Only one training run was performed; no multi-seed intervals are available
  (test-set paired significance and equivalence analyses are reported separately
  in [GSM8K](gsm8k_paired_analysis.md), [IFEval](ifeval_paired_analysis.md), and
  [ARC-Easy](arc_easy_paired_analysis.md)).
- The exact-match reward is sparse and does not verify reasoning steps.
- Some generated completions reached the token limit.
- Evaluation decoding included repetition penalty 1.1 for GRPO GSM8K, while
  the Base and SFT manifests omit it; IFEval and ARC-Easy use the default
  1.0 in all runs.
- Benchmark contamination from pretraining cannot be ruled out.
- The GRPO branch was trained directly from Base without SFT initialization.
  No SFT → GRPO chained experiment was run, so these results do not
  characterize a standard SFT-then-RL pipeline.

Accordingly, in the paired analyses, the small GRPO − Base differences on
IFEval and ARC-Easy are not statistically significant (ARC-Easy is equivalent
within ±1 pp and ±2 pp, whereas IFEval equivalence is not established within
±2 pp), and they should not be read as general capability gains.

## 6. Conclusion

The project independently implements core GRPO components and includes tests
that compare them with TRL 1.19.0. The LoRA training run completed 100 steps and
produced a GSM8K exact-match reward model. In the recorded evaluation, the
independent GRPO branch scored higher than SFT on GSM8K and IFEval, remained
below Base on GSM8K, and was approximately level with Base on ARC-Easy. The evidence supports successful
pipeline execution and mixed benchmark outcomes, but not a demonstrated
mathematical reasoning improvement over the Base model.

## 7. Reproducibility

| Component                  | Location                                                             |
| -------------------------- | -------------------------------------------------------------------- |
| GRPO configuration         | `configs/train/grpo.yaml`                                                  |
| Evaluation configuration   | `configs/eval/grpo.yaml`                                             |
| Training data and metadata | `data/grpo/gsm8k_train.jsonl`, `data/grpo/gsm8k_train.metadata.json` |
| Training script            | `scripts/train/grpo.py`                                              |
| Reward implementation      | `src/llm_post_training_lab/objectives/rewards.py`                    |
| Trainer state and adapter  | `experiments/runs/grpo_gsm8k/train/`                                 |
| Evaluation outputs         | `experiments/runs/grpo_gsm8k/eval/`                                  |

Training command:

```bash
uv run python -m scripts.train.grpo \
    --config configs/train/grpo.yaml \
    --max-steps 100 \
    --run-id grpo_gsm8k_repro
```

The archived run uses `run_id: grpo_gsm8k`; reruns must use a new `run_id` so
the archived evidence stays immutable.

The base model Hub revision is pinned in the current configs to
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd` and recorded in the experiment and
task metadata. For the archived runs this revision was inferred after the fact
from the local Hugging Face cache and is marked `retroactive_local_cache`
rather than having been captured at run time. The archived training JSONL
checksum is
`8e8e17ea9cb30cd7a6e32907fefb246ddb7a930077ab6b3d4934d121372fef90`
(computed from the surviving file after the run and recorded with
`output_sha256_source: "retroactive_file_hash"`). Preserve the lockfile and
environment metadata as well for a bitwise or exact reproduction attempt.
