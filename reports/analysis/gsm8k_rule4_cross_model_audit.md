# GSM8K Rule 4 Cross-Model Audit

This report applies the same Rule 4 audit logic to Base, SFT, and GRPO predictions. Rule 4 is the fallback numeric extractor used when `####`, `\boxed{}`, and explicit final-answer phrases are absent.

## Overview

| Model | Rule 4 reached | Rule 4 no number | Audited | Audited correct | Audited incorrect | Extracted from prompt echo | question_only | completion_only | both | Degenerate flag | Question copy | Instruction copy | Flagged correct candidates | Confirmed false positives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 258 | 0 | 258 | 101 | 157 | 0 | 0 | 188 | 70 | 0 | 0 | 0 | 0 | 0 |
| SFT | 913 | 3 | 910 | 443 | 467 | 8 | 8 | 784 | 118 | 4 | 9 | 0 | 1 | 0 |
| GRPO | 904 | 1 | 903 | 497 | 406 | 14 | 14 | 739 | 150 | 29 | 3 | 5 | 2 | 2 |

Rule 4 no-number exclusions:

- **Base**: none (run `baseline_full`)
- **SFT**: 51, 64, 1218 (run `sft_lora`)
- **GRPO**: 697 (run `grpo_gsm8k`)

## Scored-correct audit candidates and adjudication

A scored-correct Rule 4 row is a review candidate when it has a degenerate-repetition flag, contains a question/instruction copy, is extracted from a prompt echo or copied question, or is `question_only`. Candidates were reviewed with the same standard used for the original GRPO failure analysis.

| Model | example_id | extracted | source category | echo kind | degenerate | question copy | instruction copy | verdict | evidence |
|---|---:|---:|---|---|---|---|---|---|---|
| SFT | 664 | 32 | completion_only | none | True | False | False | not_false_positive | The completion solves the problem correctly and ends with 32; the degenerate_repetition flag is triggered by repeated 3s in the decimal 5.333333333333333, not by a repetitive degeneration. |
| GRPO | 166 | 5 | completion_only | instruction_and_question_label_echo | True | False | False | confirmed_false_positive | The completion generates a replacement car question after an instruction echo; rule 4 extracts 5 from '5 hours', which coincidentally equals the reference answer. |
| GRPO | 666 | 120 | question_only | question_echo | True | False | False | confirmed_false_positive | The completion only echoes the question and repeats a symbol; rule 4 extracts 120 from the echoed question, with no solution attempt for the original problem. |

## Confirmed false positives used in sensitivity re-inference

- Base: none; SFT: none; GRPO: [166, 666].
- Only confirmed false positives are set to zero in the complete re-inference sensitivity analysis in `experiments/analysis/gsm8k_paired_analysis.json`.
- Rule 4 no-number predictions are already scored incorrect by the evaluation; they are excluded from audit detail only.

## Method

- Audit logic is shared across models by `scripts/analysis/audit_gsm8k_rule4.py`: a prediction is included when `extract_gsm8k_answer` reaches rule 4 and finds a number.
- Leading exact prompt echoes are stripped before completing numeric token matching; numbers are normalized numeric tokens, not semantic or substring matches.
- The archived Base prompt differs from the ChatML prompt used by SFT and GRPO, as documented in the evaluation protocol; this audit compares outputs under each model's actual archived protocol.
- Heuristic flags identify review candidates, not confirmed false positives by themselves; adjudication is recorded in `scripts/analysis/gsm8k_audit_decisions.py`.

