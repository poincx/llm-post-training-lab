# Data

Dataset files are not committed to Git.

## GSM8K

- Source: openai/gsm8k
- Configuration: main
- Split: test
- Local evaluation subset: 50 examples
- Selection: first 50 examples in the original test split

## IFEval

- Source: google/IFEval
- Split: train
- Local evaluation subset: 50 examples
- Selection: first 50 examples in the original train split

Note: the local file is named `test-50.jsonl`, but the data comes from the `train` split.

## ARC-Easy

- Source: allenai/ai2_arc
- Configuration: ARC-Easy
- Split: test
- Local evaluation subset: 50 examples
- Selection: first 50 examples in the original test split
