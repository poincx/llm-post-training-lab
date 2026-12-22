import argparse
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

DATASET_ID = "openai/gsm8k"
DATASET_CONFIG = "main"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Number of examples to prepare (default: 50; use 0 for the full dataset).",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="test",
        help="Dataset split (default: test).",
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be non-negative")

    # Find the exact version of the dataset on Hugging Face Hub.
    revision = HfApi().dataset_info(DATASET_ID).sha

    print(f"Loading {DATASET_ID}...")
    print(f"Dataset revision: {revision}")

    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=args.split,
        revision=revision,
    )

    limit = len(dataset) if args.limit == 0 else args.limit

    if limit > len(dataset):
        raise ValueError(
            f"Requested {limit} examples, but only {len(dataset)} are available."
        )

    # Select the first N examples deterministically.
    subset = dataset.select(range(limit))
    suffix = "all" if args.limit == 0 else str(limit)

    output_dir = Path(__file__).resolve().parents[2] / "data" / "gsm8k"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.split == "train":
        output_file = output_dir / "train.jsonl"
    else:
        output_file = output_dir / f"test-{suffix}.jsonl"

    with output_file.open("w", encoding="utf-8") as f:
        for index, example in enumerate(subset):
            record = {
                "source_index": index,
                "question": example["question"],  # type: ignore
                "answer": example["answer"],  # type: ignore
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Save dataset provenance.
    metadata = {
        "dataset_id": DATASET_ID,
        "dataset_config": DATASET_CONFIG,
        "split": args.split,
        "revision": revision,
        "fingerprint": dataset._fingerprint,
        "num_examples": len(subset),
        "selection": "all examples" if args.limit == 0 else f"first {limit} examples",
    }

    if args.split == "train":
        metadata_file = output_dir / "train.metadata.json"
    else:
        metadata_file = output_dir / f"test-{suffix}.metadata.json"

    metadata_file.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved {len(subset)} examples to {output_file}")
    print(f"Metadata saved to {metadata_file}")


if __name__ == "__main__":
    main()
