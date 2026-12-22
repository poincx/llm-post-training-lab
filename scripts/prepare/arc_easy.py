import argparse
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

DATASET_ID = "allenai/ai2_arc"
CONFIG = "ARC-Easy"
SPLIT = "test"

OUTPUT_DIR = Path("data/arc_easy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Number of examples to prepare (default: 50; use 0 for the full dataset).",
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be non-negative")

    revision = HfApi().dataset_info(DATASET_ID).sha

    dataset = load_dataset(
        DATASET_ID,
        CONFIG,
        split=SPLIT,
        revision=revision,
    )

    limit = len(dataset) if args.limit == 0 else args.limit

    if limit > len(dataset):
        raise ValueError(f"Requested {limit} examples, but dataset has {len(dataset)}")

    suffix = "all" if args.limit == 0 else str(limit)
    output_path = OUTPUT_DIR / f"test-{suffix}.jsonl"
    metadata_path = OUTPUT_DIR / f"test-{suffix}.metadata.json"

    subset = dataset.select(range(limit))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for row in subset:
            record = {
                "example_id": row["id"],  # type:ignore
                "question": row["question"],  # type:ignore
                "choices": row["choices"],  # type:ignore
                "answer_key": row["answerKey"],  # type:ignore
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    metadata = {
        "dataset_id": DATASET_ID,
        "config": CONFIG,
        "split": SPLIT,
        "revision": revision,
        "fingerprint": dataset._fingerprint,
        "num_examples": len(subset),
        "selection": "all examples" if args.limit == 0 else f"first {limit} examples",
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Dataset: {DATASET_ID}")
    print(f"Config: {CONFIG}")
    print(f"Split: {SPLIT}")
    print(f"Revision: {revision}")
    print(f"Examples: {len(subset)}")
    print(f"Saved to: {output_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
