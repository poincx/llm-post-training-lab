import argparse
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

DATASET_ID = "google/IFEval"
SPLIT = "train"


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

    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "data/ifeval"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Getting dataset revision...")
    revision = HfApi().dataset_info(DATASET_ID).sha

    print("Loading IFEval...")
    dataset = load_dataset(
        DATASET_ID,
        split=SPLIT,
        revision=revision,
    )

    limit = len(dataset) if args.limit == 0 else args.limit

    if limit > len(dataset):
        raise ValueError(f"Requested {limit} examples, but dataset has {len(dataset)}")

    subset = dataset.select(range(limit))
    suffix = "all" if args.limit == 0 else str(limit)

    output_file = output_dir / f"test-{suffix}.jsonl"

    with output_file.open("w", encoding="utf-8") as f:
        for example in subset:
            record = {
                "key": example["key"],  # type: ignore
                "prompt": example["prompt"],  # type: ignore
                "instruction_id_list": example["instruction_id_list"],  # type: ignore
                "kwargs": example["kwargs"],  # type: ignore
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    metadata = {
        "dataset_id": DATASET_ID,
        "split": SPLIT,
        "revision": revision,
        "fingerprint": subset._fingerprint,
        "num_examples": len(subset),
        "selection": "all examples" if args.limit == 0 else f"first {limit} examples",
    }

    metadata_file = output_dir / f"test-{suffix}.metadata.json"

    with metadata_file.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Dataset revision: {revision}")
    print(f"Examples: {len(subset)}")
    print(f"Saved to: {output_file}")
    print(f"Metadata: {metadata_file}")


if __name__ == "__main__":
    main()
