import argparse
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

DATASET_ID = "openai/gsm8k"
DATASET_CONFIG = "main"
SPLIT = "test"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit must be positive")

    # Find the exact version of the dataset on Hugging Face Hub.
    revision = HfApi().dataset_info(DATASET_ID).sha

    print(f"Loading {DATASET_ID}...")
    print(f"Dataset revision: {revision}")

    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=SPLIT,
        revision=revision,
    )

    if len(dataset) < args.limit:
        raise ValueError(
            f"Requested {args.limit} examples, but only {len(dataset)} are available."
        )

    # Select the first N examples deterministically.
    subset = dataset.select(range(args.limit))

    output_dir = Path(__file__).resolve().parents[1] / "data" / "gsm8k"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"test-{args.limit}.jsonl"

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
        "split": SPLIT,
        "revision": revision,
        "fingerprint": dataset._fingerprint,
        "num_examples": len(subset),
        "selection": f"first {args.limit} examples",
    }

    metadata_file = output_dir / f"test-{args.limit}.metadata.json"

    metadata_file.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved {len(subset)} examples to {output_file}")
    print(f"Metadata saved to {metadata_file}")


if __name__ == "__main__":
    main()
