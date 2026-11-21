import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

DATASET_ID = "allenai/ai2_arc"
CONFIG = "ARC-Easy"
SPLIT = "test"
LIMIT = 50

OUTPUT_DIR = Path("data/arc_easy")
OUTPUT_PATH = OUTPUT_DIR / "test-50.jsonl"
METADATA_PATH = OUTPUT_DIR / "metadata.json"


def main():
    revision = HfApi().dataset_info(DATASET_ID).sha

    dataset = load_dataset(
        DATASET_ID,
        CONFIG,
        split=SPLIT,
        revision=revision,
    )

    records = []

    for row in dataset.select(range(min(LIMIT, len(dataset)))):
        records.append(
            {
                "example_id": row["id"],  # type:ignore
                "question": row["question"],  # type:ignore
                "choices": row["choices"],  # type:ignore
                "answer_key": row["answerKey"],  # type:ignore
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    metadata = {
        "dataset_id": DATASET_ID,
        "config": CONFIG,
        "split": SPLIT,
        "revision": revision,
        "fingerprint": dataset._fingerprint,
        "num_examples": len(records),
    }

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Dataset: {DATASET_ID}")
    print(f"Config: {CONFIG}")
    print(f"Split: {SPLIT}")
    print(f"Revision: {revision}")
    print(f"Examples: {len(records)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
