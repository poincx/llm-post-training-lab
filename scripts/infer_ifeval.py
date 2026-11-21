import argparse
import json
from pathlib import Path

from llm_post_training_lab.inference import LLMInference


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B-Base")
    args = parser.parse_args()

    input_path = Path("data/ifeval/test-50.jsonl")
    output_path = Path("experiments/baseline_050/ifeval/predictions.jsonl")

    records = load_jsonl(input_path)

    if args.limit is not None:
        records = records[: args.limit]

    model = LLMInference(model_id=args.model_id)

    predictions = []

    for index, record in enumerate(records, start=1):
        response = model.generate(
            record["prompt"],
            max_new_tokens=args.max_new_tokens,
        )

        predictions.append(
            {
                **record,
                "response": response,
            }
        )

        print(f"[{index}/{len(records)}] Generated key={record['key']}")

    save_jsonl(predictions, output_path)

    print(f"\nSaved {len(predictions)} predictions to {output_path}")


if __name__ == "__main__":
    main()
