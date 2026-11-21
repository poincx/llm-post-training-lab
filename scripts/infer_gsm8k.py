import argparse
import json
from pathlib import Path

import torch

from llm_post_training_lab.inference import LLMInference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B-Base")
    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit must be positive")

    project_root = Path(__file__).resolve().parents[1]
    dataset_file = project_root / "data/gsm8k/test-50.jsonl"

    with dataset_file.open(encoding="utf-8") as f:
        examples = [json.loads(line) for line in f][: args.limit]

    print("Loading model...")
    llm = LLMInference(model_id=args.model_id)

    output_dir = project_root / "experiments/baseline_050/gsm8k"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "predictions.jsonl"

    with output_file.open("w", encoding="utf-8") as f:
        for index, example in enumerate(examples):
            prompt = (
                "Solve the following math problem. "
                "Show your reasoning and put your final answer "
                "after ####.\n\n"
                f"Question: {example['question']}\n"
                "Answer:"
            )

            prediction = llm.generate(
                prompt,
                max_new_tokens=args.max_new_tokens,
            )

            record = {
                "index": index,
                "question": example["question"],
                "reference": example["answer"],
                "prediction": prediction,
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(f"\nQuestion {index + 1}")
            print("Prediction:", prediction)

    if torch.cuda.is_available():
        print(
            "\nPeak GPU memory:",
            round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "GB",
        )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
