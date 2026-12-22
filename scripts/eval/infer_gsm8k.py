import argparse
import json
import time
from pathlib import Path

import torch
from transformers import set_seed

from llm_post_training_lab.inference import LLMInference
from llm_post_training_lab.metadata import (
    resolve_model_revision_info,
    sha256_file,
)

DEFAULT_DATA_FILE = "data/gsm8k/test-50.jsonl"
DEFAULT_OUTPUT_DIR = "experiments/scratch/gsm8k"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of examples to read (default: all; use 0 for all examples).",
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        default=None,
        help=f"Input JSONL file (default: {DEFAULT_DATA_FILE}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Directory for predictions.jsonl (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Repetition penalty for generation (GRPO checkpoints were trained with 1.1).",
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--adapter-id", default=None)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

    set_seed(args.seed)

    project_root = Path(__file__).resolve().parents[2]
    data_file = args.data_file or project_root / DEFAULT_DATA_FILE
    output_dir = args.output_dir or project_root / DEFAULT_OUTPUT_DIR

    examples = load_jsonl(data_file)

    if args.limit is not None and args.limit > len(examples):
        raise ValueError(
            f"Requested {args.limit} examples, but only {len(examples)} are available."
        )

    if args.limit is not None and args.limit > 0:
        examples = examples[: args.limit]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    revision_info = resolve_model_revision_info(args.model_id, args.revision)

    print("Loading model...")
    load_start = time.perf_counter()
    llm = LLMInference(
        model_id=args.model_id,
        adapter_id=args.adapter_id,
        dtype=args.dtype,
        device_map=args.device_map,
        revision=args.revision,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    model_load_seconds = time.perf_counter() - load_start

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "predictions.jsonl"

    inference_start = time.perf_counter()

    with output_file.open("w", encoding="utf-8") as f:
        for index, example in enumerate(examples):
            messages = [
                {
                    "role": "user",
                    "content": (
                        "Solve the following math problem. "
                        "Show your reasoning and put your final answer "
                        "after ####.\n\n"
                        f"Question: {example['question']}"
                    ),
                }
            ]

            prompt = llm.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            prediction = llm.generate(
                prompt,
                max_new_tokens=args.max_new_tokens,
                repetition_penalty=args.repetition_penalty,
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
        torch.cuda.synchronize()

    inference_seconds = time.perf_counter() - inference_start
    total_seconds = model_load_seconds + inference_seconds

    peak_gpu_memory_mb = None

    if torch.cuda.is_available():
        peak_gpu_memory_mb = round(
            torch.cuda.max_memory_allocated() / 1024**2,
            2,
        )

    metadata = {
        "model_id": args.model_id,
        **revision_info.as_metadata(),
        "adapter_id": args.adapter_id,
        "dtype": args.dtype,
        "device_map": args.device_map,
        "seed": args.seed,
        "dataset_file": str(data_file),
        "dataset_sha256": sha256_file(data_file),
        "dataset_sha256_source": "runtime_evaluation",
        "num_examples": len(examples),
        "model_load_seconds": round(model_load_seconds, 2),
        "inference_seconds": round(inference_seconds, 2),
        "total_seconds": round(total_seconds, 2),
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
    }

    metadata_file = output_dir / "run_metadata.json"
    metadata_file.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if torch.cuda.is_available():
        print(
            "\nPeak GPU memory:",
            round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "GB",
        )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
