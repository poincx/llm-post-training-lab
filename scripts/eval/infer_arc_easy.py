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

DEFAULT_DATA_FILE = "data/arc_easy/test-50.jsonl"
DEFAULT_OUTPUT_DIR = "experiments/scratch/arc_easy"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def format_prompt(record: dict) -> str:
    choices = record["choices"]

    options = "\n".join(
        f"{label}. {text}" for label, text in zip(choices["label"], choices["text"])
    )

    return (
        "Answer the following multiple-choice science question. "
        "Choose the best answer. "
        "Respond with only the answer letter (A, B, C, or D).\n\n"
        f"Question: {record['question']}\n\n"
        f"{options}\n\n"
        "Answer:"
    )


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
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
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

    records = load_jsonl(data_file)

    if args.limit is not None and args.limit > len(records):
        raise ValueError(
            f"Requested {args.limit} examples, but only {len(records)} are available."
        )

    if args.limit is not None and args.limit > 0:
        records = records[: args.limit]

    output_path = output_dir / "predictions.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    revision_info = resolve_model_revision_info(args.model_id, args.revision)

    print("Loading model...")
    load_start = time.perf_counter()
    model = LLMInference(
        model_id=args.model_id,
        adapter_id=args.adapter_id,
        dtype=args.dtype,
        device_map=args.device_map,
        revision=args.revision,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    model_load_seconds = time.perf_counter() - load_start
    inference_start = time.perf_counter()

    predictions = []

    for index, record in enumerate(records, start=1):
        prompt = format_prompt(record)

        response = model.generate(
            prompt,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
        )

        predictions.append(
            {
                **record,
                "prompt": prompt,
                "response": response,
            }
        )

        print(f"[{index}/{len(records)}] Generated {record['example_id']}")

    save_jsonl(predictions, output_path)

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
        "num_examples": len(records),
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
            "Peak GPU memory:",
            round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "GB",
        )
    print(f"\nSaved {len(predictions)} predictions to {output_path}")


if __name__ == "__main__":
    main()
