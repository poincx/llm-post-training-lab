"""Prepare GSM8K data for conversational GRPO training."""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from llm_post_training_lab.metadata import sha256_file

DEFAULT_INPUT = Path("data/gsm8k/train.jsonl")
DEFAULT_OUTPUT = Path("data/grpo/gsm8k_train.jsonl")


def build_prompt(question: str) -> list[dict[str, str]]:
    """Build a conversational prompt without exposing the reference answer."""
    content = (
        "Solve the following math problem. "
        "Show your reasoning and put your final answer after ####.\n\n"
        f"{question}"
    )
    return [{"role": "user", "content": content}]


def prepare_record(record: dict) -> dict:
    """Convert one GSM8K record into the GRPO conversational format."""
    question = record.get("question")
    answer = record.get("answer")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Each record must contain a non-empty question.")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Each record must contain a non-empty answer.")

    if "source_index" not in record:
        raise ValueError("Each record must contain source_index.")

    return {
        "source_index": record["source_index"],
        "prompt": build_prompt(question.strip()),
        "answer": answer.strip(),
    }


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in tqdm(records, desc="Writing GRPO data"):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare conversational GSM8K data for GRPO training."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    records = load_jsonl(args.input)
    if not records:
        raise ValueError("Input dataset is empty.")

    prepared = [prepare_record(record) for record in records]

    write_jsonl(prepared, args.output)

    source_metadata_path = args.input.with_name(f"{args.input.stem}.metadata.json")
    source_metadata = {}
    if source_metadata_path.exists():
        with source_metadata_path.open("r", encoding="utf-8") as f:
            source_metadata = json.load(f)

    metadata = {
        "dataset_id": source_metadata.get("dataset_id", "openai/gsm8k"),
        "dataset_config": source_metadata.get("dataset_config", "main"),
        "split": source_metadata.get("split", "train"),
        "revision": source_metadata.get("revision"),
        "fingerprint": source_metadata.get("fingerprint"),
        "num_examples": len(prepared),
        "input_file": str(args.input),
        "input_sha256": sha256_file(args.input),
        "input_sha256_source": "runtime_preparation",
        "output_file": str(args.output),
        "output_sha256": sha256_file(args.output),
        "output_sha256_source": "runtime_preparation",
        "format": "conversational_grpo",
        "columns": ["source_index", "prompt", "answer"],
        "selection": "all input examples",
    }

    metadata_path = args.output.with_name(f"{args.output.stem}.metadata.json")
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Prepared {len(prepared)} examples.")
    print(f"Training data: {args.output}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
