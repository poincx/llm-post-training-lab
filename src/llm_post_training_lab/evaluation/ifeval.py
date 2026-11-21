import json
import random
import sys
from pathlib import Path
from typing import Any

from llm_post_training_lab.evaluation.schema import (
    EvaluationResult,
    EvaluationSample,
)

# Add the vendored IFEval package to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
IFEVAL_VENDOR = PROJECT_ROOT / "vendor" / "ifeval"

if str(IFEVAL_VENDOR) not in sys.path:
    sys.path.insert(0, str(IFEVAL_VENDOR))

from instruction_following_eval import evaluation_lib


def evaluate_ifeval_records(
    records: list[dict[str, Any]],
) -> EvaluationResult:
    """Evaluate IFEval records using the official evaluator."""

    if not records:
        raise ValueError("IFEval records cannot be empty.")

    inputs = []
    prompt_to_response = {}

    for record in records:
        prompt = record["prompt"]
        response = record["response"]

        if prompt in prompt_to_response:
            raise ValueError(f"Duplicate IFEval prompt: {prompt[:80]}")

        prompt_to_response[prompt] = response

        inputs.append(
            evaluation_lib.InputExample(
                key=int(record["key"]),
                instruction_id_list=record["instruction_id_list"],
                prompt=prompt,
                kwargs=[
                    {
                        key: value
                        for key, value in instruction_kwargs.items()
                        if value is not None
                    }
                    for instruction_kwargs in record["kwargs"]
                ],
            )
        )

    random.seed(42)
    strict_outputs = [
        evaluation_lib.test_instruction_following_strict(example, prompt_to_response)
        for example in inputs
    ]

    random.seed(42)
    loose_outputs = [
        evaluation_lib.test_instruction_following_loose(example, prompt_to_response)
        for example in inputs
    ]

    prompt_count = len(records)

    strict_prompt_correct = sum(
        output.follow_all_instructions for output in strict_outputs
    )

    loose_prompt_correct = sum(
        output.follow_all_instructions for output in loose_outputs
    )

    strict_instruction_correct = sum(
        sum(output.follow_instruction_list) for output in strict_outputs
    )

    loose_instruction_correct = sum(
        sum(output.follow_instruction_list) for output in loose_outputs
    )

    instruction_count = sum(len(record["instruction_id_list"]) for record in records)

    samples: list[EvaluationSample] = []

    for record, strict, loose in zip(records, strict_outputs, loose_outputs):
        samples.append(
            {
                "example_id": str(record["key"]),
                "prediction": record["response"],
                "reference": json.dumps(
                    {
                        "instruction_id_list": record["instruction_id_list"],
                        "kwargs": record["kwargs"],
                    },
                    ensure_ascii=False,
                ),
                "score": float(strict.follow_all_instructions),
                "details": {
                    "prompt_level_strict": strict.follow_all_instructions,
                    "prompt_level_loose": loose.follow_all_instructions,
                    "instruction_level_strict": strict.follow_instruction_list,
                    "instruction_level_loose": loose.follow_instruction_list,
                },
            }
        )

    return {
        "task": "ifeval",
        "num_examples": prompt_count,
        "metrics": {
            "prompt_level_strict_accuracy": strict_prompt_correct / prompt_count,
            "instruction_level_strict_accuracy": strict_instruction_correct
            / instruction_count
            if instruction_count
            else 0.0,
            "prompt_level_loose_accuracy": loose_prompt_correct / prompt_count,
            "instruction_level_loose_accuracy": loose_instruction_correct
            / instruction_count
            if instruction_count
            else 0.0,
        },
        "samples": samples,
    }
