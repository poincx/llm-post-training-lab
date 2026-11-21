from types import SimpleNamespace
from unittest.mock import patch

from llm_post_training_lab.evaluation.ifeval import evaluate_ifeval_records


def make_output(prompt, response, all_followed, followed_list):
    return SimpleNamespace(
        prompt=prompt,
        response=response,
        follow_all_instructions=all_followed,
        follow_instruction_list=followed_list,
    )


def test_evaluate_ifeval_records():
    records = [
        {
            "key": 1,
            "prompt": "Prompt 1",
            "response": "Response 1",
            "instruction_id_list": ["instruction_a"],
            "kwargs": [{}],
        },
        {
            "key": 2,
            "prompt": "Prompt 2",
            "response": "Response 2",
            "instruction_id_list": [
                "instruction_a",
                "instruction_b",
            ],
            "kwargs": [{}, {}],
        },
    ]

    strict_outputs = [
        make_output("Prompt 1", "Response 1", True, [True]),
        make_output("Prompt 2", "Response 2", False, [True, False]),
    ]

    loose_outputs = [
        make_output("Prompt 1", "Response 1", True, [True]),
        make_output("Prompt 2", "Response 2", True, [True, True]),
    ]

    with (
        patch(
            "llm_post_training_lab.evaluation.ifeval.evaluation_lib."
            "test_instruction_following_strict",
            side_effect=strict_outputs,
        ),
        patch(
            "llm_post_training_lab.evaluation.ifeval.evaluation_lib."
            "test_instruction_following_loose",
            side_effect=loose_outputs,
        ),
    ):
        result = evaluate_ifeval_records(records)

    assert result["task"] == "ifeval"
    assert result["num_examples"] == 2

    assert result["metrics"]["prompt_level_strict_accuracy"] == 0.5
    assert result["metrics"]["instruction_level_strict_accuracy"] == 2 / 3
    assert result["metrics"]["prompt_level_loose_accuracy"] == 1.0
    assert result["metrics"]["instruction_level_loose_accuracy"] == 1.0

    assert result["samples"][0]["score"] == 1.0
    assert result["samples"][1]["score"] == 0.0
