import pytest

from llm_post_training_lab.objectives.rewards import (
    gsm8k_accuracy_reward,
    gsm8k_grpo_reward,
)


def test_gsm8k_reward_correct_answer():
    completions = ["The calculation is 8 * 8 = 64.\n#### 64"]
    answers = ["Some reasoning...\n#### 64"]

    assert gsm8k_accuracy_reward(completions, answers) == [1.0]


def test_gsm8k_reward_incorrect_answer():
    completions = ["The answer is 43."]
    answers = ["Some reasoning...\n#### 42"]

    assert gsm8k_accuracy_reward(completions, answers) == [0.0]


def test_gsm8k_reward_missing_answer():
    completions = ["I cannot solve this problem."]
    answers = ["Some reasoning...\n#### 42"]

    assert gsm8k_accuracy_reward(completions, answers) == [0.0]


def test_gsm8k_reward_normalized_answer():
    completions = ["The answer is $1,200."]
    answers = ["Some reasoning...\n#### 1200"]

    assert gsm8k_accuracy_reward(completions, answers) == [1.0]


def test_gsm8k_reward_batch():
    completions = [
        "The answer is 42.",
        "The answer is 10.",
        "I cannot solve this problem.",
    ]
    answers = [
        "#### 42",
        "#### 20",
        "#### 99",
    ]

    rewards = gsm8k_accuracy_reward(completions, answers)

    assert rewards == [1.0, 0.0, 0.0]
    assert len(rewards) == len(completions)


def test_gsm8k_reward_length_mismatch():
    completions = ["The answer is 42."]
    answers = ["#### 42", "#### 10"]

    with pytest.raises(ValueError, match="equal length"):
        gsm8k_accuracy_reward(completions, answers)


def test_gsm8k_grpo_reward_correct_answer():
    completions = [[{"role": "assistant", "content": "The answer is 64.\n#### 64"}]]
    answers = ["Some reasoning...\n#### 64"]

    assert gsm8k_grpo_reward(completions, answers) == [1.0]


def test_gsm8k_grpo_reward_incorrect_answer():
    completions = [[{"role": "assistant", "content": "The answer is 43."}]]
    answers = ["Some reasoning...\n#### 42"]

    assert gsm8k_grpo_reward(completions, answers) == [0.0]


def test_gsm8k_grpo_reward_empty_completion():
    completions = [[]]
    answers = ["Some reasoning...\n#### 42"]

    assert gsm8k_grpo_reward(completions, answers) == [0.0]


def test_gsm8k_grpo_reward_batch():
    completions = [
        [{"role": "assistant", "content": "The answer is 42."}],
        [{"role": "assistant", "content": "The answer is 10."}],
        [{"role": "assistant", "content": "I cannot solve this problem."}],
    ]
    answers = [
        "#### 42",
        "#### 20",
        "#### 99",
    ]

    rewards = gsm8k_grpo_reward(completions, answers)

    assert rewards == [1.0, 0.0, 0.0]
    assert len(rewards) == len(completions)
