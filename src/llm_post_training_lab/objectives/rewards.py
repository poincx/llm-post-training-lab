from llm_post_training_lab.evaluation.gsm8k import (
    extract_gsm8k_answer,
    normalize_answer,
)


def gsm8k_accuracy_reward(
    completions: list[str],
    answers: list[str],
) -> list[float | None]:
    """Return binary rewards for GSM8K answer correctness."""
    if len(completions) != len(answers):
        raise ValueError("Completions and answers must have equal length.")

    rewards = []

    for completion, reference in zip(completions, answers):
        predicted = extract_gsm8k_answer(completion)
        expected = extract_gsm8k_answer(reference)

        is_correct = (
            predicted is not None
            and expected is not None
            and normalize_answer(predicted) == normalize_answer(expected)
        )

        rewards.append(1.0 if is_correct else 0.0)

    return rewards


def gsm8k_grpo_reward(
    completions: list[list[dict]],
    answer: list[str],
    **kwargs,
) -> list[float | None]:
    """TRL GRPO reward function for conversational GSM8K data."""
    texts = []

    for completion in completions:
        if not completion:
            texts.append("")
            continue

        last_message = completion[-1]
        texts.append(
            last_message.get("content", "") if isinstance(last_message, dict) else ""
        )

    return gsm8k_accuracy_reward(texts, answer)
