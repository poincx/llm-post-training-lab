def exact_match(predictions: list[str], references: list[str]) -> float:
    """Calculate exact match accuracy."""
    if len(predictions) != len(references):
        raise ValueError("Predictions and references must have equal length.")

    if not references:
        raise ValueError("References cannot be empty.")

    correct = sum(
        pred.strip() == ref.strip() for pred, ref in zip(predictions, references)
    )

    return correct / len(references)
