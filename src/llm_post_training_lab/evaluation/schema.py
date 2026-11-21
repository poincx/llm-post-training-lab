from typing import Any, TypedDict


class EvaluationSample(TypedDict):
    example_id: str
    prediction: str
    reference: str
    score: float
    details: dict[str, Any]


class EvaluationResult(TypedDict):
    task: str
    num_examples: int
    metrics: dict[str, float]
    samples: list[EvaluationSample]
