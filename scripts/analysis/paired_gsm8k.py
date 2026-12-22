"""Paired statistical analysis for GSM8K, including audit sensitivity re-inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from llm_post_training_lab.experiment_runs import get_git_state
from llm_post_training_lab.metadata import sha256_file
from scripts.analysis.gsm8k_audit_decisions import (
    CONFIRMED_FALSE_POSITIVES,
    MODEL_RUN_IDS,
)
from scripts.analysis.paired_stats import (
    N_BOOTSTRAP,
    SEED,
    analyse_paired_clusters,
    holm_adjust,
)

ROOT = Path(__file__).resolve().parents[2]
RUN_IDS = MODEL_RUN_IDS
EXPERIMENTS = {
    name: ROOT / "experiments/runs" / run_id / "eval/gsm8k/evaluation.json"
    for name, run_id in RUN_IDS.items()
}
AUDIT_DECISIONS_PATH = ROOT / "scripts/analysis/gsm8k_audit_decisions.py"
OUTPUT_PATH = ROOT / "experiments/analysis/gsm8k_paired_analysis.json"
COMPARISONS = [
    ("Base", "SFT"),
    ("SFT", "GRPO"),
    ("Base", "GRPO"),
]


def load_scores(path: Path) -> dict[int, int]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    scores = {}
    for sample in data["samples"]:
        example_id = int(sample["example_id"])
        score = int(sample["score"])
        if score not in (0, 1):
            raise ValueError(f"Invalid score: {score}")
        if example_id in scores:
            raise ValueError(f"Duplicate example_id: {example_id}")
        scores[example_id] = score

    return scores


def validate_alignment(scores_by_model: dict[str, dict[int, int]]) -> list[int]:
    reference_ids = set(scores_by_model["Base"])
    for name, values in scores_by_model.items():
        if set(values) != reference_ids:
            raise ValueError(f"Sample IDs do not match: {name}")
    return sorted(reference_ids)


def build_score_arrays(
    scores_by_model: dict[str, dict[int, int]],
    ids: list[int],
) -> dict[str, np.ndarray]:
    return {
        name: np.array([values[i] for i in ids], dtype=np.int8)
        for name, values in scores_by_model.items()
    }


def apply_false_positives(
    arrays: dict[str, np.ndarray],
    ids: list[int],
    false_positives: dict[str, frozenset[int]] | dict[str, set[int]],
) -> dict[str, np.ndarray]:
    """Return copies of score arrays with confirmed false positives set to zero."""
    adjusted = {name: values.copy() for name, values in arrays.items()}
    id_to_position = {example_id: i for i, example_id in enumerate(ids)}

    for model, example_ids in false_positives.items():
        if model not in adjusted:
            raise ValueError(f"Unknown model in false positives: {model}")
        for example_id in sorted(example_ids):
            if example_id not in id_to_position:
                raise ValueError(
                    f"Missing audited example ID for {model}: {example_id}"
                )
            position = id_to_position[example_id]
            if adjusted[model][position] != 1:
                raise ValueError(
                    f"Confirmed false positive is not scored correct: "
                    f"{model} example_id={example_id}"
                )
            adjusted[model][position] = 0
    return adjusted


def model_summary(arrays: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "correct": int(values.sum()),
            "incorrect": int(len(values) - values.sum()),
            "n_samples": len(values),
            "accuracy": float(values.mean()),
        }
        for name, values in arrays.items()
    }


def analyse_comparisons(
    arrays: dict[str, np.ndarray],
    *,
    rng: np.random.Generator,
    n_bootstrap: int = N_BOOTSTRAP,
) -> list[dict[str, Any]]:
    clusters = {
        name: [
            np.asarray([score], dtype=int)
            for score in values
        ]
        for name, values in arrays.items()
    }

    results = []
    for old_name, new_name in COMPARISONS:
        result = analyse_paired_clusters(
            clusters[old_name],
            clusters[new_name],
            old_name=old_name,
            new_name=new_name,
            test_method="exact_mcnemar",
            margins=[],
            rng=rng,
            n_bootstrap=n_bootstrap,
        )
        # Keep the historical GSM8K result keys alongside the shared fields.
        result["old_accuracy"] = result["old_value"]
        result["new_accuracy"] = result["new_value"]
        result["accuracy_diff"] = result["diff"]
        result["accuracy_diff_pp"] = result["diff_pp"]
        result["mcnemar_exact_p"] = result["p_value"]
        results.append(result)

    adjusted_p = holm_adjust([result["p_value"] for result in results])
    for result, p_adjusted in zip(results, adjusted_p):
        result["holm_adjusted_p"] = p_adjusted
    return results


def main() -> None:
    scores = {name: load_scores(path) for name, path in EXPERIMENTS.items()}
    ids = validate_alignment(scores)
    arrays = build_score_arrays(scores, ids)
    adjusted_arrays = apply_false_positives(
        arrays,
        ids,
        CONFIRMED_FALSE_POSITIVES,
    )

    rng = np.random.default_rng(SEED)
    original_results = analyse_comparisons(arrays, rng=rng)
    sensitivity_results = analyse_comparisons(adjusted_arrays, rng=rng)

    false_positives_by_model = {
        name: sorted(CONFIRMED_FALSE_POSITIVES[name])
        for name in RUN_IDS
    }
    excluded_example_ids = sorted(
        {
            example_id
            for example_ids in false_positives_by_model.values()
            for example_id in example_ids
        }
    )
    grpo_adjusted = adjusted_arrays["GRPO"]

    output = {
        "dataset": "GSM8K test",
        "n_samples": len(ids),
        "bootstrap_replicates": N_BOOTSTRAP,
        "bootstrap_seed": SEED,
        "bootstrap_method": (
            "Paired percentile bootstrap resampling examples with replacement; "
            "the same resampled examples are used for both models."
        ),
        "multiple_comparison_correction": {
            "primary_p_values": (
                "Holm-Bonferroni within GSM8K accuracy across 3 pairwise "
                "comparisons"
            ),
            "sensitivity_p_values": (
                "Holm-Bonferroni within the GSM8K false-positive sensitivity "
                "analysis across the same 3 pairwise comparisons"
            ),
        },
        "provenance": {
            "script": "scripts/analysis/paired_gsm8k.py",
            "git": get_git_state(ROOT),
            "inputs": {
                name: {
                    "run_id": RUN_IDS[name],
                    "path": path.relative_to(ROOT).as_posix(),
                    "sha256": sha256_file(path),
                }
                for name, path in EXPERIMENTS.items()
            },
            "audit_decisions": {
                "path": AUDIT_DECISIONS_PATH.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(AUDIT_DECISIONS_PATH),
            },
        },
        "model_summary": model_summary(arrays),
        "comparisons": original_results,
        "sensitivity_analysis": {
            "method": (
                "Set confirmed evaluation false positives to zero for each "
                "model, then recompute all pairwise McNemar tests, "
                "Holm-adjusted p-values, paired bootstrap CIs, and effect sizes"
            ),
            "confirmed_false_positives": false_positives_by_model,
            "excluded_example_ids": excluded_example_ids,
            "adjusted_by_model": model_summary(adjusted_arrays),
            # Preserve the historical GRPO-only summary keys.
            "adjusted_correct": int(grpo_adjusted.sum()),
            "adjusted_accuracy": float(grpo_adjusted.mean()),
            "comparisons": sensitivity_results,
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("GRPO sensitivity analysis")
    print(f"  Confirmed false positives: {false_positives_by_model['GRPO']}")
    print(
        f"  Original accuracy: "
        f"{arrays['GRPO'].sum()}/{len(ids)} "
        f"= {arrays['GRPO'].mean():.4%}"
    )
    print(
        f"  Adjusted accuracy: "
        f"{grpo_adjusted.sum()}/{len(ids)} "
        f"= {grpo_adjusted.mean():.4%}"
    )
    print(
        f"  Accuracy change: "
        f"{(grpo_adjusted.mean() - arrays['GRPO'].mean()) * 100:+.2f} pp"
    )
    print()
    print(f"Samples: {len(ids)}")
    print(f"Bootstrap: {N_BOOTSTRAP} replicates, seed={SEED}")
    print()
    for label, results in (
        ("Primary analysis", original_results),
        ("Sensitivity analysis", sensitivity_results),
    ):
        print(label)
        for result in results:
            print(result["comparison"])
            print(
                f"  Accuracy: "
                f"{result['old_accuracy']:.4%} -> "
                f"{result['new_accuracy']:.4%}"
            )
            print(f"  Difference: {result['accuracy_diff_pp']:+.2f} pp")
            print(
                f"  Bootstrap 95% CI: "
                f"[{result['ci_95_low_pp']:+.2f}, "
                f"{result['ci_95_high_pp']:+.2f}] pp"
            )
            print(
                f"  Gained/lost/unchanged: "
                f"{result['gained']}/{result['lost']}/{result['unchanged']}"
            )
            print(f"  McNemar exact p: {result['mcnemar_exact_p']:.6g}")
            print(f"  Holm-adjusted p: {result['holm_adjusted_p']:.6g}")
        print()

    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
