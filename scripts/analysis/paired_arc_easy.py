"""Paired inference and equivalence testing for ARC-Easy accuracy."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from llm_post_training_lab.experiment_runs import get_git_state
from llm_post_training_lab.metadata import sha256_file
from scripts.analysis.paired_stats import (
    N_BOOTSTRAP,
    SEED,
    analyse_paired_clusters,
    holm_adjust,
)

ROOT = Path(__file__).resolve().parents[2]
RUN_IDS = {
    "Base": "baseline_full",
    "SFT": "sft_lora",
    "GRPO": "grpo_gsm8k",
}
EXPERIMENTS = {
    name: ROOT / "experiments/runs" / run_id / "eval/arc_easy/evaluation.json"
    for name, run_id in RUN_IDS.items()
}
OUTPUT_PATH = ROOT / "experiments/analysis/arc_easy_paired_analysis.json"

COMPARISONS = [
    ("Base", "SFT"),
    ("SFT", "GRPO"),
    ("Base", "GRPO"),
]
EQUIVALENCE_MARGINS_PP = [1.0, 2.0]
PRIMARY_EQUIVALENCE_MARGIN_PP = 1.0
ANALYSES = {
    "accuracy": {
        "test_method": "exact_mcnemar",
        "equivalence_margins_pp": EQUIVALENCE_MARGINS_PP,
    },
    "unparsed": {
        "test_method": "exact_mcnemar",
        "equivalence_margins_pp": [],
    },
}


def load_samples(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)

    num_examples = int(data["num_examples"])
    samples: dict[str, dict[str, Any]] = {}
    for sample in data["samples"]:
        example_id = str(sample["example_id"])
        if example_id in samples:
            raise ValueError(f"Duplicate example_id: {example_id}")
        details = sample["details"]
        predicted_key = details.get("predicted_key")
        score = int(sample["score"])
        if score not in (0, 1):
            raise ValueError(f"Invalid score: {score}")
        if bool(details.get("is_correct")) != bool(score):
            raise ValueError(f"Score/is_correct mismatch for {example_id}")
        samples[example_id] = {
            "accuracy": score,
            "unparsed": int(predicted_key is None),
        }

    if len(samples) != num_examples:
        raise ValueError(
            f"Sample count mismatch: {len(samples)} != {num_examples}"
        )
    verify_stored_metrics(data, samples)
    return samples


def metric_value(
    samples: dict[str, dict[str, Any]],
    ids: list[str],
    key: str,
) -> float:
    return float(np.mean([samples[example_id][key] for example_id in ids]))


def verify_stored_metrics(
    data: dict[str, Any],
    samples: dict[str, dict[str, Any]],
) -> None:
    ids = sorted(samples)
    stored = {key: float(value) for key, value in data["metrics"].items()}
    accuracy = metric_value(samples, ids, "accuracy")
    if not math.isclose(accuracy, stored["accuracy"], rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Stored ARC-Easy accuracy does not match sample scores")
    correct = sum(samples[example_id]["accuracy"] for example_id in ids)
    unparsed = sum(samples[example_id]["unparsed"] for example_id in ids)
    expected_counts = {
        "correct": float(correct),
        "incorrect": float(len(ids) - correct),
        "unparsed": float(unparsed),
    }
    for key, expected in expected_counts.items():
        if not math.isclose(expected, stored[key], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Stored ARC-Easy {key} count does not match samples")


def validate_alignment(
    samples_by_model: dict[str, dict[str, dict[str, Any]]],
) -> list[str]:
    reference_ids = set(samples_by_model["Base"])
    for name, samples in samples_by_model.items():
        if set(samples) != reference_ids:
            raise ValueError(f"Sample IDs do not match: {name}")
    return sorted(reference_ids)


def apply_multiplicity(
    results: list[dict[str, Any]],
    equivalence_margin_count: int,
) -> None:
    adjusted = holm_adjust([result["p_value"] for result in results])
    for result, p_adjusted in zip(results, adjusted):
        result["holm_adjusted_p"] = p_adjusted

    for margin_index in range(equivalence_margin_count):
        raw = [
            result["equivalence_tests"][margin_index]["tost_p"]
            for result in results
        ]
        adjusted_tost = holm_adjust(raw)
        for result, p_adjusted in zip(results, adjusted_tost):
            result["equivalence_tests"][margin_index][
                "holm_adjusted_tost_p"
            ] = p_adjusted


def main() -> None:
    samples_by_model = {
        name: load_samples(path) for name, path in EXPERIMENTS.items()
    }
    ids = validate_alignment(samples_by_model)
    rng = np.random.default_rng(SEED)

    analyses: dict[str, Any] = {}
    for key, config in ANALYSES.items():
        scores = {
            name: metric_value(samples_by_model[name], ids, key)
            for name in RUN_IDS
        }
        margins = [value / 100.0 for value in config["equivalence_margins_pp"]]
        comparisons = []
        for old_name, new_name in COMPARISONS:
            old_clusters = [
                np.asarray([samples_by_model[old_name][example_id][key]], dtype=int)
                for example_id in ids
            ]
            new_clusters = [
                np.asarray([samples_by_model[new_name][example_id][key]], dtype=int)
                for example_id in ids
            ]
            comparisons.append(
                analyse_paired_clusters(
                    old_clusters,
                    new_clusters,
                    old_name=old_name,
                    new_name=new_name,
                    test_method=config["test_method"],
                    margins=margins,
                    rng=rng,
                    n_bootstrap=N_BOOTSTRAP,
                )
            )
        apply_multiplicity(comparisons, len(margins))
        analyses[key] = {
            "metric": key,
            "test_method": config["test_method"],
            "cluster_unit": "example",
            "n_units": len(ids),
            "n_clusters": len(ids),
            "scores": scores,
            "comparisons": comparisons,
        }

    output = {
        "dataset": "ARC-Easy",
        "n_samples": len(ids),
        "bootstrap_replicates": N_BOOTSTRAP,
        "bootstrap_seed": SEED,
        "bootstrap_method": (
            "Paired percentile bootstrap resampling examples with replacement; "
            "the same resampled examples are used for both models."
        ),
        "equivalence_margins_pp": EQUIVALENCE_MARGINS_PP,
        "primary_equivalence_margin_pp": PRIMARY_EQUIVALENCE_MARGIN_PP,
        "multiple_comparison_correction": {
            "primary_p_values": (
                "Holm-Bonferroni within ARC-Easy accuracy across 3 pairwise "
                "comparisons"
            ),
            "unparsed_secondary_p_values": (
                "Holm-Bonferroni within ARC-Easy unparsed rate across 3 "
                "pairwise comparisons"
            ),
            "equivalence_tost_p_values": (
                "Holm-Bonferroni within ARC-Easy accuracy for each margin "
                "across 3 pairwise comparisons"
            ),
        },
        "provenance": {
            "script": "scripts/analysis/paired_arc_easy.py",
            "git": get_git_state(ROOT),
            "inputs": {
                name: {
                    "run_id": RUN_IDS[name],
                    "path": path.relative_to(ROOT).as_posix(),
                    "sha256": sha256_file(path),
                }
                for name, path in EXPERIMENTS.items()
            },
        },
        "analyses": analyses,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Examples: {len(ids)}")
    print(f"Bootstrap: {N_BOOTSTRAP} replicates, seed={SEED}")
    for key in ANALYSES:
        print()
        print(key)
        for result in analyses[key]["comparisons"]:
            print(
                f"  {result['comparison']}: "
                f"{result['old_value']:.4%} -> {result['new_value']:.4%} "
                f"({result['diff_pp']:+.2f} pp), "
                f"95% CI [{result['ci_95_low_pp']:+.2f}, "
                f"{result['ci_95_high_pp']:+.2f}] pp, "
                f"p={result['p_value']:.6g}, "
                f"Holm p={result['holm_adjusted_p']:.6g}"
            )
            for eq in result["equivalence_tests"]:
                print(
                    f"    equivalence +/-{eq['margin_pp']:.0f} pp: "
                    f"TOST p={eq['tost_p']:.6g}, "
                    f"Holm p={eq['holm_adjusted_tost_p']:.6g}, "
                    f"equivalent={eq['equivalent']}"
                )
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
