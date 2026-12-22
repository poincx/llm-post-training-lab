"""Paired and cluster-aware inference for IFEval prompt/instruction metrics."""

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
    name: ROOT / "experiments/runs" / run_id / "eval/ifeval/evaluation.json"
    for name, run_id in RUN_IDS.items()
}
OUTPUT_PATH = ROOT / "experiments/analysis/ifeval_paired_analysis.json"

COMPARISONS = [
    ("Base", "SFT"),
    ("SFT", "GRPO"),
    ("Base", "GRPO"),
]
EQUIVALENCE_MARGINS_PP = [1.0, 2.0]
PRIMARY_EQUIVALENCE_MARGIN_PP = 2.0
METRICS = [
    {
        "key": "prompt_level_strict",
        "level": "prompt",
        "test_method": "exact_mcnemar",
    },
    {
        "key": "prompt_level_loose",
        "level": "prompt",
        "test_method": "exact_mcnemar",
    },
    {
        "key": "instruction_level_strict",
        "level": "instruction",
        "test_method": "cluster_robust_t",
    },
    {
        "key": "instruction_level_loose",
        "level": "instruction",
        "test_method": "cluster_robust_t",
    },
]


def load_samples(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)

    num_examples = int(data["num_examples"])
    samples: dict[str, dict[str, Any]] = {}
    for sample in data["samples"]:
        example_id = str(sample["example_id"])
        if example_id in samples:
            raise ValueError(f"Duplicate example_id: {example_id}")

        reference = json.loads(sample["reference"])
        instruction_ids = list(reference["instruction_id_list"])
        details = sample["details"]
        entry: dict[str, Any] = {"instruction_ids": instruction_ids}
        for metric in METRICS:
            key = metric["key"]
            if key not in details:
                raise ValueError(f"Missing IFEval detail field: {key}")
            if metric["level"] == "prompt":
                entry[key] = int(bool(details[key]))
            else:
                entry[key] = [int(bool(value)) for value in details[key]]
        samples[example_id] = entry

    if len(samples) != num_examples:
        raise ValueError(
            f"Sample count mismatch: {len(samples)} != {num_examples}"
        )
    verify_stored_metrics(data, samples)
    return samples


def metric_value(
    samples: dict[str, dict[str, Any]],
    ids: list[str],
    metric: dict[str, str],
) -> float:
    key = metric["key"]
    if metric["level"] == "prompt":
        values = [samples[example_id][key] for example_id in ids]
        return float(np.mean(values))

    correct = sum(sum(samples[example_id][key]) for example_id in ids)
    total = sum(len(samples[example_id][key]) for example_id in ids)
    return float(correct / total)


def verify_stored_metrics(
    data: dict[str, Any],
    samples: dict[str, dict[str, Any]],
) -> None:
    ids = sorted(samples)
    stored = data["metrics"]
    for metric in METRICS:
        key = metric["key"]
        expected_key = f"{key}_accuracy"
        actual = metric_value(samples, ids, metric)
        recorded = float(stored[expected_key])
        if not math.isclose(actual, recorded, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"Stored metric mismatch for {expected_key}: "
                f"{recorded} != {actual}"
            )


def validate_alignment(
    samples_by_model: dict[str, dict[str, dict[str, Any]]],
) -> list[str]:
    reference_ids = set(samples_by_model["Base"])
    for name, samples in samples_by_model.items():
        if set(samples) != reference_ids:
            raise ValueError(f"Sample IDs do not match: {name}")

    ids = sorted(reference_ids)
    for example_id in ids:
        reference_instructions = samples_by_model["Base"][example_id][
            "instruction_ids"
        ]
        lengths = {}
        for name, samples in samples_by_model.items():
            entry = samples[example_id]
            if entry["instruction_ids"] != reference_instructions:
                raise ValueError(
                    f"Instruction ID mismatch for {example_id} in {name}"
                )
            lengths[name] = len(entry["instruction_level_strict"])
            if len(entry["instruction_level_loose"]) != lengths[name]:
                raise ValueError(
                    f"Instruction array length mismatch for {example_id} in {name}"
                )

        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"Instruction count mismatch across models for {example_id}: "
                f"{lengths}"
            )
    return ids


def build_clusters(
    samples_by_model: dict[str, dict[str, dict[str, Any]]],
    ids: list[str],
    model: str,
    metric: dict[str, str],
) -> list[np.ndarray]:
    samples = samples_by_model[model]
    key = metric["key"]
    if metric["level"] == "prompt":
        return [np.asarray([samples[example_id][key]], dtype=int) for example_id in ids]
    return [
        np.asarray(samples[example_id][key], dtype=int) for example_id in ids
    ]


def apply_multiplicity(results: list[dict[str, Any]]) -> None:
    adjusted = holm_adjust([result["p_value"] for result in results])
    for result, p_adjusted in zip(results, adjusted):
        result["holm_adjusted_p"] = p_adjusted

    for margin_index in range(len(EQUIVALENCE_MARGINS_PP)):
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
    instruction_count = sum(
        len(samples_by_model["Base"][example_id]["instruction_level_strict"])
        for example_id in ids
    )

    rng = np.random.default_rng(SEED)
    margins = [value / 100.0 for value in EQUIVALENCE_MARGINS_PP]
    analyses: dict[str, Any] = {}
    all_results: list[dict[str, Any]] = []

    for metric in METRICS:
        key = metric["key"]
        scores = {
            name: metric_value(samples_by_model[name], ids, metric)
            for name in RUN_IDS
        }
        comparisons = []
        for old_name, new_name in COMPARISONS:
            old_clusters = build_clusters(
                samples_by_model, ids, old_name, metric
            )
            new_clusters = build_clusters(
                samples_by_model, ids, new_name, metric
            )
            result = analyse_paired_clusters(
                old_clusters,
                new_clusters,
                old_name=old_name,
                new_name=new_name,
                test_method=metric["test_method"],
                margins=margins,
                rng=rng,
                n_bootstrap=N_BOOTSTRAP,
            )
            comparisons.append(result)
            all_results.append(result)

        analyses[key] = {
            "metric": key,
            "level": metric["level"],
            "test_method": metric["test_method"],
            "cluster_unit": "prompt",
            "n_units": 541 if metric["level"] == "prompt" else instruction_count,
            "n_clusters": len(ids),
            "scores": scores,
            "comparisons": comparisons,
        }

    apply_multiplicity(all_results)

    output = {
        "dataset": "IFEval",
        "n_prompts": len(ids),
        "n_instructions": instruction_count,
        "bootstrap_replicates": N_BOOTSTRAP,
        "bootstrap_seed": SEED,
        "bootstrap_method": (
            "Paired percentile bootstrap resampling prompts with replacement; "
            "the same resampled prompts are used for both models. "
            "Instruction-level metrics resample whole prompt clusters."
        ),
        "equivalence_margins_pp": EQUIVALENCE_MARGINS_PP,
        "primary_equivalence_margin_pp": PRIMARY_EQUIVALENCE_MARGIN_PP,
        "multiple_comparison_correction": {
            "primary_p_values": (
                "Holm-Bonferroni within IFEval across 4 metrics x 3 pairwise "
                "comparisons = 12 tests"
            ),
            "equivalence_tost_p_values": (
                "Holm-Bonferroni within IFEval for each margin across "
                "4 metrics x 3 pairwise comparisons = 12 tests"
            ),
        },
        "provenance": {
            "script": "scripts/analysis/paired_ifeval.py",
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
        "metrics": analyses,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Prompts: {len(ids)}, instructions: {instruction_count}")
    print(f"Bootstrap: {N_BOOTSTRAP} replicates, seed={SEED}")
    for metric in METRICS:
        key = metric["key"]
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
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
