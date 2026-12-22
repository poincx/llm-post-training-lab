from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from llm_post_training_lab.experiment_runs import get_git_state
from llm_post_training_lab.metadata import sha256_file

ROOT = Path(__file__).resolve().parents[2]
RUN_IDS = {
    "Base": "baseline_full",
    "SFT": "sft_lora",
    "GRPO": "grpo_gsm8k",
}
EXPERIMENTS = {
    name: ROOT / "experiments/runs" / run_id / "eval/gsm8k/evaluation.json"
    for name, run_id in RUN_IDS.items()
}

N_BOOTSTRAP = 10_000
SEED = 42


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


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running_max = 0.0

    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max

    return adjusted.tolist()


def main() -> None:
    scores = {name: load_scores(path) for name, path in EXPERIMENTS.items()}

    # Verify identical sample IDs.
    reference_ids = set(scores["Base"])
    for name, values in scores.items():
        if set(values) != reference_ids:
            raise ValueError(f"Sample IDs do not match: {name}")

    ids = sorted(reference_ids)
    arrays = {
        name: np.array([values[i] for i in ids], dtype=np.int8)
        for name, values in scores.items()
    }
    # Sensitivity analysis: exclude two confirmed GRPO false positives.
    audited_false_positives = [166, 666]

    grpo_adjusted = arrays["GRPO"].copy()

    id_to_position = {example_id: i for i, example_id in enumerate(ids)}

    for example_id in audited_false_positives:
        if example_id not in id_to_position:
            raise ValueError(f"Missing audited example ID: {example_id}")
        grpo_adjusted[id_to_position[example_id]] = 0

    print("GRPO sensitivity analysis")
    print(f"  Excluded false positives: {audited_false_positives}")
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

    rng = np.random.default_rng(SEED)
    comparisons = [
        ("Base", "SFT"),
        ("SFT", "GRPO"),
        ("Base", "GRPO"),
    ]

    results = []
    raw_p_values = []

    for old_name, new_name in comparisons:
        old = arrays[old_name]
        new = arrays[new_name]

        gained = int(np.sum((old == 0) & (new == 1)))
        lost = int(np.sum((old == 1) & (new == 0)))
        unchanged = len(ids) - gained - lost

        p_value = binomtest(
            min(gained, lost),
            n=gained + lost,
            p=0.5,
            alternative="two-sided",
        ).pvalue

        observed_diff = float(np.mean(new - old))

        # Paired bootstrap: resample the same example indices.
        bootstrap_diffs = np.empty(N_BOOTSTRAP)
        for i in range(N_BOOTSTRAP):
            indices = rng.integers(0, len(ids), size=len(ids))
            bootstrap_diffs[i] = np.mean(new[indices] - old[indices])

        ci_low, ci_high = np.percentile(bootstrap_diffs, [2.5, 97.5])

        raw_p_values.append(float(p_value))
        results.append(
            {
                "comparison": f"{new_name} vs {old_name}",
                "old_accuracy": float(np.mean(old)),
                "new_accuracy": float(np.mean(new)),
                "accuracy_diff": observed_diff,
                "accuracy_diff_pp": observed_diff * 100,
                "ci_95_low": float(ci_low),
                "ci_95_high": float(ci_high),
                "ci_95_low_pp": float(ci_low * 100),
                "ci_95_high_pp": float(ci_high * 100),
                "gained": gained,
                "lost": lost,
                "unchanged": unchanged,
                "mcnemar_exact_p": float(p_value),
            }
        )

    adjusted = holm_adjust(raw_p_values)
    for result, p_adjusted in zip(results, adjusted):
        result["holm_adjusted_p"] = p_adjusted

    output = {
        "dataset": "GSM8K test",
        "n_samples": len(ids),
        "bootstrap_replicates": N_BOOTSTRAP,
        "bootstrap_seed": SEED,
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
        },
        "comparisons": results,
    }
    sensitivity_results = []

    for other_name in ("Base", "SFT"):
        other = arrays[other_name]
        diff = grpo_adjusted - other

        sensitivity_results.append(
            {
                "comparison": f"GRPO_adjusted vs {other_name}",
                "grpo_adjusted_accuracy": float(grpo_adjusted.mean()),
                "other_accuracy": float(other.mean()),
                "accuracy_diff_pp": float(diff.mean() * 100),
            }
        )

    output["sensitivity_analysis"] = {
        "method": "Set two audited GRPO false-positive scores to zero",
        "excluded_example_ids": audited_false_positives,
        "adjusted_correct": int(grpo_adjusted.sum()),
        "adjusted_accuracy": float(grpo_adjusted.mean()),
        "comparisons": sensitivity_results,
    }

    output_path = ROOT / "experiments/analysis/gsm8k_paired_analysis.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Samples: {len(ids)}")
    print(f"Bootstrap: {N_BOOTSTRAP} replicates, seed={SEED}")
    print()

    for result in results:
        print(result["comparison"])
        print(
            f"  Accuracy: {result['old_accuracy']:.4%} -> {result['new_accuracy']:.4%}"
        )
        print(f"  Difference: {result['accuracy_diff_pp']:+.2f} pp")
        print(
            f"  Bootstrap 95% CI: "
            f"[{result['ci_95_low_pp']:+.2f}, "
            f"{result['ci_95_high_pp']:+.2f}] pp"
        )
        print(
            f"  Gained/lost/unchanged: "
            f"{result['gained']}/"
            f"{result['lost']}/"
            f"{result['unchanged']}"
        )
        print(f"  McNemar exact p: {result['mcnemar_exact_p']:.6g}")
        print(f"  Holm-adjusted p: {result['holm_adjusted_p']:.6g}")
        print()

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
