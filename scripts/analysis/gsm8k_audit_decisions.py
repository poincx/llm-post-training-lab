"""Shared adjudication decisions for the GSM8K Rule 4 audit.

The Rule 4 audit is generated mechanically for all three model stages.  This
module records the manual adjudication of the scored-correct predictions that
triggered heuristic review flags, so the audit summary and the paired analysis
use the same decisions.
"""

from __future__ import annotations

MODEL_RUN_IDS = {
    "Base": "baseline_full",
    "SFT": "sft_lora",
    "GRPO": "grpo_gsm8k",
}
MODEL_SLUGS = {
    "Base": "base",
    "SFT": "sft",
    "GRPO": "grpo",
}

# Scored-correct predictions judged to be evaluation false positives.  These
# scores are set to zero in the complete re-inference sensitivity analysis.
CONFIRMED_FALSE_POSITIVES: dict[str, frozenset[int]] = {
    "Base": frozenset(),
    "SFT": frozenset(),
    "GRPO": frozenset({166, 666}),
}

# Manual adjudication for every scored-correct Rule 4 prediction that triggered
# a heuristic review candidate flag.  This includes both confirmed false
# positives and candidates that were reviewed and retained.
REVIEW_DECISIONS: dict[str, dict[int, dict[str, str]]] = {
    "Base": {},
    "SFT": {
        664: {
            "verdict": "not_false_positive",
            "reason": (
                "The completion solves the problem correctly and ends with 32; "
                "the degenerate_repetition flag is triggered by repeated 3s in "
                "the decimal 5.333333333333333, not by a repetitive degeneration."
            ),
        },
    },
    "GRPO": {
        166: {
            "verdict": "confirmed_false_positive",
            "reason": (
                "The completion generates a replacement car question after an "
                "instruction echo; rule 4 extracts 5 from '5 hours', which "
                "coincidentally equals the reference answer."
            ),
        },
        666: {
            "verdict": "confirmed_false_positive",
            "reason": (
                "The completion only echoes the question and repeats a symbol; "
                "rule 4 extracts 120 from the echoed question, with no solution "
                "attempt for the original problem."
            ),
        },
    },
}

REVIEW_CANDIDATE_FLAG_FIELDS = (
    "degenerate_repetition",
    "completion_contains_question_copy",
    "completion_contains_instruction_copy",
    "extracted_inside_question_copy",
)


def is_review_candidate(row: dict[str, object]) -> bool:
    """Return True for scored-correct Rule 4 rows needing manual adjudication."""
    if not bool(row["is_correct"]):
        return False
    if any(bool(row[field]) for field in REVIEW_CANDIDATE_FLAG_FIELDS):
        return True
    if row["extracted_token_location"] != "completion":
        return True
    return row["source_category"] == "question_only"
