"""Audit the GSM8K predictions whose answer came from extraction rule 4.

Rule 4 is the fallback in ``extract_gsm8k_answer``: "take the last number in
the text".  For each such prediction this script reports whether the extracted
number also occurs in the original question and/or in the model completion.

Prompt echo handling
--------------------
The stored ``prediction`` is the newly generated text, but the model sometimes
copies part of the prompt.  A prompt fragment at the very beginning of the
prediction is stripped before the number search, so numbers that only exist in
the copied prompt are not mistaken for model output.

The prompt built by ``scripts/eval/infer_gsm8k.py`` is::

    Solve the following math problem. Show your reasoning and put your final
    answer after ####.

    Question: {question}

The script strips the longest of these prefixes that matches:

* the full user message (instruction + question),
* the instruction plus ``Question: `` label, followed by any echoed question
  prefix,
* the instruction alone,
* the question alone,
* the ``Question: `` label, followed by any echoed question prefix.

A verbatim question copy that appears *inside* the completion is kept (it is
generated text), but is reported via ``completion_contains_question_copy`` and
``extracted_inside_question_copy``.

Number matching
---------------
Numbers are compared as normalized numeric tokens, not as substrings.  For
example ``$120`` matches ``120``, ``1,200`` matches ``1200``, but ``120`` does
not match ``1200``.
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from llm_post_training_lab.evaluation.gsm8k import (
    _CORE,
    _NUM,
    _clean,
    _last_boxed,
)
from scripts.analysis.gsm8k_audit_decisions import (
    CONFIRMED_FALSE_POSITIVES,
    MODEL_RUN_IDS,
    MODEL_SLUGS,
    REVIEW_DECISIONS,
    is_review_candidate,
)

INSTRUCTION = (
    "Solve the following math problem. Show your reasoning and put your final "
    "answer after ####."
)
QUESTION_LABEL = "Question: "

NUMBER_RE = re.compile(rf"(?<![\w.,])[-−]?\$?(?:{_CORE})")


def is_rule4(text: str) -> bool:
    """Return True when ``extract_gsm8k_answer`` would reach rule 4."""
    if re.findall(
        rf"^[ \t]*####[ \t]*({_NUM})[ \t]*\.?[ \t]*$",
        text,
        re.MULTILINE,
    ):
        return False
    if _last_boxed(text) is not None:
        return False
    return not re.findall(
        rf"(?:final answer|answer)(?:\s+is)?\s*[:=]?\s*\**\s*({_NUM})",
        text,
        re.IGNORECASE,
    )


def numeric_tokens(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, normalized_value)`` for each number in ``text``."""
    tokens = []
    for match in NUMBER_RE.finditer(text):
        value = _clean(match.group(0))
        if value is not None:
            tokens.append((match.start(), match.end(), value))
    return tokens


def _lcp_length(left: str, right: str) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def split_prediction(prediction: str, question: str) -> tuple[int, str]:
    """Return ``(completion_start, prompt_echo_kind)``.

    ``prediction[completion_start:]`` is treated as model completion.
    """
    leading_whitespace = len(prediction) - len(prediction.lstrip())
    text = prediction.lstrip()

    full_user_message = f"{INSTRUCTION}\n\n{QUESTION_LABEL}{question}"
    if text.startswith(full_user_message):
        return leading_whitespace + len(full_user_message), "full_prompt_echo"

    instruction_and_label = f"{INSTRUCTION}\n\n{QUESTION_LABEL}"
    if text.startswith(instruction_and_label):
        rest = text[len(instruction_and_label) :]
        echoed = _lcp_length(rest, question)
        return (
            leading_whitespace + len(instruction_and_label) + echoed,
            "instruction_and_question_label_echo",
        )

    if text.startswith(INSTRUCTION):
        return leading_whitespace + len(INSTRUCTION), "instruction_echo"

    if text.startswith(question):
        return leading_whitespace + len(question), "question_echo"

    if text.startswith(QUESTION_LABEL):
        rest = text[len(QUESTION_LABEL) :]
        echoed = _lcp_length(rest, question)
        return (
            leading_whitespace + len(QUESTION_LABEL) + echoed,
            "question_label_echo",
        )

    return leading_whitespace, "none"


def snippet(text: str, start: int, end: int, radius: int = 30) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    context = re.sub(r"\s+", " ", text[left:right]).strip()
    return context


def max_same_char_run(text: str) -> int:
    best = 1
    current = 1
    for index in range(1, len(text)):
        if text[index] == text[index - 1]:
            current += 1
            best = max(best, current)
        else:
            current = 1
    return best


def symbol_ratio(text: str) -> float:
    if not text:
        return 0.0
    symbols = sum(1 for char in text if not char.isalnum() and not char.isspace())
    return symbols / len(text)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def audit_sample(
    record: dict[str, Any],
    evaluation_sample: dict[str, Any],
) -> dict[str, Any] | None:
    prediction = record["prediction"]
    question = record["question"]

    if not is_rule4(prediction):
        return None

    prediction_tokens = numeric_tokens(prediction)
    if not prediction_tokens:
        # Rule 4 was reached but found no number; excluded from the 903.
        return None

    extracted_start, extracted_end, extracted_value = prediction_tokens[-1]

    completion_start, prompt_echo_kind = split_prediction(prediction, question)
    completion = prediction[completion_start:]

    question_tokens = numeric_tokens(question)
    completion_tokens = numeric_tokens(completion)

    question_values = {value for _, _, value in question_tokens}
    completion_values = {value for _, _, value in completion_tokens}

    in_question = extracted_value in question_values
    in_completion = extracted_value in completion_values

    if in_question and in_completion:
        category = "both"
    elif in_question:
        category = "question_only"
    elif in_completion:
        category = "completion_only"
    else:
        category = "neither"

    if extracted_end <= completion_start:
        extracted_location = "prompt_echo"
    elif extracted_start >= completion_start:
        extracted_location = "completion"
    else:
        extracted_location = "boundary"

    question_occurrences = [
        (start, end) for start, end, value in question_tokens if value == extracted_value
    ]
    completion_occurrences = [
        (start, end)
        for start, end, value in completion_tokens
        if value == extracted_value
    ]

    inside_question_copy = False
    copy_position = completion.find(question)
    while copy_position != -1:
        copy_end = copy_position + len(question)
        relative_start = extracted_start - completion_start
        if copy_position <= relative_start < copy_end:
            inside_question_copy = True
            break
        copy_position = completion.find(question, copy_position + 1)

    q_context = (
        snippet(question, question_occurrences[0][0], question_occurrences[0][1])
        if question_occurrences
        else ""
    )
    c_context = (
        snippet(completion, completion_occurrences[0][0], completion_occurrences[0][1])
        if completion_occurrences
        else ""
    )

    completion_max_run = max_same_char_run(completion)
    completion_symbol_ratio = symbol_ratio(completion)
    repetition_flag = completion_max_run >= 10 or completion_symbol_ratio >= 0.4

    return {
        "example_id": record["index"],
        "prediction_extracted": extracted_value,
        "in_question": in_question,
        "in_completion": in_completion,
        "source_category": category,
        "source_category_zh": {
            "question_only": "仅题干",
            "completion_only": "仅模型回答",
            "both": "题干和回答均出现",
            "neither": "均未出现",
        }[category],
        "extracted_token_location": extracted_location,
        "prompt_echo_kind": prompt_echo_kind,
        "prompt_echo_chars": completion_start,
        "completion_contains_question_copy": question in completion,
        "completion_contains_instruction_copy": INSTRUCTION in completion,
        "extracted_inside_question_copy": inside_question_copy,
        "degenerate_repetition": repetition_flag,
        "completion_max_char_run": completion_max_run,
        "completion_symbol_ratio": round(completion_symbol_ratio, 3),
        "question_occurrences": len(question_occurrences),
        "completion_occurrences": len(completion_occurrences),
        "question_context": q_context,
        "completion_context": c_context,
        "score": evaluation_sample["score"],
        "is_correct": evaluation_sample["score"] == 1.0,
        "completion_length": len(completion),
        "question": question,
        "completion": completion,
        "prediction": prediction,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "model",
        "run_id",
        "example_id",
        "prediction_extracted",
        "in_question",
        "in_completion",
        "source_category",
        "source_category_zh",
        "extracted_token_location",
        "prompt_echo_kind",
        "prompt_echo_chars",
        "completion_contains_question_copy",
        "completion_contains_instruction_copy",
        "extracted_inside_question_copy",
        "degenerate_repetition",
        "completion_max_char_run",
        "completion_symbol_ratio",
        "question_occurrences",
        "completion_occurrences",
        "question_context",
        "completion_context",
        "score",
        "is_correct",
        "completion_length",
        "question",
        "completion",
        "prediction",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def audit_model_runs(
    records: list[dict[str, Any]],
    evaluation_samples: dict[str, dict[str, Any]],
    *,
    model: str,
    run_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit Rule 4 predictions for one model with dynamic no-number tracking."""
    rows: list[dict[str, Any]] = []
    rule4_reached = 0
    rule4_no_number_ids: list[int] = []

    for record in records:
        example_id = int(record["index"])
        sample = evaluation_samples.get(str(example_id))
        if sample is None:
            raise ValueError(f"Missing evaluation sample for example_id {example_id}")
        if not is_rule4(record["prediction"]):
            continue
        rule4_reached += 1
        audited = audit_sample(record, sample)
        if audited is None:
            rule4_no_number_ids.append(example_id)
            continue
        audited["model"] = model
        audited["run_id"] = run_id
        rows.append(audited)

    stats = {
        "model": model,
        "run_id": run_id,
        "rule4_reached": rule4_reached,
        "rule4_no_number_ids": rule4_no_number_ids,
        "audited_samples": len(rows),
    }
    return rows, stats


def build_summary(
    rows: list[dict[str, Any]],
    stats: dict[str, Any] | None = None,
    *,
    model: str | None = None,
) -> str:
    def compact_ids(selected: list[dict[str, Any]]) -> str:
        return ", ".join(str(row["example_id"]) for row in selected)

    def compact_no_number_ids(ids: list[int]) -> str:
        return ", ".join(str(item) for item in ids)

    total = len(rows)
    locations = Counter(row["extracted_token_location"] for row in rows)
    echo_kinds = Counter(row["prompt_echo_kind"] for row in rows)

    correct_rows = [row for row in rows if row["is_correct"]]
    correct_categories = Counter(row["source_category"] for row in correct_rows)
    inside_copy = [row for row in rows if row["extracted_inside_question_copy"]]
    inside_copy_correct = sum(1 for row in inside_copy if row["is_correct"])

    prompt_echo_location = locations.get("prompt_echo", 0)
    completion_location = locations.get("completion", 0)
    correct_question_only = correct_categories.get("question_only", 0)
    correct_completion_only = correct_categories.get("completion_only", 0)
    correct_both = correct_categories.get("both", 0)

    if stats is None:
        stats = {
            "rule4_reached": total,
            "rule4_no_number_ids": [],
        }
    no_number_ids = list(stats["rule4_no_number_ids"])
    if no_number_ids:
        no_number_sentence = (
            f"{len(no_number_ids)} additional "
            f"{'prediction' if len(no_number_ids) == 1 else 'predictions'} "
            "reached rule 4 but contained no number "
            f"(example_id {compact_no_number_ids(no_number_ids)}) and "
            f"{'is' if len(no_number_ids) == 1 else 'are'} excluded."
        )
    else:
        no_number_sentence = (
            "No additional prediction reached rule 4 without a number."
        )

    prompt_echo_sentence = (
        f"{prompt_echo_location} predictions took the number from the leading "
        f"prompt echo; {correct_question_only} of them are scored correct"
    )
    echoed_correct = [
        row
        for row in correct_rows
        if row["extracted_token_location"] == "prompt_echo"
    ]
    if echoed_correct:
        prompt_echo_sentence += f" (example_id {compact_ids(echoed_correct)})"
    prompt_echo_sentence += "."

    title = "# GSM8K Rule 4 Audit"
    if model:
        title += f" — {model}"

    lines = [
        title,
        "",
        (
            f"Rule 4 reached: **{stats['rule4_reached']}** predictions; "
            f"audited samples with a number: **{total}**."
        ),
        no_number_sentence,
        "",
        "## Key findings",
        "",
        f"- {prompt_echo_sentence}",
        (
            f"- {completion_location} predictions took the number from the "
            "model completion."
        ),
    ]
    if inside_copy:
        copy_sentence = (
            f"- {len(inside_copy)} "
            f"{'prediction' if len(inside_copy) == 1 else 'predictions'} "
            "took the number from a verbatim question copy inside the "
            f"completion (example_id {compact_ids(inside_copy)}); "
            f"{inside_copy_correct} are scored correct."
        )
    else:
        copy_sentence = (
            "- No prediction took the number from a verbatim question copy "
            "inside the completion."
        )
    lines += [
        copy_sentence,
        (
            f"- Of the {len(correct_rows)} correct predictions, "
            f"{correct_completion_only} are completion_only, "
            f"{correct_both} are both, and "
            f"{correct_question_only} is question_only."
        ),
        "",
        "## Source category",
        "",
        "| Category | Samples | Correct | Incorrect |",
        "|---|---:|---:|---:|",
    ]
    for category in ("question_only", "completion_only", "both", "neither"):
        selected = [row for row in rows if row["source_category"] == category]
        if not selected and category == "neither":
            continue
        correct = sum(1 for row in selected if row["is_correct"])
        lines.append(
            f"| {category} | {len(selected)} | {correct} | {len(selected) - correct} |"
        )

    lines += [
        "",
        "## Extracted token location",
        "",
        "| Location | Samples |",
        "|---|---:|",
    ]
    for location, count in locations.most_common():
        lines.append(f"| {location} | {count} |")

    lines += [
        "",
        "## Prompt echo split",
        "",
        "| Kind | Samples |",
        "|---|---:|",
    ]
    for kind, count in echo_kinds.most_common():
        lines.append(f"| {kind} | {count} |")

    flagged = [row for row in rows if row["degenerate_repetition"]]
    question_only = [row for row in rows if row["source_category"] == "question_only"]
    question_copy = [row for row in rows if row["completion_contains_question_copy"]]
    instruction_copy = [
        row for row in rows if row["completion_contains_instruction_copy"]
    ]

    def flag_line(label: str, selected: list[dict[str, Any]]) -> str:
        suffix = f" ({compact_ids(selected)})" if selected else ""
        return f"- {label}: **{len(selected)}**{suffix}"

    lines += [
        "",
        "## Flags",
        "",
        flag_line("Degenerate repetition", flagged),
        flag_line(
            "Completion contains a verbatim question copy",
            question_copy,
        ),
        flag_line("Completion contains the instruction copy", instruction_copy),
        "",
        "## question_only samples",
        "",
        "| example_id | value | prompt echo | correct |",
        "|---|---|---|---|",
    ]
    for row in question_only:
        lines.append(
            f"| {row['example_id']} | {row['prediction_extracted']} | "
            f"{row['prompt_echo_kind']} | {row['is_correct']} |"
        )

    lines += [
        "",
        "## Method",
        "",
        (
            "- A prediction is included when `extract_gsm8k_answer` reaches "
            "rule 4 and finds a number."
        ),
        (
            "- Leading prompt echo is stripped before searching the completion. "
            "Only exact prompt prefixes are stripped; a paraphrased or "
            "fabricated question is treated as completion."
        ),
        (
            "- Numbers are compared as normalized numeric tokens, not "
            "substrings. Matching is lexical, not semantic: `1/2` is not "
            "treated as `0.5`."
        ),
        (
            "- `question_only`: the value occurs in the question but not in the "
            "completion."
        ),
        (
            "- `completion_only`: the value occurs in the completion but not in "
            "the question."
        ),
        (
            "- `both`: the value occurs in both. This does not imply that the "
            "model used the question occurrence; `extracted_token_location` "
            "records where the actual extracted token was."
        ),
        "",
    ]
    return "\n".join(lines)


def build_cross_model_summary(
    results: dict[str, dict[str, Any]],
) -> str:
    """Build the committed cross-model Rule 4 audit report."""
    lines = [
        "# GSM8K Rule 4 Cross-Model Audit",
        "",
        (
            "This report applies the same Rule 4 audit logic to Base, SFT, and "
            "GRPO predictions. Rule 4 is the fallback numeric extractor used "
            "when `####`, `\\boxed{}`, and explicit final-answer phrases are "
            "absent."
        ),
        "",
        "## Overview",
        "",
        (
            "| Model | Rule 4 reached | Rule 4 no number | Audited | Audited correct "
            "| Audited incorrect | Extracted from prompt echo | question_only "
            "| completion_only | both | Degenerate flag | Question copy | Instruction copy "
            "| Flagged correct candidates | Confirmed false positives |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for model in ("Base", "SFT", "GRPO"):
        entry = results[model]
        rows = entry["rows"]
        stats = entry["stats"]
        correct = [row for row in rows if row["is_correct"]]
        locations = Counter(row["extracted_token_location"] for row in rows)
        categories = Counter(row["source_category"] for row in rows)
        flagged_correct = [row for row in rows if is_review_candidate(row)]
        confirmed = sorted(CONFIRMED_FALSE_POSITIVES[model])
        lines.append(
            f"| {model} | {stats['rule4_reached']} | "
            f"{len(stats['rule4_no_number_ids'])} | {len(rows)} | "
            f"{len(correct)} | {len(rows) - len(correct)} | "
            f"{locations.get('prompt_echo', 0)} | {categories.get('question_only', 0)} | "
            f"{categories.get('completion_only', 0)} | {categories.get('both', 0)} | "
            f"{sum(1 for row in rows if row['degenerate_repetition'])} | "
            f"{sum(1 for row in rows if row['completion_contains_question_copy'])} | "
            f"{sum(1 for row in rows if row['completion_contains_instruction_copy'])} | "
            f"{len(flagged_correct)} | {len(confirmed)} |"
        )

    lines += [
        "",
        "Rule 4 no-number exclusions:",
        "",
    ]
    for model in ("Base", "SFT", "GRPO"):
        stats = results[model]["stats"]
        ids = stats["rule4_no_number_ids"]
        rendered = ", ".join(str(item) for item in ids) if ids else "none"
        lines.append(
            f"- **{model}**: {rendered} (run `{stats['run_id']}`)"
        )

    lines += [
        "",
        "## Scored-correct audit candidates and adjudication",
        "",
        (
            "A scored-correct Rule 4 row is a review candidate when it has a "
            "degenerate-repetition flag, contains a question/instruction copy, "
            "is extracted from a prompt echo or copied question, or is "
            "`question_only`. Candidates were reviewed with the same standard "
            "used for the original GRPO failure analysis."
        ),
        "",
        "| Model | example_id | extracted | source category | echo kind | degenerate | question copy | instruction copy | verdict | evidence |",
        "|---|---:|---:|---|---|---|---|---|---|---|",
    ]
    for model in ("Base", "SFT", "GRPO"):
        rows = results[model]["rows"]
        candidates = sorted(
            [row for row in rows if is_review_candidate(row)],
            key=lambda row: int(row["example_id"]),
        )
        for row in candidates:
            example_id = int(row["example_id"])
            decision = REVIEW_DECISIONS[model].get(example_id)
            if decision is None:
                raise ValueError(
                    f"Missing review decision for {model} example {example_id}"
                )
            lines.append(
                f"| {model} | {example_id} | {row['prediction_extracted']} | "
                f"{row['source_category']} | {row['prompt_echo_kind']} | "
                f"{row['degenerate_repetition']} | "
                f"{row['completion_contains_question_copy']} | "
                f"{row['completion_contains_instruction_copy']} | "
                f"{decision['verdict']} | {decision['reason']} |"
            )

    lines += [
        "",
        "## Confirmed false positives used in sensitivity re-inference",
        "",
        (
            f"- Base: {sorted(CONFIRMED_FALSE_POSITIVES['Base']) or 'none'}; "
            f"SFT: {sorted(CONFIRMED_FALSE_POSITIVES['SFT']) or 'none'}; "
            f"GRPO: {sorted(CONFIRMED_FALSE_POSITIVES['GRPO'])}."
        ),
        (
            "- Only confirmed false positives are set to zero in the complete "
            "re-inference sensitivity analysis in "
            "`experiments/analysis/gsm8k_paired_analysis.json`."
        ),
        (
            "- Rule 4 no-number predictions are already scored incorrect by "
            "the evaluation; they are excluded from audit detail only."
        ),
        "",
        "## Method",
        "",
        (
            "- Audit logic is shared across models by "
            "`scripts/analysis/audit_gsm8k_rule4.py`: a prediction is included "
            "when `extract_gsm8k_answer` reaches rule 4 and finds a number."
        ),
        (
            "- Leading exact prompt echoes are stripped before completing "
            "numeric token matching; numbers are normalized numeric tokens, "
            "not semantic or substring matches."
        ),
        (
            "- The archived Base prompt differs from the ChatML prompt used "
            "by SFT and GRPO, as documented in the evaluation protocol; this "
            "audit compares outputs under each model's actual archived "
            "protocol."
        ),
        (
            "- Heuristic flags identify review candidates, not confirmed false "
            "positives by themselves; adjudication is recorded in "
            "`scripts/analysis/gsm8k_audit_decisions.py`."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["Base", "SFT", "GRPO"],
        default=["Base", "SFT", "GRPO"],
        help="Model stages to audit (default: all three).",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Prediction JSONL override (requires exactly one --models entry).",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=None,
        help="Evaluation JSON override (requires exactly one --models entry).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/analysis"),
        help="Directory for audit data artifacts (CSV and JSONL).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/analysis"),
        help="Directory for the Markdown audit summary reports.",
    )
    args = parser.parse_args()

    if (args.predictions is not None or args.evaluation is not None) and (
        len(args.models) != 1
    ):
        parser.error("--predictions/--evaluation require exactly one --models entry")

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / args.output_dir
    report_dir = project_root / args.report_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    for model in args.models:
        run_id = MODEL_RUN_IDS[model]
        predictions_path = (
            project_root / args.predictions
            if args.predictions is not None
            else project_root
            / "experiments/runs"
            / run_id
            / "eval/gsm8k/predictions.jsonl"
        )
        evaluation_path = (
            project_root / args.evaluation
            if args.evaluation is not None
            else project_root
            / "experiments/runs"
            / run_id
            / "eval/gsm8k/evaluation.json"
        )
        records = read_jsonl(predictions_path)
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        evaluation_samples = {
            str(sample["example_id"]): sample for sample in evaluation["samples"]
        }
        rows, stats = audit_model_runs(
            records,
            evaluation_samples,
            model=model,
            run_id=run_id,
        )
        results[model] = {
            "rows": rows,
            "stats": stats,
            "predictions_path": predictions_path,
            "evaluation_path": evaluation_path,
        }

        slug = MODEL_SLUGS[model]
        write_csv(output_dir / f"gsm8k_rule4_audit_{slug}.csv", rows)
        write_jsonl(output_dir / f"gsm8k_rule4_audit_{slug}.jsonl", rows)
        if model == "GRPO":
            # Preserve the historical GRPO audit paths used by existing reports.
            write_csv(output_dir / "gsm8k_rule4_audit.csv", rows)
            write_jsonl(output_dir / "gsm8k_rule4_audit.jsonl", rows)
            summary_path = report_dir / "gsm8k_rule4_audit_summary.md"
        else:
            summary_path = report_dir / f"gsm8k_rule4_audit_{slug}_summary.md"
        summary_path.write_text(
            build_summary(rows, stats, model=model) + "\n",
            encoding="utf-8",
        )
        print(
            f"{model}: rule4_reached={stats['rule4_reached']}, "
            f"audited={stats['audited_samples']}, "
            f"no_number={len(stats['rule4_no_number_ids'])}"
        )
        print(f"  CSV: {output_dir / f'gsm8k_rule4_audit_{slug}.csv'}")
        print(f"  Report: {summary_path}")

    if len(results) > 1:
        cross_model_path = report_dir / "gsm8k_rule4_cross_model_audit.md"
        cross_model_path.write_text(
            build_cross_model_summary(results) + "\n",
            encoding="utf-8",
        )
        print(f"Cross-model report: {cross_model_path}")


if __name__ == "__main__":
    main()
