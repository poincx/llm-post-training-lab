"""Prepare a source-balanced SFT subset of tulu-3-sft-mixture for Qwen3-0.6B-Base.

Pipeline (per source):
    select source -> clean/validate messages -> dedup -> token-length filter
    -> sample N with seed -> split train/validation

Usage:
    # Step 0: look at the real `source` values first
    python -m scripts.prepare.tulu3 --list-sources

    # Step 1: build the dataset
    python -m scripts.prepare.tulu3

Outputs:
    data/tulu3/train.jsonl
    data/tulu3/validation.jsonl
    data/tulu3/metadata.json
"""

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_from_disk
from transformers import AutoTokenizer

# Display name -> real value of the `source` column.
# NOTE: these real values are best-effort guesses. Run `--list-sources` and fix
# any entry that does not exist; the script fails loudly on a missing one.
SOURCES = {
    "Aya": "ai2-adapt-dev/tulu_v3.9_aya_100k",
    "FLAN": "ai2-adapt-dev/flan_v2_converted",
    "WildChat": "ai2-adapt-dev/tulu_v3.9_wildchat_100k",
    "WildGuardMix": "ai2-adapt-dev/tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k",
    "PersonaHub IFData": "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980",
    "Coconot": "ai2-adapt-dev/coconot_converted",
    "SciRIFF": "ai2-adapt-dev/tulu_v3.9_sciriff_10k",
    "No Robots": "ai2-adapt-dev/no_robots_converted",
    "OASST1": "ai2-adapt-dev/oasst1_converted",
    "TableGPT": "ai2-adapt-dev/tulu_v3.9_table_gpt_5k",
}

VALID_ROLES = {"system", "user", "assistant"}


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def check_messages(messages):
    """Return None if valid, else a short reason string."""
    if not isinstance(messages, list) or len(messages) < 2:
        return "too_few_messages"

    for m in messages:
        if not isinstance(m, dict):
            return "bad_message_type"
        if m.get("role") not in VALID_ROLES:
            return "bad_role"
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            return "empty_content"

    # optional leading system message, then strict user/assistant alternation
    body = messages[1:] if messages[0]["role"] == "system" else messages
    if not body or body[0]["role"] != "user":
        return "must_start_with_user"
    for i, m in enumerate(body):
        expected = "user" if i % 2 == 0 else "assistant"
        if m["role"] != expected:
            return "not_alternating"
    if body[-1]["role"] != "assistant":
        return "must_end_with_assistant"
    return None


def clean_and_dedup(subset):
    """Return (kept_indices, drop_reason_counter)."""
    kept, drops = [], Counter()
    seen_ids, seen_prompts = set(), set()

    for i, ex in enumerate(subset):
        reason = check_messages(ex["messages"])
        if reason:
            drops[reason] += 1
            continue

        ex_id = ex["id"]
        if ex_id in seen_ids:
            drops["duplicate_id"] += 1
            continue

        first_user = next(m["content"] for m in ex["messages"] if m["role"] == "user")
        h = hashlib.md5(first_user.strip().encode("utf-8")).hexdigest()
        if h in seen_prompts:
            drops["duplicate_prompt"] += 1
            continue

        seen_ids.add(ex_id)
        seen_prompts.add(h)
        kept.append(i)
    return kept, drops


# --------------------------------------------------------------------------- #
# Token length (ChatML, as used by Qwen3)
# --------------------------------------------------------------------------- #
# manually construct ChatML
# def to_chatml(messages):
#     return "".join(
#         f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
#     )


def add_token_lengths(subset, tokenizer, num_proc):
    def fn(batch):
        # texts = [to_chatml(msgs) for msgs in batch["messages"]]
        texts = [
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            for messages in batch["messages"]
        ]
        enc = tokenizer(texts, add_special_tokens=False)
        return {"n_tokens": [len(ids) for ids in enc["input_ids"]]}

    return subset.map(
        fn, batched=True, batch_size=1000, num_proc=num_proc, desc="tokenizing"
    )


def length_stats(lengths):
    if not lengths:
        return {"median": None, "p95": None, "max": None}
    s = sorted(lengths)
    return {
        "median": statistics.median(s),
        "p95": s[min(len(s) - 1, int(len(s) * 0.95))],
        "max": s[-1],
    }


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n")


def to_record(ex):
    return {
        "id": ex["id"],
        "messages": [
            {"role": m["role"], "content": m["content"]} for m in ex["messages"]
        ],
        "source": ex["source"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-path", default="/data/datasets/tulu-3-sft-mixture")
    ap.add_argument("--output-dir", default="data/tulu3")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--per-source", type=int, default=500)
    ap.add_argument("--val-per-source", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-proc", type=int, default=8)
    ap.add_argument(
        "--list-sources",
        action="store_true",
        help="print the `source` value counts and exit",
    )
    args = ap.parse_args()

    if args.per_source <= 0:
        ap.error("--per-source must be positive")

    if not 0 < args.val_per_source < args.per_source:
        ap.error("--val-per-source must be between 1 and per-source - 1")

    if args.max_tokens <= 0:
        ap.error("--max-tokens must be positive")

    if args.num_proc <= 0:
        ap.error("--num-proc must be positive")

    ds = load_from_disk(args.dataset_path)
    if isinstance(ds, DatasetDict):
        ds = ds["train"]
    print(f"Loaded {len(ds)} rows from {args.dataset_path}")

    source_list = ds["source"]  # read the column once
    source_counts = Counter(source_list)
    if args.list_sources:
        for name, n in source_counts.most_common():
            print(f"{n:>8}  {name}")
        return

    missing = [f"{k}: {v}" for k, v in SOURCES.items() if v not in source_counts]
    if missing:
        raise SystemExit(
            "These sources are not in the dataset, fix SOURCES (use --list-sources):\n  "
            + "\n  ".join(missing)
        )

    # one pass over the dataset: source value -> list of row indices
    wanted = set(SOURCES.values())
    source_index = {v: [] for v in wanted}
    for i, s in enumerate(source_list):
        if s in wanted:
            source_index[s].append(i)
    del source_list

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    n_train = args.per_source - args.val_per_source
    assert n_train > 0, "val-per-source must be smaller than per-source"

    train_rows, val_rows = [], []
    meta_sources = {}
    seen_prompts_global = set()

    for display, real in SOURCES.items():
        print(f"\n=== {display} ({real}) ===")
        subset = ds.select(source_index[real]).select_columns(
            ["id", "messages", "source"]
        )
        total = len(subset)

        kept, drops = clean_and_dedup(subset)
        subset = subset.select(kept)
        after_clean = len(subset)

        subset = add_token_lengths(subset, tokenizer, args.num_proc)
        lengths_before = list(subset["n_tokens"])
        subset = subset.filter(lambda n: n <= args.max_tokens, input_columns="n_tokens")
        after_len = len(subset)
        lengths_after = list(subset["n_tokens"])

        # Cross-source deduplication by normalized first user prompt.
        dedup_indices = []
        cross_source_duplicates = 0

        for i, ex in enumerate(subset):
            first_user = next(
                m["content"]
                for m in ex["messages"]  # type: ignore
                if m["role"] == "user"
            )

            normalized = " ".join(first_user.casefold().split())
            prompt_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

            if prompt_hash in seen_prompts_global:
                cross_source_duplicates += 1
                continue

            seen_prompts_global.add(prompt_hash)
            dedup_indices.append(i)

        subset = subset.select(dedup_indices)
        after_global_dedup = len(subset)

        print(
            f"after_global_dedup={after_global_dedup}  "
            f"cross_source_duplicates={cross_source_duplicates}"
        )

        print(
            f"total={total}  after_clean={after_clean}  after_len={after_len}  drops={dict(drops)}"
        )
        if after_global_dedup < args.per_source:
            raise SystemExit(
                f"{display}: only {after_global_dedup} samples left after filtering, "
                f"need {args.per_source}. Lower --per-source or relax max-tokens."
            )

        # per-source deterministic sampling: independent of the other sources
        sampled = subset.shuffle(seed=args.seed).select(range(args.per_source))
        sampled_lengths = list(sampled["n_tokens"])
        sampled = list(sampled)

        val_rows += [to_record(ex) for ex in sampled[: args.val_per_source]]
        train_rows += [to_record(ex) for ex in sampled[args.val_per_source :]]

        meta_sources[display] = {
            "source_value": real,
            "total": total,
            "after_clean": after_clean,
            "after_length_filter": after_len,
            "after_global_dedup": after_global_dedup,
            "cross_source_duplicates": cross_source_duplicates,
            "retention_after_length_filter": round(after_len / max(after_clean, 1), 4),
            "clean_drop_reasons": dict(drops),
            "sampled": args.per_source,
            "train": n_train,
            "validation": args.val_per_source,
            "tokens_before_length_filter": length_stats(lengths_before),
            "tokens_after_length_filter": length_stats(lengths_after),
            "tokens_sampled": length_stats(sampled_lengths),
        }

    # avoid source-contiguous blocks in training data
    random.Random(args.seed).shuffle(train_rows)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train_rows)
    write_jsonl(out / "validation.jsonl", val_rows)

    metadata = {
        "dataset_path": args.dataset_path,
        "seed": args.seed,
        "tokenizer": args.tokenizer,
        "max_tokens": args.max_tokens,
        "length_counted_with": "ChatML (<|im_start|>role\\ncontent<|im_end|>\\n), no truncation, over-length dropped",
        "per_source": args.per_source,
        "val_per_source": args.val_per_source,
        "num_train": len(train_rows),
        "num_validation": len(val_rows),
        "sources": meta_sources,
    }
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\nDone. train={len(train_rows)}  validation={len(val_rows)}  -> {out}")


if __name__ == "__main__":
    main()
