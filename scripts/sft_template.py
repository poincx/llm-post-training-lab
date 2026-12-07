"""Qwen3 ChatML template with {% generation %} markers, for TRL `assistant_only_loss=True`.

Only assistant content + the closing <|im_end|> is wrapped in the generation block,
so the loss covers the reply and the stop token, but not the role header or the
newline after <|im_end|>.

Import in training code:
    from scripts.sft_template import load_tokenizer

Verify before training:
    python scripts/sft_template.py --data data/tulu3/validation.jsonl -n 200
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

TEMPLATE_PATH = (
    Path(__file__).resolve().parent.parent / "configs/qwen3_sft_chat_template.jinja"
)


def load_tokenizer(name="Qwen/Qwen3-0.6B-Base"):
    tok = AutoTokenizer.from_pretrained(name)
    tok.chat_template = TEMPLATE_PATH.read_text(encoding="utf-8")
    # Stop on <|im_end|> (what the template emits), not the base <|endoftext|>.
    tok.eos_token = "<|im_end|>"
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    return tok


def masked_spans(ids, mask):
    """Contiguous runs of mask==1 as lists of token ids."""
    spans, cur = [], []
    for t, m in zip(ids, mask):
        if m:
            cur.append(t)
        elif cur:
            spans.append(cur)
            cur = []
    if cur:
        spans.append(cur)
    return spans


def verify(tok, messages):
    out = tok.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True
    )
    ids, mask = out["input_ids"], out["assistant_masks"]
    assert sum(mask) > 0, "assistant_masks is all zeros"

    # rendered text must be plain ChatML
    text = tok.apply_chat_template(messages, tokenize=False)
    chatml = "".join(
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
    )
    assert text == chatml, "rendered text differs from ChatML"

    # one masked span per assistant message, exactly content + <|im_end|>
    expected = [
        m["content"] + "<|im_end|>" for m in messages if m["role"] == "assistant"
    ]
    spans = [tok.decode(s) for s in masked_spans(ids, mask)]
    assert len(spans) == len(expected), (
        f"{len(spans)} spans vs {len(expected)} assistant msgs"
    )
    import unicodedata

    for got, exp in zip(spans, expected):
        got = unicodedata.normalize("NFC", got.strip())
        exp = unicodedata.normalize("NFC", exp.strip())

        assert got == exp, f"span mismatch:\n{got[-80:]!r}\n{exp[-80:]!r}"
        assert got.rstrip().endswith("<|im_end|>"), "span does not end with <|im_end|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tulu3/validation.jsonl")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("-n", type=int, default=200)
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    ok = 0
    checked = 0
    with open(args.data, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.n:
                break
            checked += 1
            ex = json.loads(line)
            try:
                verify(tok, ex["messages"])
                ok += 1
            except AssertionError as e:
                print(f"[FAIL] id={ex['id']} source={ex['source']}: {e}")
    print(f"{ok}/{checked} samples passed")


if __name__ == "__main__":
    main()
