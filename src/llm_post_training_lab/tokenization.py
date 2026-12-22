"""Qwen3 ChatML template with {% generation %} markers, for TRL `assistant_only_loss=True`.

Only assistant content + the closing <|endoftext|> is wrapped in the generation block,
so the loss covers the reply and the stop token, but not the role header or the
newline after <|endoftext|>.

Import in training code:
    from llm_post_training_lab.tokenization import load_tokenizer

Verify before training:
    python -m llm_post_training_lab.tokenization --data data/tulu3/validation.jsonl -n 200
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

TEMPLATE_PATH = (
    Path(__file__).resolve().parents[2]
    / "configs/templates/qwen3_sft_chat_template.jinja"
)


def load_tokenizer(name="Qwen/Qwen3-0.6B-Base", revision=None):
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    tok.chat_template = TEMPLATE_PATH.read_text(encoding="utf-8")
    # Set tokenizer EOS to <|im_end|>; the SFT template itself terminates
    # assistant turns with <|endoftext|>.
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

    # rendered text must match the SFT ChatML template
    text = tok.apply_chat_template(messages, tokenize=False)
    chatml = "".join(
        f"<|im_start|>{m['role']}\n{m['content']}"
        f"{'<|endoftext|>' if m['role'] == 'assistant' else '<|im_end|>'}\n"
        for m in messages
    )
    assert text == chatml, "rendered text differs from the SFT ChatML template"

    # one masked span per assistant message, exactly content + <|endoftext|>
    expected = [
        m["content"] + "<|endoftext|>" for m in messages if m["role"] == "assistant"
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
        assert got.rstrip().endswith("<|endoftext|>"), (
            "span does not end with <|endoftext|>"
        )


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
