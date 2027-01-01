"""Phase 5: test the tokenizer and dataset loader.  Usage: python test_phase5.py
Pehle jaanch, phir training (check first, train later)."""
import re
import sys

import numpy as np
import torch

from prepare_data import clean, read_raw
from tokenizer.byte_tokenizer import ByteTokenizer
from training.dataset import LOSS_FLAG, PAD, ChatData, PretrainData
from utils.config import PROCESSED, ROOT, load_settings, utf8_console
from utils.device import memory_mb

failures = []


def check(label, ok, detail=""):
    print(f"  {'OK  ' if ok else 'FAIL'}  {label} {detail}")
    if not ok:
        failures.append(label)


def main():
    utf8_console()
    context = load_settings()["model"]["context_length"]
    tok = ByteTokenizer.load(ROOT / "tokenizer" / "vocabulary.json")

    items = list(read_raw({"files": [], "bad_files": 0, "bad_lines": 0}))
    docs = [clean(value) for kind, value in items if kind == "doc" and clean(value)]
    chats = [value for kind, value in items if kind == "chat" and value]

    print("\n[1] Tokenizer")
    texts = docs + [text for turns in chats for pair in turns for text in pair]
    check("round trip on all your text", all(tok.decode(tok.encode(t)) == t for t in texts), f"({len(texts)} texts)")
    check("token IDs stay within 0-255", all(0 <= i < 256 for t in texts for i in tok.encode(t)))
    check("broken Hindi byte does not crash", "\ufffd" in tok.decode(tok.encode("न")[:2]))

    print("\n[2] No leakage between train and validation")
    for prefix, samples in (("pretrain", docs),
                            ("chat", ["".join(f"<|user|> {u}\n<|assistant|> {r}\n<|end|>\n" for u, r in c)
                                      for c in chats])):
        train, val = ((PROCESSED / f"{prefix}_{s}.txt").read_text(encoding="utf-8") for s in ("train", "val"))
        leaked = [s for s in samples if (s in train) == (s in val) and len(s) > 40]
        check(f"{prefix}: each long sample is on one side only", not leaked)

    print("\n[3] Pretraining loader")
    for split in ("train", "val"):
        path = PROCESSED / f"pretrain_{split}.bin"
        check(f"{split}.bin matches {split}.txt", path.read_bytes() == path.with_suffix(".txt").read_bytes())
        x, y = PretrainData(path, context).batch(8, torch.Generator().manual_seed(1))
        check(f"{split} batch shape", x.shape == y.shape == (8, context), str(tuple(x.shape)))
        check(f"{split} targets are the next token", torch.equal(x[:, 1:], y[:, :-1]))

    print("\n[4] Chat loader and loss mask")
    for split in ("train", "val"):
        data = ChatData(PROCESSED / f"chat_{split}.bin", context)
        wrong = 0
        for row in np.asarray(data.rows):
            used = row[row != PAD]
            raw = bytes((used & 255).astype(np.uint8).tolist())
            expected = np.zeros(len(raw), dtype=bool)
            # Only the text after "<|assistant|> " up to and including <|end|> should be learnt
            for match in re.finditer(rb"<\|assistant\|> (.*?\n<\|end\|>\n)", raw, re.S):
                expected[match.start(1):match.end(1)] = True
            wrong += not np.array_equal(expected, (used & LOSS_FLAG) != 0)
        check(f"{split}: loss only on NOVA's replies", wrong == 0, f"({len(data.rows)} rows)")
        x, y = data.batch(8, torch.Generator().manual_seed(1))
        learn = y[:, :-1] != -100
        check(f"{split} batch shape", x.shape == y.shape == (8, context))
        check(f"{split} targets are the next token", torch.equal(x[:, 1:][learn], y[:, :-1][learn]))

    row = np.asarray(ChatData(PROCESSED / "chat_train.bin", context).rows[0])
    row = row[row != PAD]
    print("\n[5] One sample row, and the part NOVA is graded on")
    print("  full  :", repr(tok.decode((row & 255).tolist())))
    print("  graded:", repr(tok.decode((row[(row & LOSS_FLAG) != 0] & 255).tolist())))
    print(f"\nProcess memory: {memory_mb():.0f} MB")

    if failures:
        print(f"{len(failures)} test(s) failed. Paste this whole output back.")
        sys.exit(1)
    print("Sab badhiya! Tokenizer and loaders passed.")


if __name__ == "__main__":
    main()