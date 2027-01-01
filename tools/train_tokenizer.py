"""Learns the BPE vocabulary from your text.  Usage: python tools/train_tokenizer.py"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenizer.bpe_tokenizer import BPETokenizer
from utils.config import RAW, ROOT, utf8_console

SAMPLE_BYTES = 8 * 1024 * 1024   # per file; enough to learn common pieces without filling RAM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=4000)
    args = parser.parse_args()
    utf8_console()
    target = ROOT / "tokenizer" / f"bpe_{args.vocab}.json"
    if target.exists():
        sys.exit(f"{target.name} already exists. Rename it to train a new one.")
    files = sorted((ROOT / "data" / "corpus").glob("*.txt")) + sorted(RAW.glob("*.txt"))
    if not files:
        sys.exit("No text found. Run tools/get_corpus.py first.")
    parts = []
    for path in files:
        with open(path, encoding="utf-8-sig", errors="ignore") as f:
            parts.append(f.read(SAMPLE_BYTES))
    text = "\n".join(parts).replace("=== DOC ===", "")
    started = time.time()
    tok = BPETokenizer.train(text, args.vocab)
    tok.save(target)
    sample = text[:200_000]
    ids = tok.encode(sample)
    print(f"Vocabulary {tok.vocab_size} | {len(sample.encode()) / len(ids):.2f} bytes per token "
          f"| round trip {'OK' if tok.decode(ids) == sample else 'FAILED'} | {time.time() - started:.0f} s")
    for line in ("Gravity pulls objects toward the Earth.", "नमस्ते, आप कैसे हैं?", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਜੀ!"):
        ids = tok.encode(line)
        print(f"  {len(line.encode()):>3} bytes -> {len(ids):>3} tokens  {'OK' if tok.decode(ids) == line else 'FAIL'}  {line}")


if __name__ == "__main__":
    main()
