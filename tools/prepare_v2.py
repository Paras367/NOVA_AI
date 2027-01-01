"""R4: turns data/corpus/*.txt into token files.  Usage: python tools/prepare_v2.py
Drops bad and repeated documents; every 20th document is kept only for validation."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tokenizer.bpe_tokenizer import BPETokenizer
from utils.config import PROCESSED, ROOT, utf8_console
from utils.device import require_disk


def documents(path):
    lines = []
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            if line.strip() == "=== DOC ===":
                yield "".join(lines).strip()
                lines = []
            else:
                lines.append(line)
    yield "".join(lines).strip()


def main():
    utf8_console()
    require_disk(2)
    tok = BPETokenizer.load(ROOT / "tokenizer" / "bpe_4000.json")
    files = sorted((ROOT / "data" / "corpus").glob("*.txt"))
    if not files:
        sys.exit("No .txt in data/corpus")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    eos, seen = tok.special["<eos>"], set()
    stats = {"documents": 0, "too_short": 0, "duplicates": 0, "bad_encoding": 0, "train_tokens": 0, "val_tokens": 0}
    with open(PROCESSED / "v2_train.bin", "wb") as train, open(PROCESSED / "v2_val.bin", "wb") as val:
        for path in files:
            for text in documents(path):
                if len(text) < 100:
                    stats["too_short"] += 1
                    continue
                if "\ufffd" in text:
                    stats["bad_encoding"] += 1
                    continue
                key = hashlib.sha1(text.encode("utf-8")).digest()
                if key in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(key)
                stats["documents"] += 1
                split, out = ("val", val) if stats["documents"] % 20 == 0 else ("train", train)
                ids = tok.encode(text) + [eos]
                out.write(np.asarray(ids, dtype=np.uint16).tobytes())
                stats[f"{split}_tokens"] += len(ids)
                if stats["documents"] % 5000 == 0:
                    print(f"  {stats['documents']:,} documents, {stats['train_tokens'] / 1e6:.1f}M tokens")
    (PROCESSED / "v2_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
