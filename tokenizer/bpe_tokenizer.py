"""NOVA's own BPE tokenizer, from scratch. Starts from the 256 bytes, so Hindi and Punjabi
always survive, then learns which pieces often sit together."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SPECIALS = ["<pad>", "<bos>", "<eos>", "<|user|>", "<|assistant|>"]
CHUNK = re.compile(r" ?[A-Za-z]+| ?\d| ?[^\sA-Za-z\d]+|\s+")


def merge(symbols, pair, new):
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges=()):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.pieces = {i: bytes([i]) for i in range(256)}
        for (a, b), new in self.ranks.items():
            self.pieces[new] = self.pieces[a] + self.pieces[b]
        base = 256 + len(self.merges)
        self.special = {name: base + i for i, name in enumerate(SPECIALS)}
        self.special_ids = {i: name for name, i in self.special.items()}
        self.cache = {}

    @property
    def vocab_size(self):
        return 256 + len(self.merges) + len(SPECIALS)

    @classmethod
    def train(cls, text, vocab_size=4000, log=print):
        counts = Counter(CHUNK.findall(text))
        words = [list(w.encode("utf-8")) for w in counts]
        freq = list(counts.values())
        pairs, where = Counter(), defaultdict(set)
        for n, symbols in enumerate(words):
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += freq[n]
                where[pair].add(n)
        merges = []
        while 256 + len(merges) + len(SPECIALS) < vocab_size and pairs:
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break
            new = 256 + len(merges)
            merges.append(best)
            for n in list(where[best]):
                old = words[n]
                for pair in zip(old, old[1:]):
                    pairs[pair] -= freq[n]
                    where[pair].discard(n)
                words[n] = merge(old, best, new)
                for pair in zip(words[n], words[n][1:]):
                    pairs[pair] += freq[n]
                    where[pair].add(n)
            pairs.pop(best, None)
            if len(merges) % 500 == 0:
                log(f"  learnt {len(merges)} merges")
        return cls(merges)

    def _chunk(self, chunk):
        if chunk not in self.cache:
            symbols = list(chunk.encode("utf-8"))
            while len(symbols) > 1:
                pair = min(zip(symbols, symbols[1:]), key=lambda p: self.ranks.get(p, 10 ** 9))
                if pair not in self.ranks:
                    break
                symbols = merge(symbols, pair, self.ranks[pair])
            if len(self.cache) > 200_000:
                self.cache.clear()
            self.cache[chunk] = symbols
        return self.cache[chunk]

    def encode(self, text, specials=False):
        """specials=False: text that merely looks like <|user|> stays ordinary text."""
        parts = re.split("(" + "|".join(map(re.escape, SPECIALS)) + ")", text) if specials else [text]
        ids = []
        for part in parts:
            if specials and part in self.special:
                ids.append(self.special[part])
            else:
                for chunk in CHUNK.findall(part):
                    ids.extend(self._chunk(chunk))
        return ids

    def decode(self, ids):
        data = b"".join(self.special_ids[i].encode() if i in self.special_ids else self.pieces.get(i, b"") for i in ids)
        return data.decode("utf-8", errors="replace")

    def save(self, path):
        Path(path).write_text(json.dumps({"type": "nova-bpe", "merges": self.merges, "specials": SPECIALS}),
                              encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["type"] != "nova-bpe" or data["specials"] != SPECIALS:
            raise ValueError("Not a NOVA BPE file")
        return cls(data["merges"])
