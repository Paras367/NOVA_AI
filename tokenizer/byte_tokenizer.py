"""UTF-8 byte tokenizer, built from scratch. One byte = one token (0-255)."""
import json
from pathlib import Path


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        # A model can produce half a Hindi/Punjabi character, so replace bad bytes
        return bytes(ids).decode("utf-8", errors="replace")

    def save(self, path):
        config = {"type": "utf8-byte", "vocab_size": self.vocab_size, "special_tokens": []}
        Path(path).write_text(json.dumps(config, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        if config["type"] != "utf8-byte" or config["vocab_size"] != cls.vocab_size:
            raise ValueError("This vocabulary file is not for the byte tokenizer")
        return cls()


if __name__ == "__main__":
    tok = ByteTokenizer()
    tok.save(Path(__file__).with_name("vocabulary.json"))
    for sample in ["Hello", "नमस्ते", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ"]:
        ids = tok.encode(sample)
        assert tok.decode(ids) == sample
        print(f"OK  {len(sample):>2} characters -> {len(ids):>2} tokens")
