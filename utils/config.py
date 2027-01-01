"""Settings aur paths, sab ek jagah (one place for settings and paths)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
CHECKPOINTS = ROOT / "checkpoints"


def load_settings():
    path = ROOT / "config" / "settings.json"
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    m = cfg["model"]
    if m["vocab_size"] != 256:
        raise ValueError("The byte tokenizer needs vocab_size = 256")
    if m["embed_dim"] % m["n_heads"]:
        raise ValueError("embed_dim must be divisible by n_heads")
    return cfg


def utf8_console():
    """Keeps Hindi and Punjabi readable in the terminal."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
