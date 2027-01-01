"""Phase 3: check files, syntax and imports.  Usage: python check_project.py
Ek ek file ki haazri (roll call for every file)."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODULES = [
    "utils.config", "utils.logger", "utils.device", "utils.checkpoint",
    "tokenizer.byte_tokenizer",
    "model.embeddings", "model.attention", "model.layers", "model.transformer",
    "training.dataset", "training.trainer", "training.pretrain", "training.finetune", "training.evaluation",
    "chat.memory", "chat.chat",
    "prepare_data", "main",
]
OTHER_FILES = [
    "tokenizer/__init__.py", "model/__init__.py", "training/__init__.py", "chat/__init__.py",
    "utils/__init__.py", "tokenizer/vocabulary.json", "config/settings.json",
    "requirements.txt", "README.md",
]
PACKAGES = ["torch", "numpy", "psutil"]


def main():
    sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True
    failures = []

    def check(label, action):
        try:
            detail = action()
            print(f"  OK    {label} {detail or ''}")
        except Exception as error:   # report every problem, don't stop at the first
            failures.append(label)
            print(f"  FAIL  {label} -> {type(error).__name__}: {error}")

    def file_ok(name):
        path = ROOT / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError("missing or empty")
        if path.suffix == ".py":
            compile(path.read_text(encoding="utf-8"), name, "exec")

    print("\n[1] Packages")
    for name in PACKAGES:
        check(name, lambda: importlib.import_module(name).__version__)

    print("\n[2] Files and syntax")
    for name in [m.replace(".", "/") + ".py" for m in MODULES] + OTHER_FILES:
        check(name, lambda: file_ok(name))

    print("\n[3] Imports")
    for name in MODULES:
        check(name, lambda: importlib.import_module(name) and None)

    print("\n[4] Config")
    check("settings.json", lambda: importlib.import_module("utils.config").load_settings() and None)

    if failures:
        print(f"\n{len(failures)} problem(s). Paste this whole output back.")
        sys.exit(1)
    print("\nSab changa! All files and imports are fine.")


if __name__ == "__main__":
    main()