"""Moves personal lines out of the training data.
  python tools/split_memory.py --names Paras Simran          (preview only)
  python tools/split_memory.py --names Paras Simran --apply
Everything from /teach (learned_chats.jsonl) is personal; --names picks more lines."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat import personal
from utils.config import RAW, ROOT, utf8_console


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="*", default=[])
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    utf8_console()
    if args.apply and not list(ROOT.parent.glob("nova_before_r0*.zip")):
        sys.exit("No backup found next to the project. Make nova_before_r0.zip first.")

    names = [n.lower() for n in args.names]
    total = 0
    for path in sorted(RAW.glob("*.jsonl")):
        lines = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        move = [l for l in lines if path.name == "learned_chats.jsonl" or any(n in l.lower() for n in names)]
        if not move:
            continue
        total += len(move)
        print(f"\n{path.name}: {len(move)} personal line(s)")
        for line in move:
            print("   ", line[:130])
        if args.apply:
            backup, number = path.with_suffix(".bak"), 2
            while backup.exists():
                backup, number = path.with_suffix(f".bak{number}"), number + 1
            backup.write_bytes(path.read_bytes())
            personal.PATH.parent.mkdir(exist_ok=True)
            with open(personal.PATH, "a", encoding="utf-8", newline="\n") as f:
                f.write("".join(l + "\n" for l in move))
            path.write_text("".join(l + "\n" for l in lines if l not in move), encoding="utf-8", newline="\n")

    for path in RAW.glob("*.txt"):
        hits = sum(any(n in l.lower() for n in names) for l in path.read_text(encoding="utf-8-sig").splitlines())
        if hits:
            print(f"\nNOTE: {path.name} mentions these names on {hits} line(s). Check it by hand.")
    print(f"\n{total} line(s) {'moved to memory/personal.jsonl' if args.apply else 'would move. Add --apply.'}")


if __name__ == "__main__":
    main()
