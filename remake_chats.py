"""Remakes data/raw/conversations.jsonl correctly.  Usage: python remake_chats.py
Your text stays yours; only the broken bits are repaired. The old file is kept as .bak"""
import json
import re

from utils.config import RAW, load_settings, utf8_console

FIXES = {
    'print("Hello")': 'print(\\"Hello\\")',   # quotes inside JSON text must be escaped
    "भारत ਦੀ": "ਭਾਰਤ ਦੀ",                    # Hindi word inside a Punjabi question
}


def main():
    utf8_console()
    path = RAW / "conversations.jsonl"
    original = path.read_bytes()
    text = original.decode("utf-8-sig")
    for wrong, right in FIXES.items():
        if wrong in text:
            print(f"Fixed {text.count(wrong)} x {wrong}")
            text = text.replace(wrong, right)

    items, bad = [], []
    # Cut before every conversation, whether they sit on one line or many
    for piece in re.split(r'(?=\{\s*"messages"\s*:)', text):
        piece = piece.strip().rstrip(",")
        if not piece:
            continue
        try:
            item = json.loads(piece)
            assert all(m["role"] in ("user", "assistant") and m["content"].strip() for m in item["messages"])
            items.append(item)
        except (ValueError, KeyError, TypeError, AttributeError, AssertionError):
            bad.append(piece)

    if bad or len(items) < 2:
        for piece in bad[:5]:
            print("Still broken:", piece[:200])
        raise SystemExit(f"{len(bad)} broken, {len(items)} good. Nothing was changed.")

    backup, number = path.with_suffix(".bak"), 2
    while backup.exists():
        backup, number = path.with_suffix(f".bak{number}"), number + 1
    backup.write_bytes(original)
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items),
                    encoding="utf-8", newline="\n")
    print(f"Wrote {len(items)} conversations, one per line. Old file: {backup.name}")

    sizes = []
    for item in items:
        messages = item["messages"]
        for user, bot in zip(messages[::2], messages[1::2]):
            turn = f"<|user|> {user['content']}\n<|assistant|> {bot['content']}\n<|end|>\n"
            sizes.append(len(turn.encode("utf-8")))
    context = load_settings()["model"]["context_length"]
    skipped = sum(size > context + 1 for size in sizes)
    print(f"context_length {context}: {skipped} of {len(sizes)} replies are too long and would be skipped")
    print(f"Longest turn: {max(sizes)} bytes. Smallest context_length that keeps all: "
          f"{-(-(max(sizes) - 1) // 64) * 64}")


if __name__ == "__main__":
    main()