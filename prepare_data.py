"""Clean, de-duplicate, split and encode your data.  Usage: python prepare_data.py

data/raw/*.txt    one document per file, or several split by a line: === DOC ===
data/raw/*.jsonl  {"text": "..."}  or  {"messages": [{"role": "user", "content": "..."}, ...]}
data/raw/sources.json  {"filename": "licence / where it came from"}
"""
import hashlib
import json
import re
import unicodedata

import numpy as np

from chat.chat import END, format_turn, BOT, USER
from tokenizer.byte_tokenizer import ByteTokenizer
from training.dataset import LOSS_FLAG, PAD
from utils.config import PROCESSED, RAW, load_settings, utf8_console
from utils.device import require_disk

SEPARATOR = "=== DOC ==="


def clean(text):
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    # Drop control characters but keep ZWJ/ZWNJ: Hindi and Punjabi may need them
    text = "".join(c for c in text if c in "\n\t\u200c\u200d" or unicodedata.category(c)[0] != "C")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n ")


def digest(text):
    return hashlib.sha1(" ".join(text.split()).lower().encode("utf-8")).hexdigest()


def read_raw(stats):
    """Yields ('doc', text) or ('chat', turns)."""
    for path in sorted(RAW.iterdir()):
        if path.suffix not in (".txt", ".jsonl"):
            continue
        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            print(f"SKIPPED {path.name}: not valid UTF-8 (save it as UTF-8)")
            stats["bad_files"] += 1
            continue
        stats["files"].append(path.name)
        if path.suffix == ".txt":
            for part in content.split(SEPARATOR):
                yield "doc", part
            continue
        for number, line in enumerate(content.split("\n"), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if "messages" in item:
                    turns, pending = [], None
                    for message in item["messages"]:
                        if message["role"] == "user":
                            pending = clean(message["content"])
                        elif message["role"] == "assistant" and pending:
                            reply = clean(message["content"])
                            if reply:
                                turns.append((pending, reply))
                            pending = None
                    yield "chat", turns
                else:
                    yield "doc", item["text"]
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                print(f"Bad line skipped: {path.name}:{number}")
                stats["bad_lines"] += 1


def variants(turns):
    """The same chat typed the ways people really type: lowercase, without ? or !"""
    styles = [lambda t: t, str.lower,
              lambda t: t.rstrip("?.!। ") or t, lambda t: t.lower().rstrip("?.!। ") or t.lower()]
    found = []
    for style in styles:
        version = [(style(user), reply) for user, reply in turns]
        if version not in found:
            found.append(version)
    return found


def split(items, fraction, seed):
    """Whole documents/conversations go to one side only, so nothing leaks."""
    if len(items) < 2:
        raise SystemExit("Need at least 2 different documents and 2 conversations to make a validation split.")
    ordered = sorted(items, key=lambda key: digest(f"{seed}{key}"))
    n_val = max(1, round(len(ordered) * fraction))
    return ordered[n_val:], ordered[:n_val]


def chat_rows(tokenizer, turns, width, stats):
    """One row per assistant reply, with as much earlier history as fits."""
    encoded = []
    for user, reply in turns:
        head = [(b, 0) for b in tokenizer.encode(f"{USER}{user}\n{BOT}")]
        tail = [(b, LOSS_FLAG) for b in tokenizer.encode(f"{reply}{END}")]
        encoded.append(head + tail)
        if len(encoded[-1]) > width:
            stats["too_long_turns"] += 1
            encoded[-1] = None
            continue
        row = []
        for turn in reversed(encoded):
            if turn is None or len(turn) + len(row) > width:
                break
            row = turn + row
        values = [byte + flag for byte, flag in row]
        yield np.array(values + [PAD] * (width - len(values)), dtype=np.uint16)


def main():
    utf8_console()
    settings = load_settings()
    require_disk(settings["system"]["min_free_disk_gb"])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    stats = {"files": [], "bad_files": 0, "bad_lines": 0, "empty": 0, "duplicates": 0, "too_long_turns": 0}
    docs, chats, seen = {}, {}, set()
    for kind, value in read_raw(stats):
        if kind == "doc":
            value = clean(value)
            text = value
        else:
            text = "\n".join(user + "\n" + reply for user, reply in value)
        if not text:
            stats["empty"] += 1
            continue
        key = digest(text)
        if (kind, key) in seen:
            stats["duplicates"] += 1
            continue
        seen.add((kind, key))
        (docs if kind == "doc" else chats)[key] = value

    licences_path = RAW / "sources.json"
    licences = json.loads(licences_path.read_text(encoding="utf-8")) if licences_path.exists() else {}
    for name in stats["files"]:
        if name not in licences:
            print(f"LICENCE? {name} is not listed in data/raw/sources.json. Confirm you may use it.")

    fraction, seed = settings["data"]["val_fraction"], settings["data"]["seed"]
    tokenizer = ByteTokenizer()
    width = settings["model"]["context_length"] + 1

    for name, keys in zip(("train", "val"), split(list(docs), fraction, seed)):
        txt = PROCESSED / f"pretrain_{name}.txt"
        with open(txt, "w", encoding="utf-8", newline="\n") as text_file, \
                open(PROCESSED / f"pretrain_{name}.bin", "wb") as bin_file:
            for key in keys:
                block = docs[key] + "\n\n"
                text_file.write(block)
                bin_file.write(block.encode("utf-8"))
        stats[f"pretrain_{name}_docs"] = len(keys)
        stats[f"pretrain_{name}_bytes"] = (PROCESSED / f"pretrain_{name}.bin").stat().st_size

    # Every chat is trained. Validation holds back one typing style of a few chats,
    # so it measures "a known question typed differently", not brand-new questions.
    if len(chats) < 2:
        raise SystemExit("Need at least 2 conversations.")
    _, held = split(list(chats), fraction, seed)
    groups = {"train": [], "val": []}
    for key, turns in chats.items():
        versions = variants(turns)
        if key in held and len(versions) > 1:
            groups["val"].append(versions.pop())
        groups["train"].extend(versions)
    if not groups["val"]:
        raise SystemExit("No validation chats. Add a few English conversations.")

    for name, group in groups.items():
        rows = 0
        with open(PROCESSED / f"chat_{name}.txt", "w", encoding="utf-8", newline="\n") as text_file, \
                open(PROCESSED / f"chat_{name}.bin", "wb") as bin_file:
            for turns in group:
                text_file.write("".join(format_turn(u, r) for u, r in turns))
                for row in chat_rows(tokenizer, turns, width, stats):
                    bin_file.write(row.tobytes())
                    rows += 1
        stats[f"chat_{name}_conversations"] = len(group)
        stats[f"chat_{name}_rows"] = rows

    (PROCESSED / "chat_meta.json").write_text(json.dumps({"context_length": width - 1}))
    (PROCESSED / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if stats["too_long_turns"]:
        print("Some turns are longer than the context and were skipped.")


if __name__ == "__main__":
    main()