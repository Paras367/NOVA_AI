"""R6 data: builds chats from your corpus (CC BY-SA), your chat files and story templates.
Usage: python tools/prepare_chat_v2.py      Personal memory is never read."""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from make_corpus import story
from tokenizer.bpe_tokenizer import BPETokenizer
from tools.prepare_v2 import documents
from tools.smalltalk import memory_talk, small_talk
from utils.config import PROCESSED, RAW, ROOT, utf8_console

WIDTH = 193          # context_length of the laptop model + 1
DEFINES = re.compile(r"^(?:(?:A|An|The) )?(?P<subject>[A-Z][^,.()]{1,40}?)(?: \([^)]*\))?(?:,[^,.]{0,60},)?"
                     r" (?P<verb>is|are|was|were) ")
VAGUE = {"It", "This", "That", "He", "She", "They", "There", "These", "Those", "Some", "Many", "One", "In"}


def from_article(text, r):
    """A definition question, sometimes with a follow-up that needs 'it' to be understood."""
    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    found = DEFINES.match(sentences[0])
    if not found or len(found["subject"].split()) > 5 or found["subject"].split()[0] in VAGUE:
        return None
    name, verb = found["subject"], found["verb"]
    # "Water" opens a sentence but is written "water" elsewhere, so people will type it small
    if re.search(rf"(?<![.!?] )(?<!^)\b{re.escape(name.lower())}\b", text[len(name):]):
        name = name.lower()
    person = verb == "was" and len(name.split()) > 1 and name != name.lower()
    ask = [f"Who was {name}?" if person else f"What {verb} {name}?", f"Tell me about {name}.",
           f"Explain {name}.", f"what {verb} {name.lower()}", f"what {verb} {name.lower()}?"]
    turns = [(r.choice(ask), sentences[0])]
    if len(sentences) > 1 and r.random() < 0.5:
        turns.append((r.choice(["Tell me more.", "Tell me more about it.", "What else?"]), " ".join(sentences[1:3])))
    elif len(sentences) > 2 and r.random() < 0.2:
        turns = [("Summarize this: " + " ".join(sentences[:3]), sentences[0])]
    return turns


def from_story(r):
    text = story(r)
    found = re.match(r"[^,]+, (.+?) went to (.+?)\.", text)
    who, place = found.groups()
    ask = [f"Write a story about {who}.", f"Tell me a story about {who} at {place}.",
           f"Can you write a short story about {who}?"]
    return [(r.choice(ask), text)]


def your_chats():
    for path in sorted(RAW.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                messages = json.loads(line)["messages"]
                yield [(u["content"], a["content"]) for u, a in zip(messages[::2], messages[1::2])]
            except (ValueError, KeyError, TypeError):
                continue


def encode(tok, turns):
    """(ids, learn): the model is graded only on its replies and the end marker."""
    ids, learn = [], []
    for user, reply in turns:
        question = [tok.special["<|user|>"]] + tok.encode(user) + [tok.special["<|assistant|>"]]
        answer = tok.encode(reply) + [tok.special["<eos>"]]
        if len(ids) + len(question) + len(answer) > WIDTH:
            break
        ids += question + answer
        learn += [0] * len(question) + [1] * len(answer)
    return (ids, learn) if ids else None


def main():
    utf8_console()
    r = random.Random(11)
    tok = BPETokenizer.load(ROOT / "tokenizer" / "bpe_4000.json")
    groups = {"train": [], "val": []}

    number, core = 0, []
    for path in sorted((ROOT / "data" / "corpus").glob("*.txt")):
        for text in documents(path):
            turns = from_article(text, r)
            if turns:
                number += 1
                groups["val" if number % 20 == 0 else "train"].append(turns)
                if number % 20 and len(core) < 3000:
                    core.append(text)
    articles = number
    for i in range(8000):
        groups["val" if i % 20 == 0 else "train"].append(from_story(r))
    mine = list(your_chats())
    groups["train"] += mine * 10
    # The first articles of Simple Wikipedia are mostly basic topics: repeat them with new wordings
    for text in core * 6:
        turns = from_article(text, r)
        if turns:
            groups["train"].append(turns)
    for count, make in ((9000, small_talk), (7000, memory_talk)):
        for i in range(count):
            groups["val" if i % 20 == 0 else "train"].append(make(r))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    pad = tok.special["<pad>"]
    for name, chats in groups.items():
        rows = []
        for turns in chats:
            encoded = encode(tok, turns)
            if encoded:
                ids, learn = encoded
                gap = WIDTH - len(ids)
                rows.append(np.asarray([ids + [pad] * gap, learn + [0] * gap], dtype=np.uint16))
        np.save(PROCESSED / f"v2chat_{name}.npy", np.stack(rows))
        print(f"{name}: {len(rows):,} conversations")
    print(f"From articles: {articles:,} (+{len(core):,} repeated) | stories: 8,000 | small talk: 9,000 "
          f"| memory talk: 7,000 | your chats: {len(mine)} (x10)")


if __name__ == "__main__":
    main()
