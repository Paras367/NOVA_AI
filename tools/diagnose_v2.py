"""Finds out where the v2 chat model fails, using your checkpoint.  Usage: python tools/diagnose_v2.py
Changes nothing. Takes a few minutes."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tokenizer.bpe_tokenizer import BPETokenizer
from tools.chat_v2 import load
from tools.smalltalk import NAMES
from utils.config import PROCESSED, ROOT, load_settings, utf8_console
from utils.device import setup_device


def turn(tok, user):
    return [tok.special["<|user|>"]] + tok.encode(user) + [tok.special["<|assistant|>"]]


def ask(model, tok, message, history=(), penalty=1.0):
    prompt = []
    for user, reply in history:
        prompt += turn(tok, user) + tok.encode(reply) + [tok.special["<eos>"]]
    prompt += turn(tok, message)
    ids = model.generate(prompt, 30, temperature=0, repetition_penalty=penalty, eos_id=tok.special["<eos>"])
    return tok.decode([i for i in ids if i not in tok.special_ids]).strip()


def training_questions(tok, count):
    """First turns of real rows the model trained on: (question, expected answer)."""
    rows = np.load(PROCESSED / "v2chat_train.npy", mmap_mode="r")
    r, found = random.Random(3), []
    user, bot, eos = (tok.special[n] for n in ("<|user|>", "<|assistant|>", "<eos>"))
    for index in r.sample(range(len(rows)), len(rows)):
        ids = rows[index][0].tolist()
        if ids[0] == user and bot in ids and eos in ids:
            question = tok.decode(ids[1:ids.index(bot)])
            if question.lower().startswith(("what is", "what was", "tell me about", "who was")):
                found.append((question, tok.decode(ids[ids.index(bot) + 1:ids.index(eos)])))
        if len(found) == count:
            break
    return found


def main():
    utf8_console()
    setup_device(load_settings()["system"]["threads"])
    model, name = load("v2chat")
    tok = BPETokenizer.load(ROOT / "tokenizer" / "bpe_4000.json")
    print(f"Testing {name}\n")

    for penalty in (1.0, 1.15):
        hits = sum(n in ask(model, tok, "what is my name", [(f"my name is {n}", f"Nice to meet you, {n}!")], penalty)
                   for n in NAMES)
        print(f"Name recall, penalty {penalty}: {hits}/{len(NAMES)}")

    greetings = ["hi", "hello", "hey", "how are you", "who are you", "what can you do", "thanks", "bye"]
    print("\nSmall talk, no history:")
    for message in greetings:
        print(f"  {message:<16} -> {ask(model, tok, message)}")

    questions = training_questions(tok, 25)
    same_start = 0
    print(f"\nQuestions it trained on ({len(questions)}):")
    for number, (question, expected) in enumerate(questions):
        answer = ask(model, tok, question)
        same_start += answer[:15] == expected[:15]
        if number < 5:
            print(f"  Q: {question}\n     expected: {expected[:90]}\n     got     : {answer[:90]}")
    print(f"  Answers that start like the training answer: {same_start}/{len(questions)}")


if __name__ == "__main__":
    main()
