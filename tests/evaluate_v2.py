"""Scores the v2 model on the same questions as your old baseline.  Usage: python tests/evaluate_v2.py"""
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tokenizer.bpe_tokenizer import BPETokenizer
from tools.chat_v2 import load, reply
from utils.config import ROOT, load_settings, utf8_console
from utils.device import setup_device


@torch.no_grad()
def likelihood(model, tok, context, ending):
    tail = tok.encode(" " + ending)
    ids = tok.encode(context.rstrip()) + tail
    logp = model(torch.tensor([ids[:-1]]))[0][0].log_softmax(-1)
    picked = logp[torch.arange(len(ids) - 1), torch.tensor(ids[1:])]
    return picked[-len(tail):].mean().item()


def main():
    utf8_console()
    setup_device(load_settings()["system"]["threads"])
    cases = json.loads((ROOT / "tests" / "cases.json").read_text(encoding="utf-8"))
    tok = BPETokenizer.load(ROOT / "tokenizer" / "bpe_4000.json")
    report = {}
    for stage in ("v2", "v2chat"):
        found = load(stage)
        if not found:
            continue
        model, name = found
        print(f"\n=== {name} ===")
        result = report[name] = {"samples": []}
        for group, pairs in cases["pairs"].items():
            right = sum(likelihood(model, tok, c, good) > likelihood(model, tok, c, bad) for c, good, bad in pairs)
            result[group] = [right, len(pairs)]
            print(f"  {group:<13}: {right}/{len(pairs)}")
        if stage != "v2chat":
            continue
        torch.manual_seed(1)
        for group, questions in cases["answers"].items():
            right = 0
            for question, accepted in questions:
                answer = reply(model, tok, [], question)
                right += any(a.lower() in answer.lower() for a in accepted)
                result["samples"].append([question, answer])
            result[group] = [right, len(questions)]
            print(f"  {group:<13}: {right}/{len(questions)}")
        for prompt in cases["creative"]:
            answer = reply(model, tok, [], prompt, 0.8)
            result["samples"].append([prompt, answer])
            print(f"\n  > {prompt}\n    {answer[:250]}")
    folder = ROOT / "logs" / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"eval_v2_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
