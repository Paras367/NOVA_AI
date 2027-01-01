"""Measures what the MODELS themselves can do, with no lookup, rules or Cohere.
Usage: python tests/evaluate.py      Saves a new report in logs/eval/ every time."""
import ast
import datetime
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from chat.chat import format_turn
from model.transformer import NovaModel
from tokenizer.byte_tokenizer import ByteTokenizer
from utils.checkpoint import latest_checkpoint, load_checkpoint
from utils.config import RAW, ROOT, load_settings, utf8_console
from utils.device import setup_device

TOK = ByteTokenizer()


def load(stage):
    path = latest_checkpoint(stage)
    if not path:
        return None
    state = load_checkpoint(path)
    model = NovaModel(**state["model_config"])
    model.load_state_dict(state["model"])
    model.eval()
    return model, f"{stage}/{path.name}"


@torch.no_grad()
def likelihood(model, context, ending):
    """Average log-probability the model gives to the ending."""
    ids = (TOK.encode(context) + TOK.encode(ending))[-(model.context_length + 1):]
    length = len(TOK.encode(ending))
    logp = model(torch.tensor([ids[:-1]]))[0][0].log_softmax(-1)
    picked = logp[torch.arange(len(ids) - 1), torch.tensor(ids[1:])]
    return picked[-length:].mean().item()


def write(model, prompt, chat_format):
    torch.manual_seed(1)
    ids = TOK.encode(format_turn(prompt) if chat_format else prompt)[-model.context_length:]
    stop = TOK.encode("<|end|>") if chat_format else [10]
    return TOK.decode(model.generate(ids, 200, 0.8, 40, 0.9, stop=stop)).split("<|")[0].strip()


def training_text():
    files = list(RAW.glob("*.txt")) + list(RAW.glob("*.jsonl")) + list((ROOT / "data" / "writer").glob("*.txt"))
    return " ".join(p.read_text(encoding="utf-8-sig") for p in files).lower()


def quality(text, corpus, vocabulary):
    words = re.findall(r"[a-z']+", text.lower())
    runs = [" ".join(words[i:i + 8]) for i in range(len(words) - 7)]
    return {"words": len(words),
            "real_words": round(sum(w in vocabulary for w in words) / max(1, len(words)), 2),
            "copied": round(sum(r in corpus for r in runs) / max(1, len(runs)), 2)}


def main():
    utf8_console()
    setup_device(load_settings()["system"]["threads"])
    cases = json.loads((ROOT / "tests" / "cases.json").read_text(encoding="utf-8"))
    corpus = training_text()
    vocabulary = set(re.findall(r"[a-z']+", corpus))
    models = {name: found for name, stage in (("chat", "finetune"), ("writer", "writer")) if (found := load(stage))}
    if not models:
        sys.exit("No checkpoints found.")
    report = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "models": {}}

    for name, (model, checkpoint) in models.items():
        print(f"\n=== {name} model ({checkpoint}, {model.count_parameters():,} parameters) ===")
        result = {"checkpoint": checkpoint, "understanding": {}, "samples": []}
        for group, pairs in cases["pairs"].items():
            right = sum(likelihood(model, c, good) > likelihood(model, c, bad) for c, good, bad in pairs)
            result["understanding"][group] = [right, len(pairs)]
            print(f"  {group:<13}: {right}/{len(pairs)}   (guessing gives about half)")
        if name == "chat":
            for group, questions in cases["answers"].items():
                right = 0
                for question, accepted in questions:
                    reply = write(model, question, True)
                    right += any(a.lower() in reply.lower() for a in accepted)
                    result["samples"].append({"prompt": question, "reply": reply})
                result[group] = [right, len(questions)]
                print(f"  {group:<13}: {right}/{len(questions)}")
            compiled = 0
            for prompt in cases["code"]:
                reply = write(model, prompt, True)
                try:
                    compiled += any(isinstance(n, (ast.FunctionDef, ast.For, ast.Call)) for n in ast.walk(ast.parse(reply)))
                except (SyntaxError, ValueError):
                    pass
                result["samples"].append({"prompt": prompt, "reply": reply})
            result["code"] = [compiled, len(cases["code"])]
            print(f"  {'code':<13}: {compiled}/{len(cases['code'])}")
        for prompt in cases["creative"] if name == "chat" else cases["story_starts"]:
            reply = write(model, prompt, name == "chat")
            score = quality(reply, corpus, vocabulary)
            result["samples"].append({"prompt": prompt, "reply": reply, **score})
            print(f"\n  > {prompt}\n    {reply[:220]}\n    real words {score['real_words']:.0%}, copied {score['copied']:.0%}")
        report["models"][name] = result

    folder = ROOT / "logs" / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"eval_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
