"""Personal memory: things YOU told NOVA. Kept in memory/, never inside data/raw,
so it is never used for training and (by default) never sent to Cohere."""
import json

from utils.config import ROOT, load_settings

PATH = ROOT / "memory" / "personal.jsonl"
_privacy = load_settings().get("privacy", {})
enabled = _privacy.get("use_personal_memory", True)
share_with_cohere = _privacy.get("share_personal_with_cohere", False)


def add(question, answer):
    PATH.parent.mkdir(exist_ok=True)
    line = {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}
    with open(PATH, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
