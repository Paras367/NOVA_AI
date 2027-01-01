"""Optional chat history on disk. This is stored text, NOT model learning."""
import json
from utils.config import ROOT


class ChatMemory:
    def __init__(self, path=ROOT / "chat" / "history.jsonl"):
        self.path = path

    def add(self, user, reply):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"user": user, "assistant": reply}, ensure_ascii=False) + "\n")

    def recent(self, count=4):
        if not self.path.exists():
            return []
        turns = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                turns.append((item["user"], item["assistant"]))
            except (json.JSONDecodeError, KeyError):
                continue
        return turns[-count:]

    def clear(self):
        self.path.unlink(missing_ok=True)
