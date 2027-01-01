"""Cohere helper for chat and meaning-matching. Optional; NOVA still runs without it.
Key comes from the COHERE_API_KEY variable or a .env file, never from the code."""
import json
import os
import urllib.request

from utils.config import ROOT

CHAT_MODEL = "command-a-03-2025"
RANK_MODEL = "rerank-v4.0-fast"


def api_key():
    key = os.environ.get("COHERE_API_KEY", "").strip()
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "COHERE_API_KEY":
                key = value.strip().strip("\"'")
    return key


def _post(path, body):
    request = urllib.request.Request(
        f"https://api.cohere.com/v2/{path}", data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def chat(system, messages):
    reply = _post("chat", {"model": CHAT_MODEL, "max_tokens": 400, "temperature": 0.3,
                           "messages": [{"role": "system", "content": system}] + messages})
    return "".join(p["text"] for p in reply["message"]["content"] if p.get("type") == "text").strip()


def rank(query, documents, top=5):
    """Scores by meaning, not shared words. Returns [(score, index)]."""
    reply = _post("rerank", {"model": RANK_MODEL, "query": query, "documents": documents, "top_n": top})
    return [(r["relevance_score"], r["index"]) for r in reply["results"]]
