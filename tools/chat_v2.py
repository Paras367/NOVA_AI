"""Talk to the v2 model. Usage: python tools/chat_v2.py
Maths is calculated, definitions come from your offline Wikipedia text, everything else is the model.
Each reply says which one answered."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat.brain import calculate
from model.nova2 import Nova2
from tokenizer.bpe_tokenizer import BPETokenizer
from tools.prepare_chat_v2 import DEFINES, VAGUE
from tools.prepare_v2 import documents
from tools.smalltalk import TALK
from utils.checkpoint import latest_checkpoint, load_checkpoint
from utils.config import PROCESSED, ROOT, load_settings, utf8_console
from utils.device import setup_device


def load(stage):
    path = latest_checkpoint(stage)
    if not path:
        return None
    state = load_checkpoint(path)
    model = Nova2(**state["model_config"])
    model.load_state_dict(state["model"])
    model.eval()
    return model, f"{stage}/{path.name}"


def reply(model, tok, history, message, temperature=0.0):
    turn = lambda u: [tok.special["<|user|>"]] + tok.encode(u) + [tok.special["<|assistant|>"]]
    prompt = turn(message)
    for user, answer in reversed(history[-1:]):     # one earlier turn: long history confuses a small model
        older = turn(user) + tok.encode(answer) + [tok.special["<eos>"]]
        if len(older) + len(prompt) > model.context_length * 2 // 3:
            break
        prompt = older + prompt
    ids = model.generate(prompt[-model.context_length:], 120, temperature, eos_id=tok.special["<eos>"])
    stop = next((i for i, t in enumerate(ids) if t in tok.special_ids), len(ids))
    return tok.decode(ids[:stop]).strip()


ASK = re.compile(r"^(?:what(?: is| are| was| were|'s)|who(?: is| was)|tell me about|explain|define)\s+(?:(?:a|an|the)\s+)?",
                 re.I)
MORE = ("tell me more", "tell me more about it", "what else", "more")
SMALL_TALK = {p for prompts, _ in TALK for p in prompts}
ABOUT_ME = re.compile(r"^(my |i am |i'm |i like |i love |call me )", re.I)


def load_encyclopedia():
    """subject -> sentences, from the articles in data/corpus (Simple English Wikipedia, CC BY-SA)."""
    index = PROCESSED / "encyclopedia.json"
    if index.exists():   # built from real titles by tools/build_index.py
        data = json.loads(index.read_text(encoding="utf-8"))
        data["pages"].update({alias: data["pages"][title] for alias, title in data["aliases"].items()})
        return data["pages"]
    found = {}
    for path in sorted((ROOT / "data" / "corpus").glob("*.txt")):
        for text in documents(path):
            sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
            match = DEFINES.match(sentences[0])
            if match and match["subject"].split()[0] not in VAGUE:
                found.setdefault(match["subject"].lower(), sentences[:6])
    return found


def look_up(message, pages):
    text = message.strip().rstrip("?.! ")
    asked = ASK.match(text)
    topic = (text[asked.end():] if asked else text).lower()
    if not asked and (topic in SMALL_TALK or len(topic.split()) > 3):   # "bye" is talk, not an article
        return None
    if re.search(r"\b(my|your|you|i|me)\b", topic):   # about us, not an article
        return None
    for key in (topic, topic.rstrip("s"), topic + "s", topic + "es"):   # mango -> mangoes
        if key in pages:
            return [re.sub(r"\s*\(\s*[;,]?\s*\)", "", line) for line in pages[key]]   # leftover "()"
    return None


def answer(model, tok, message, state, pages):
    """Returns (text, source)."""
    result = calculate(message)
    if result is not None:
        return result, "maths"
    plain = message.lower().strip("?.! ")
    if plain in MORE and state["rest"]:
        text, state["rest"] = " ".join(state["rest"][:2]), state["rest"][2:]
        return text, "encyclopedia"
    page = look_up(message, pages)
    if page:
        state["rest"] = page[2:]
        return " ".join(page[:2]), "encyclopedia"
    # Earlier turns go in only when needed: otherwise they confuse this small model
    if plain in MORE:
        history = state["turns"][-1:]
    elif re.search(r"\b(my|i)\b", plain) and not ABOUT_ME.match(plain):
        history = [t for t in state["turns"] if ABOUT_ME.match(t[0])][-1:]
    else:
        history = []
    if ASK.match(plain) and not re.search(r"\b(my|i|me|you|your)\b", plain):
        return "I don't have that in my encyclopedia.", "not found"      # better than a made-up fact
    text = reply(model, tok, history, message)
    state["turns"] = (state["turns"] + [(message, text)])[-6:]
    return text or "(no answer)", "model"


def main():
    utf8_console()
    setup_device(load_settings()["system"]["threads"])
    found = load("v2chat")
    if not found:
        sys.exit("Train first: python training/finetune_v2.py")
    model, name = found
    tok = BPETokenizer.load(ROOT / "tokenizer" / "bpe_4000.json")
    print("Opening your offline encyclopedia...")
    pages = load_encyclopedia()
    print(f"NOVA v2 ({name}) | {len(pages):,} topics. /reset clears the conversation, /exit quits.")
    state = {"turns": [], "rest": []}
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message in ("/exit", "exit"):
            break
        if message == "/reset":
            state = {"turns": [], "rest": []}
        elif message:
            text, source = answer(model, tok, message, state, pages)
            print(f"NOVA: {text}   [{source}]")
    print("\nPhir milenge!")


if __name__ == "__main__":
    main()
