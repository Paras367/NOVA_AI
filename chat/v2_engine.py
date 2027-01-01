"""R7: the v2 model inside main.py, together with memory, encyclopedia, tools and optional helpers.
Order: your own lines, maths/encyclopedia, saved web study, Cohere/online (if on), then the model."""
import re

from chat import brain, mind, web
from tokenizer.bpe_tokenizer import BPETokenizer
from tools import chat_v2
from utils.config import ROOT

PRIVATE = re.compile(r"\b(my|i|i'm|me)\b", re.I)
SELF = re.compile(r"\b(my|i|me|you|your)\b", re.I)
UNSURE = "I don't have that in my encyclopedia. Try 'online on', 'cohere on' or /teach."


def load():
    """None if the v2 model is not there, so the old chat keeps working."""
    found = chat_v2.load("v2chat")
    path = ROOT / "tokenizer" / "bpe_4000.json"
    if not found or not path.exists():
        return None
    print("Opening your offline encyclopedia...")
    return {"model": found[0], "name": found[1], "tok": BPETokenizer.load(path),
            "pages": chat_v2.load_encyclopedia()}


def new_state():
    return {"turns": [], "rest": []}


def personal_pair(message):
    everything, public = brain.load_pairs(), brain.load_pairs(private=False)
    return brain.find_pair(message, {k: v for k, v in everything.items() if public.get(k) != v})


def respond(message, session):
    """Returns (answer, source)."""
    engine, state = session["v2"], session["v2state"]
    pair = personal_pair(message)
    if pair:
        # remember this turn too, so a later "what is my name?" can see it
        state["turns"] = (state["turns"] + [(message, pair[1])])[-6:]
        return pair[1], "personal"
    if message.lower().strip(" .!") in ("yes", "haan") and session.get("offer") and session["online"]:
        item, problem = web.study(session.pop("offer"))
        return (web.describe(item, session), "web") if item else (problem, "")

    plain = message.lower().strip("?.! ")
    asked = chat_v2.ASK.match(plain)
    topic = plain[asked.end():] if asked else plain
    factual = bool(asked) and not SELF.search(topic)
    local = brain.calculate(message) is not None or (plain in chat_v2.MORE and state["rest"]) \
        or chat_v2.look_up(message, engine["pages"]) is not None
    if not local:
        learnt = web.recall(topic)
        if learnt:
            return web.describe(learnt, session), "learnt online"
        small = plain in chat_v2.SMALL_TALK or plain in ("nothing", "great", "nice") or bool(SELF.search(plain))
        if not asked and not small and len(plain.split()) <= 2:
            factual = True      # a lone unknown word like "banana" is a topic, not chat
        problem = ""
        if session["cohere"] and not small:
            answer, source = mind.blend(message, session["shared"])
            if answer:
                return answer, source
            problem = source + ". "
        if factual:
            if session["online"]:
                item, why = web.study(topic)
                return (web.describe(item, session), "web") if item else (why, "")
            return problem + UNSURE, ""
    text, source = chat_v2.answer(engine["model"], engine["tok"], message, state, engine["pages"])
    # Anything about you stays private: it is never passed on to Cohere
    return text, "personal" if source == "model" and PRIVATE.search(message) else source
