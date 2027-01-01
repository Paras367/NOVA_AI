"""NOVA's helpers: plain Python, offline, no training needed.
Jugaad with honesty: every answer says where it came from."""
import ast
import difflib
import json
import operator
import re

from chat import personal
from utils.config import PROCESSED, RAW

FILLERS = {"a", "an", "the", "please", "tell", "now", "nova", "hey"}
QUESTION_WORDS = {"what", "is", "are", "how", "why", "who", "about", "do", "does", "can", "you", "i", "me",
                  "my", "of", "in", "to", "explain", "define", "क्या", "है", "ਕੀ", "ਹੈ"}
PUNCTUATION = str.maketrans("", "", "?!.,।|\"'():;")
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def words_of(text):
    return text.lower().translate(PUNCTUATION).split()


def key_of(text):
    """'What is loop' and 'what is a loop?' get the same key."""
    return " ".join(w for w in words_of(text) if w not in FILLERS)


# ---------- 1. Maths ----------
def calculate(message):
    text = message.lower().strip(" ?=")
    text = re.sub(r"^(what is|what's|calculate|solve)\s+", "", text)
    text = re.sub(r"(?<=\d)\s*[x×]\s*(?=\d)", "*", text).replace("÷", "/")
    if len(text) > 40 or not re.fullmatch(r"[\d\s.+\-*/()]+", text) or not re.search(r"\d\s*\)*\s*[+\-*/]", text):
        return None

    def solve(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -solve(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](solve(node.left), solve(node.right))
        raise ValueError("not allowed")

    try:
        result = solve(ast.parse(text, mode="eval").body)
    except ZeroDivisionError:
        return "Cannot divide by zero."
    except (SyntaxError, ValueError, OverflowError):
        return None
    return f"{result:g}" if isinstance(result, float) else str(result)


# ---------- 2. Taught questions ----------
def load_pairs(private=True):
    """key -> (question, answer). Personal lines are added last, so they win."""
    pairs = {}
    paths = sorted(RAW.glob("*.jsonl"))
    if private and personal.enabled and personal.PATH.exists():
        paths.append(personal.PATH)
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                messages = json.loads(line)["messages"]
                question, answer = messages[0]["content"], messages[1]["content"]
                pairs[key_of(question)] = (question, answer)
            except (ValueError, KeyError, TypeError, IndexError):
                continue
    return pairs


def find_pair(message, pairs):
    """Exact key, then a bare topic ('water' -> 'what is water'), then small typos."""
    key = key_of(message)
    if not key:
        return None
    for candidate in (key, f"what is {key}"):
        if candidate in pairs:
            return pairs[candidate]
    close = difflib.get_close_matches(key, pairs, n=1, cutoff=0.93)
    return pairs[close[0]] if close else None


def was_trained(question, answer):
    """True only if this exact answer was trained, so a newer /teach wins."""
    path = PROCESSED / "chat_train.txt"
    return path.exists() and f"<|user|> {question}\n<|assistant|> {answer}\n<|end|>\n" in path.read_text(encoding="utf-8")


def teach(question, answer):
    personal.add(question, answer)


def is_personal(question):
    return key_of(question) not in load_pairs(private=False) and key_of(question) in load_pairs()


# ---------- 3. Your own notes ----------
def sentences():
    for path in sorted(RAW.glob("*.txt")):
        text = path.read_text(encoding="utf-8-sig").replace("=== DOC ===", "\n")
        for sentence in re.split(r"(?<=[.!?।])\s+|\n+", text):
            # A real sentence ends with punctuation; this skips headings like "The Human Heart"
            if 15 <= len(sentence.strip()) <= 250 and sentence.strip()[-1] in ".!?।":
                yield sentence.strip(), path.name


def search_notes(message):
    """Quotes the best sentence that is really about the topic, or nothing."""
    topic = [w for w in words_of(message) if w not in FILLERS | QUESTION_WORDS]
    if not topic:
        return None
    best = None
    for sentence, source in sentences():
        words = words_of(sentence)
        if all(t in words for t in topic) and topic[0] in words[:3]:
            score = (words.index(topic[0]), len(words))   # starts with the topic, then shortest
            if best is None or score < best[0]:
                best = (score, sentence, source)
    return (best[1], best[2]) if best else None
