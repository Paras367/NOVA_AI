"""Finds what you are asking about, and compares two sentences.
Word matching and counting: useful, but not true understanding."""
import math
import re
from collections import Counter

from chat import brain
from utils.config import RAW

ASKING = r"^(?:who is|who are|what is|what are|what's|tell me about|do you know about|do you know|explain|define)\s+"
NEGATIONS = {"not", "no", "never", "cannot", "can't", "don't", "isn't", "नहीं", "ਨਹੀਂ"}
COMMON = brain.FILLERS | brain.QUESTION_WORDS | {"and", "or", "it", "on", "for", "with", "was", "be", "this", "that"}


def topic_of(message):
    """'Who is Paras Dhiman?' -> 'paras dhiman'"""
    text = message.strip().lower().rstrip("?.!। ")
    text = re.sub(ASKING, "", text)
    text = re.sub(r"\s+(?:क्या है|कौन है|ਕੀ ਹੈ|ਕੌਣ ਹੈ)$", "", text)
    return text.strip()


def keywords(text):
    return [w for w in brain.words_of(text) if w not in COMMON and w not in NEGATIONS]


def cosine(a, b):
    top = sum(a[k] * b[k] for k in a)
    bottom = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return top / bottom if bottom else 0.0


def trigrams(words):
    text = f" {' '.join(words)} "
    return Counter(text[i:i + 3] for i in range(len(text) - 2))


def subject_area(words):
    """Which of your data files talks most like this sentence?"""
    scores = {}
    for path in RAW.glob("*.txt"):
        seen = set(brain.words_of(path.read_text(encoding="utf-8-sig")))
        scores[path.stem] = sum(w in seen for w in words)
    best = max(scores, key=scores.get, default=None)
    return best if best and scores[best] else "not in my notes"


def compare(first, second):
    a, b = keywords(first), keywords(second)
    shared = sorted(set(a) & set(b))
    score = (cosine(Counter(a), Counter(b)) + cosine(trigrams(a), trigrams(b))) / 2
    verdict = "about the same thing" if score > 0.6 else "related" if score > 0.25 or shared else "different topics"
    lines = [f"Sentence 1 talks about: {', '.join(a) or '-'}   (area: {subject_area(a)})",
             f"Sentence 2 talks about: {', '.join(b) or '-'}   (area: {subject_area(b)})",
             f"Common words: {', '.join(shared) or 'none'}",
             f"Word match: {score:.0%}, so they look {verdict}."]
    negated = [bool(NEGATIONS & set(brain.words_of(s))) for s in (first, second)]
    if negated[0] != negated[1] and shared:
        lines.append("Careful: one says 'not' and the other doesn't, so they may disagree.")
    return "\n      ".join(lines)
