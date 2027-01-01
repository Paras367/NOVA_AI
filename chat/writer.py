"""NOVA's writing desk: summaries and fresh sentences from what it has read.
The new sentences come from a word chain built on the spot, no training. They can be wrong."""
import random
import re
from collections import Counter

from chat import brain, web


def stem(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def related_sentences(topic):
    wanted = {stem(w) for w in brain.key_of(topic).split()}
    everything = [s for s, _ in brain.sentences()]
    everything += [s for i in web.items() for s in re.split(r"(?<=[.!?।])\s+", i["text"])]
    return [s for s in dict.fromkeys(everything) if wanted & {stem(w) for w in brain.words_of(s)}]


def summarise(topic, count=3):
    found = related_sentences(topic)
    if not found:
        return None
    common = Counter(w for s in found for w in brain.words_of(s) if len(w) > 3)
    score = lambda s: sum(common[w] for w in brain.words_of(s) if len(w) > 3) / (len(s.split()) + 5)
    best = set(sorted(found, key=score, reverse=True)[:count])
    return " ".join(s for s in found if s in best)


def compose(topic, count=3):
    """Joins pieces of different sentences wherever two words match."""
    found = related_sentences(topic)
    if len(found) < 4:
        return None
    chain, starts = {}, []
    for sentence in found:
        words = sentence.split()
        if len(words) > 2:
            starts.append((words[0], words[1]))
            for a, b, c in zip(words, words[1:], words[2:]):
                chain.setdefault((a.lower(), b.lower()), []).append(c)
    made = []
    for _ in range(600):
        if not starts or len(made) == count:
            break
        words = list(random.choice(starts))
        while len(words) < 30 and words[-1][-1] not in ".!?।":
            options = chain.get((words[-2].lower(), words[-1].lower()))
            if not options:
                break
            words.append(random.choice(options))
        text = " ".join(words)
        copied = any(text in s for s in found)
        if text[-1] in ".!?।" and len(words) >= 6 and not copied and text not in made:
            made.append(text)
    return " ".join(made) or None
