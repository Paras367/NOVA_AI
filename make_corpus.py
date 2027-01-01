"""Builds NOVA's story text from word lists.  Usage: python make_corpus.py
Written by this script, so it is free to use. Same seed, same file."""
import random
from pathlib import Path

NAMES = ["Aman", "Simran", "Ravi", "Meera", "Paras", "Gurpreet", "Anita", "Kabir", "Neha", "Arjun"]
PEOPLE = ["the farmer", "the teacher", "a little girl", "a young boy", "the doctor", "the shopkeeper",
          "my grandmother", "the chai seller", "a student", "the gardener"]
PLACES = ["the village", "the school", "the market", "the garden", "the river", "the library",
          "the field", "the station", "the park", "the old temple"]
TIMES = ["One morning", "One evening", "On Sunday", "After lunch", "During the rains", "On a winter day"]
THINGS = {  # thing: what people do with it
    "a book": ["read", "opened", "shared"], "a mango": ["ate", "washed", "shared"],
    "a kite": ["flew", "made", "fixed"], "a letter": ["wrote", "read", "posted"],
    "a small plant": ["planted", "watered", "protected"], "a cup of tea": ["made", "drank", "served"],
    "an old bicycle": ["cleaned", "fixed", "rode"], "a clay pot": ["filled", "painted", "carried"],
}
FEELINGS = ["happy", "proud", "calm", "excited", "thankful", "curious"]
REASONS = ["the work was finished", "a friend came to help", "the sun was shining",
           "it was a good day", "there was something new to learn", "everyone was smiling"]
LESSONS = ["Small steps can lead to big changes.", "Patience makes hard work easier.",
           "Sharing brings people closer.", "Every day teaches something new.", "Kind words cost nothing."]
ENDINGS = ["went home", "sat under a tree", "told the whole family", "helped a neighbour", "rested for a while"]


def story(r):
    who = r.choice(NAMES + PEOPLE)
    place, thing = r.choice(PLACES), r.choice(list(THINGS))
    first, second = r.sample(THINGS[thing], 2)
    friend = r.choice([n for n in NAMES if n != who])
    cap = who[0].upper() + who[1:]
    lines = [f"{r.choice(TIMES)}, {who} went to {place}.",
             f"There {who} {first} {thing}.",
             f"Then {friend} came and {second} it too.",
             f"{cap} felt {r.choice(FEELINGS)} because {r.choice(REASONS)}."]
    if r.random() < 0.7:
        lines.append(f"Later, {who} {r.choice(ENDINGS)}.")
    if r.random() < 0.5:
        lines.append(r.choice(LESSONS))
    return " ".join(lines)


def main(size_mb=3.0, seed=7):
    r = random.Random(seed)
    folder = Path(__file__).resolve().parent / "data" / "writer"
    folder.mkdir(parents=True, exist_ok=True)
    parts, total = [], 0
    while total < size_mb * 1024 * 1024:
        parts.append(story(r))
        total += len(parts[-1]) + 1
    (folder / "stories.txt").write_text("\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(parts):,} stories to data/writer/stories.txt ({total / 1024 ** 2:.1f} MB)")


if __name__ == "__main__":
    main()
