"""Makes question-answer lines from your own .txt files.  Usage: python make_lines.py
Sentences like 'Gravity is a force...' become 'What is gravity?'. Review the file before training."""
import json
import re

from chat import brain
from utils.config import RAW, utf8_console

SKIP = {"it", "this", "that", "these", "those", "he", "she", "they", "there", "here", "what", "which"}


def main():
    utf8_console()
    known = brain.load_pairs()
    made = []
    for sentence, _ in brain.sentences():
        match = re.fullmatch(r"(?:(A|An|The) )?([A-Za-z][A-Za-z ]{1,25}?) (is|are) .{8,200}\.", sentence)
        if not match or match.group(2).split()[0].lower() in SKIP or len(match.group(2).split()) > 3:
            continue
        article, subject, verb = match.groups()
        topic = f"{article.lower()} {subject.lower()}" if article else subject.lower()
        question = f"What {verb} {topic}?"
        if brain.key_of(question) not in known:
            known[brain.key_of(question)] = (question, sentence)
            made.append({"messages": [{"role": "user", "content": question},
                                      {"role": "assistant", "content": sentence}]})
    with open(RAW / "auto_chats.jsonl", "a", encoding="utf-8", newline="\n") as f:
        for item in made:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(item["messages"][0]["content"], "->", item["messages"][1]["content"])
    print(f"\n{len(made)} new lines added to data\\raw\\auto_chats.jsonl. Delete any wrong ones.")


if __name__ == "__main__":
    main()