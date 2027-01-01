"""Builds the encyclopedia from real article titles.  Usage: python tools/build_index.py
Reads the Simple English Wikipedia file you already downloaded (CC BY-SA 4.0). No internet."""
import bz2
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.get_corpus import clean
from utils.config import PROCESSED, ROOT, utf8_console


def main():
    utf8_console()
    dump = ROOT / "data" / "corpus" / "simplewiki.xml.bz2"
    if not dump.exists():
        sys.exit("data/corpus/simplewiki.xml.bz2 is missing. Run tools/get_corpus.py again.")
    pages, redirects, count = {}, {}, 0
    with bz2.open(dump) as stream:
        for _, element in ET.iterparse(stream):
            if element.tag.rsplit("}", 1)[-1] != "page":
                continue
            fields = {child.tag.rsplit("}", 1)[-1]: child for child in element.iter()}
            if fields["ns"].text == "0":
                title = fields["title"].text.lower()
                if "redirect" in fields:
                    redirects[title] = fields["redirect"].get("title", "").lower()
                else:
                    text = clean(fields["text"].text or "").replace("\n", " ")
                    text = re.sub(r"\s*\(\s*[;,]?\s*\)", "", text)
                    if len(text) >= 60:
                        pages[title] = re.split(r"(?<=[.!?])\s+", text)[:6]
                count += 1
                if count % 20000 == 0:
                    print(f"  read {count:,} pages")
            element.clear()
    # "Mango (fruit)" also answers to "mango", unless a page already owns that name
    for title in list(pages):
        short = re.sub(r"\s*\(.*\)$", "", title)
        if short != title:
            redirects.setdefault(short, title)
    aliases = {a: t for a, t in redirects.items() if t in pages and a not in pages}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "encyclopedia.json").write_text(json.dumps({"pages": pages, "aliases": aliases}, ensure_ascii=False),
                                                 encoding="utf-8")
    print(f"Done: {len(pages):,} articles and {len(aliases):,} other names.")


if __name__ == "__main__":
    main()
