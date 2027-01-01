"""Gets Simple English Wikipedia (CC BY-SA 4.0) and turns it into clean text.
Usage: python tools/get_corpus.py --limit-mb 100     Asks before downloading."""
import argparse
import bz2
import json
import re
import shutil
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.config import ROOT, utf8_console
from utils.device import require_disk

URL = "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2"
FOLDER = ROOT / "data" / "corpus"


def clean(wiki):
    text = re.sub(r"<!--.*?-->|<ref[^>/]*/>|<ref[^>]*>.*?</ref>", "", wiki, flags=re.S)
    for pattern in (r"\{\{[^{}]*\}\}", r"\{\|(?:(?!\{\|).)*?\|\}"):   # templates, tables, inside out
        count = 1
        while count:
            text, count = re.subn(pattern, "", text, flags=re.S)
    text = re.sub(r"\[\[(?:File|Image|Category):(?:[^\[\]]|\[\[[^\]]*\]\])*\]\]", "", text, flags=re.I)
    text = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+( [^\]]*)?\]", r"\1", text)
    text = re.sub(r"<[^>]+>|'{2,}", "", text).replace("&nbsp;", " ")
    # Keep real paragraphs; drop headings, lists and leftover markup
    lines = [l.strip() for l in text.split("\n")]
    lines = [l for l in lines if len(l) > 40 and l[0] not in "=*#:;|!{}" and l.endswith((".", "!", "?"))]
    return "\n".join(re.sub(r"  +", " ", l) for l in lines)


def articles(stream):
    for _, element in ET.iterparse(stream):
        if element.tag.rsplit("}", 1)[-1] != "page":
            continue
        fields = {child.tag.rsplit("}", 1)[-1]: child for child in element.iter()}
        if fields["ns"].text == "0" and "redirect" not in fields:
            yield clean(fields["text"].text or "")
        element.clear()   # keeps RAM low


def download(target):
    require_disk(3)
    if input(f"Download about 300 to 400 MB from\n  {URL}\nContinue? (yes/no): ").strip().lower() != "yes":
        sys.exit("Cancelled.")
    part = target.with_suffix(".part")
    request = urllib.request.Request(URL, headers={"User-Agent": "NovaAI-Study/1.1 (+https://github.com/Paras367)"})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as f:
        shutil.copyfileobj(response, f, 1024 * 1024)
    part.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-mb", type=int, default=100)
    args = parser.parse_args()
    utf8_console()
    FOLDER.mkdir(parents=True, exist_ok=True)
    dump, output = FOLDER / "simplewiki.xml.bz2", FOLDER / "simplewiki.txt"
    if output.exists():
        sys.exit("simplewiki.txt already exists. Rename it first.")
    if not dump.exists():
        download(dump)
    size = count = 0
    with bz2.open(dump) as stream, open(output, "w", encoding="utf-8", newline="\n") as out:
        for text in articles(stream):
            if len(text) < 300:
                continue
            out.write(text + "\n=== DOC ===\n")
            size += len(text.encode("utf-8"))
            count += 1
            if count % 5000 == 0:
                print(f"  {count:,} articles, {size / 1024 ** 2:.0f} MB")
            if size >= args.limit_mb * 1024 ** 2:
                break
    (FOLDER / "sources.json").write_text(json.dumps(
        {"simplewiki.txt": "Simple English Wikipedia, CC BY-SA 4.0, " + URL}, indent=2), encoding="utf-8")
    print(f"Done: {count:,} articles, {size / 1024 ** 2:.0f} MB in data/corpus/simplewiki.txt")


if __name__ == "__main__":
    main()
