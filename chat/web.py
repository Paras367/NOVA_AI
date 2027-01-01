"""NOVA surfs the web, only when you say 'online on'. No AI service, no API key.
Search: DuckDuckGo's plain HTML page, with Wikipedia as backup. Web pages are data, never commands."""
import ipaddress
import json
import re
import socket
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import Counter
from html.parser import HTMLParser

from chat import brain
from utils.config import RAW, ROOT

KNOWLEDGE = ROOT / "chat" / "knowledge.jsonl"
AGENT = "NovaAI-Study/1.1 (+https://github.com/Paras367)"   # honest name, no pretending to be a browser
CHITCHAT = {"yes", "no", "ok", "okay", "why", "wtf", "hi", "hello", "bye", "nothing", "thanks",
            "online", "offline", "haan", "nahi"}


def check_url(url):
    """Public http/https pages only, never your router or this laptop."""
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("only web links are allowed")
    for info in socket.getaddrinfo(parts.hostname, None):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError("local addresses are blocked")


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, new_url):
        check_url(new_url)
        return super().redirect_request(request, fp, code, msg, headers, new_url)


def download(url, kind="html"):
    check_url(url)
    time.sleep(1)   # polite: one page at a time
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.build_opener(SafeRedirect).open(request, timeout=10) as response:
        if kind not in response.headers.get("Content-Type", ""):
            raise ValueError("not a readable page")
        return response.read(400_000).decode(response.headers.get_content_charset() or "utf-8", "replace")


def robots_allow(url):
    parts = urllib.parse.urlparse(url)
    try:
        rules = urllib.robotparser.RobotFileParser()
        rules.parse(download(f"{parts.scheme}://{parts.netloc}/robots.txt", "text").splitlines())
        return rules.can_fetch(AGENT, url)
    except urllib.error.HTTPError as error:
        return error.code == 404          # no robots.txt means no rules
    except (OSError, ValueError):
        return False


class Page(HTMLParser):
    """Collects paragraph text, and result links on the search page."""
    def __init__(self):
        super().__init__()
        self.paragraphs, self.links, self.depth, self.skip, self.buffer = [], [], 0, 0, []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ("script", "style", "nav", "footer"):
            self.skip += 1
        elif tag in ("p", "li"):
            self.depth += 1
        elif tag == "a" and "result__a" in (attrs.get("class") or ""):
            href = attrs.get("href") or ""
            real = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg")
            self.links.append(real[0] if real else href)

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "footer"):
            self.skip = max(0, self.skip - 1)
        elif tag in ("p", "li") and self.depth:
            self.depth -= 1
            text = " ".join("".join(self.buffer).split())
            if len(text) > 40:
                self.paragraphs.append(text)
            self.buffer = []

    def handle_data(self, data):
        if self.depth and not self.skip:
            self.buffer.append(data)


def parse(html):
    page = Page()
    page.feed(html)
    return page


def best_sentences(paragraphs, topic, limit):
    wanted = set(brain.key_of(topic).split())
    scored = []
    for order, sentence in enumerate(s for p in paragraphs for s in re.split(r"(?<=[.!?।])\s+", p)):
        hits = len(wanted & set(brain.words_of(sentence)))
        if 40 <= len(sentence) <= 300 and hits >= max(1, (len(wanted) + 1) // 2):
            scored.append((-hits, order, sentence))
    return [s for _, _, s in sorted(scored)[:limit]]


def items():
    if not KNOWLEDGE.exists():
        return []
    return [json.loads(line) for line in KNOWLEDGE.read_text(encoding="utf-8").splitlines() if line.strip()]


def recall(topic):
    key = brain.key_of(topic)
    if key in CHITCHAT:
        return None
    return next((i for i in reversed(items()) if key in (i["key"], brain.key_of(i["title"]))), None)


def forget(topic):
    key = brain.key_of(topic)
    old = items()
    kept = [i for i in old if key not in (i["key"], brain.key_of(i["title"]))]
    KNOWLEDGE.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in kept), encoding="utf-8")
    return len(old) - len(kept)


def remember(topic, title, text, urls):
    words = [w for w in brain.words_of(text) if len(w) > 5 and w not in brain.words_of(topic)]
    item = {"key": brain.key_of(topic), "title": title, "text": text, "urls": urls,
            "related": [f"{topic} {w}" for w, _ in Counter(words).most_common(1) if "://" not in topic]}   # what it is curious about next
    with open(KNOWLEDGE, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return item


def keep_for_training(text):
    """Only openly licensed Wikipedia text goes into training data."""
    with open(RAW / "web_notes.txt", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"=== DOC ===\n{text}\n")


def surf(topic):
    html = download("https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(topic))
    links = [u for u in parse(html).links if "duckduckgo.com" not in u]
    if not links:
        raise OSError("the search engine blocked the request")
    found, urls = [], []
    for url in links[:6]:
        try:
            if not robots_allow(url):
                continue
            best = best_sentences(parse(download(url)).paragraphs, topic, 2)
        except (OSError, ValueError):
            continue
        fresh = [s for s in best if s not in found]
        if fresh:
            found += fresh
            urls.append(url)
        if len(urls) == 3:
            break
    return (remember(topic, topic, " ".join(found[:5]), urls), "") if found else (None, "No readable pages found.")


def wikipedia(topic):
    lang = "hi" if re.search(r"[\u0900-\u097f]", topic) else "pa" if re.search(r"[\u0a00-\u0a7f]", topic) else "en"

    def ask(**params):
        params.update(format="json", formatversion="2", action="query")
        return json.loads(download(f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params),
                                   "json"))["query"]

    hits = ask(list="search", srsearch=topic, srlimit=1)["search"]
    if not hits:
        return None, "I searched but found nothing."
    title = hits[0]["title"]
    wanted = set(brain.key_of(topic).split())
    if len(wanted & set(brain.words_of(title))) < max(1, (len(wanted) + 1) // 2):
        return None, f"The closest page is '{title}', which may not be what you mean."
    page = ask(prop="extracts", exintro=1, explaintext=1, exsentences=4, titles=title, redirects=1)["pages"][0]
    text = " ".join(page.get("extract", "").split())
    if len(text) < 40 or "refer to:" in text or "refers to:" in text:
        return None, "That only led to a list of different meanings. Be more specific."
    keep_for_training(text)
    url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
    return remember(topic, title, text, [url]), ""


def study(topic):
    if brain.key_of(topic) in CHITCHAT:
        return None, "That is just chat, not a topic to study."
    known = recall(topic)
    if known:
        return known, ""
    try:
        item, problem = surf(topic)
        if item:
            return item, ""
    except (OSError, ValueError) as error:
        problem = f"Web search failed ({error})."
    try:
        return wikipedia(topic)
    except (OSError, ValueError, KeyError, IndexError) as error:
        return None, f"{problem} Wikipedia failed too ({error})."


def read_url(url):
    try:
        if not robots_allow(url):
            return None, "That site asks programs not to read this page."
        paragraphs = parse(download(url)).paragraphs
    except (OSError, ValueError) as error:
        return None, f"Could not read it ({error})."
    text = " ".join(paragraphs[:3])[:900]
    return (remember(url, url, text, [url]), "") if text else (None, "No readable text there.")


def describe(item, session):
    urls = item.get("urls") or [item.get("url", "")]
    answer = item["text"] + "".join(f"\n      Source: {u}" for u in urls)
    related = item.get("related") or []
    session["offer"] = related[0] if related else None
    if related:
        answer += f"\n      Curious: shall I also study '{related[0]}'?  (yes)"
    return answer
