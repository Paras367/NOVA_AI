"""NOVA in your browser, fully on your laptop.  Usage: python nova_web.py
Opens http://127.0.0.1:8000 (only this computer can reach it)."""
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

from chat import agent, brain, chat, v2_engine
from tokenizer.byte_tokenizer import ByteTokenizer
from utils.config import ROOT, load_settings
from utils.device import setup_device

PORT = 8000
HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}


def new_session():
    settings = load_settings()
    setup_device(settings["system"]["threads"])
    v2 = v2_engine.load()
    model = None if v2 else chat.load_model()[0]
    gen = dict(settings["generation"])
    gen["max_new_tokens"] = max(gen["max_new_tokens"], 384)
    return {"model": model, "tokenizer": ByteTokenizer(), "gen": gen, "name": None, "keep": 0, "raw": False,
            "online": False, "cohere": False, "shared": [], "history": [],
            "v2": v2, "v2state": v2_engine.new_state()}


def handle(message, session):
    """Returns a list of [answer, source], the same brain as the terminal chat."""
    if message == "/reset":
        session.update(history=[], shared=[], name=None, v2state=v2_engine.new_state())
        return [["Context cleared.", ""]]
    if message.startswith("/teach "):
        question, sign, answer = message[7:].partition("=")
        if not (sign and question.strip() and answer.strip()):
            return [["Example: /teach who built you? = Paras built me.", ""]]
        brain.teach(question.strip(), answer.strip())
        return [["Saved. I can answer it now.", "personal"]]
    results = agent.run(message, session, chat.respond)
    for answer, source in results:
        if source:
            chat.remember_for_cohere(session, message, answer, source)
    return [[answer, source] for answer, source in results]


class Handler(BaseHTTPRequestHandler):
    session = None

    def send(self, code, body, kind="application/json"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") in HOSTS and self.path == "/":
            self.send(200, (ROOT / "ui" / "index.html").read_text(encoding="utf-8"), "text/html")
        else:
            self.send(404, "{}")

    def do_POST(self):
        # Host and Content-Type checks stop other websites from talking to your NOVA
        length = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("Host") not in HOSTS or self.headers.get("Content-Type") != "application/json" \
                or self.path != "/chat" or not 0 < length <= 8000:
            return self.send(403, "{}")
        try:
            message = str(json.loads(self.rfile.read(length))["message"]).strip()
            replies = handle(message, self.session) if message else []
        except Exception as error:   # show the problem in the page instead of hanging
            replies = [[f"Something went wrong: {error}", ""]]
        self.send(200, json.dumps({"replies": replies}, ensure_ascii=False))

    def log_message(self, *_):
        pass


def main():
    Handler.session = new_session()
    server = HTTPServer(("127.0.0.1", PORT), Handler)
    print(f"NOVA is open at http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    webbrowser.open(f"http://127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nPhir milenge!")


if __name__ == "__main__":
    main()
