"""Engineering tests: privacy, offline, API failure, tools. All must pass.
Usage: python -m unittest tests.test_engine -v
Works in a temporary folder with a random tiny model; your files are not touched."""
import json
import socket
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from chat import agent, brain, chat, cohere_link, mind, personal, web
from model.transformer import NovaModel
from tokenizer.byte_tokenizer import ByteTokenizer

SECRET = "Zorblax lives at 12 Mango Lane."


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.raw = root / "raw"
        self.raw.mkdir()
        (self.raw / "facts.txt").write_text("Mango trees give sweet fruit in summer.\n", encoding="utf-8")
        for target, name, value in [(brain, "RAW", self.raw), (brain, "PROCESSED", root),
                                    (personal, "PATH", root / "memory" / "personal.jsonl"),
                                    (personal, "enabled", True), (personal, "share_with_cohere", False),
                                    (web, "KNOWLEDGE", root / "knowledge.jsonl"), (mind, "CACHE", root / "c.jsonl"),
                                    (agent, "WORKSPACE", root / "ws"), (agent, "STATE", root / "ws" / "s.json")]:
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        model = NovaModel(256, 1, 2, 32, 64, 0.0)
        gen = {"temperature": 0, "top_k": 0, "top_p": 1, "max_new_tokens": 8}
        self.session = {"model": model, "tokenizer": ByteTokenizer(), "gen": gen, "name": None, "keep": 0,
                        "raw": False, "online": False, "cohere": False, "history": [], "shared": []}


class Privacy(Base):
    def test_teaching_stays_out_of_training_data(self):
        brain.teach("Where does Zorblax live?", SECRET)
        self.assertEqual(list(self.raw.glob("*.jsonl")), [])
        self.assertEqual(chat.respond("Where does Zorblax live?", self.session), (SECRET, "personal"))

    def test_memory_off_forgets_it(self):
        brain.teach("Where does Zorblax live?", SECRET)
        personal.enabled = False
        self.assertNotIn(SECRET, chat.respond("Where does Zorblax live?", self.session)[0])

    def test_cohere_never_receives_personal_text(self):
        brain.teach("Where does Zorblax live?", SECRET)
        chat.remember_for_cohere(self.session, "where", SECRET, "personal")
        chat.remember_for_cohere(self.session, "show notes", SECRET, "tool: show_notes")
        sent = []

        def fake(path, body):
            sent.append(json.dumps(body))
            return {"results": []} if path == "rerank" else {"message": {"content": [{"type": "text", "text": "ok"}]}}

        with mock.patch.object(cohere_link, "_post", fake):
            mind.blend("Tell me about mango trees", self.session["shared"])
        self.assertTrue(sent)
        self.assertNotIn("Zorblax", " ".join(sent))


class Offline(Base):
    def test_no_network_needed(self):
        with mock.patch.object(socket, "socket", side_effect=AssertionError("network used")):
            for message in ("25*4", "Tell me about mango trees", "something never seen"):
                self.assertTrue(chat.respond(message, self.session)[0])


class ApiFailure(Base):
    def test_errors_are_handled(self):
        errors = [urllib.error.HTTPError("u", 401, "no", {}, None), urllib.error.HTTPError("u", 429, "slow", {}, None),
                  TimeoutError("slow"), ValueError("bad reply")]
        self.session["cohere"] = True
        for error in errors:
            with self.subTest(error=repr(error)), mock.patch.object(cohere_link, "_post", side_effect=error):
                self.assertIsNone(mind.blend("hello there", [])[0])
                self.assertTrue(chat.respond("Tell me about mango trees", self.session)[0])


class Tools(Base):
    def test_maths(self):
        self.assertEqual(brain.calculate("2+2*7"), "16")
        self.assertIsNone(brain.calculate("__import__('os')"))

    def test_files_stay_in_workspace(self):
        for name in ("../main.py", "C:\\secret.txt", ".env"):
            self.assertIsNone(agent.safe_file(name))


if __name__ == "__main__":
    unittest.main()
