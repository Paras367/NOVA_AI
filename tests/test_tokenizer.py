"""Usage: python -m unittest tests.test_tokenizer -v"""
import tempfile
import unittest
from pathlib import Path

from tokenizer.bpe_tokenizer import BPETokenizer
from tools.get_corpus import clean

TEXT = "the cat sat on the mat. the hat is on the cat. " * 50
TRICKY = ["Hello, World!", "नमस्ते दुनिया", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "for i in range(5):\n    print(i)", "😀 zyxq 9000", ""]


class Tokenizer(unittest.TestCase):
    def setUp(self):
        self.tok = BPETokenizer.train(TEXT, 300, log=lambda *_: None)

    def test_round_trip_even_on_unseen_text(self):
        for text in TRICKY:
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_merges_shorten_common_words(self):
        self.assertLess(len(self.tok.encode("the cat")), len("the cat"))

    def test_special_tokens_only_when_asked(self):
        self.assertEqual(self.tok.encode("<eos>", specials=True), [self.tok.special["<eos>"]])
        self.assertGreater(len(self.tok.encode("<eos>")), 1)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as folder:
            self.tok.save(Path(folder) / "t.json")
            self.assertEqual(BPETokenizer.load(Path(folder) / "t.json").encode(TEXT), self.tok.encode(TEXT))


class WikiCleaning(unittest.TestCase):
    def test_markup_removed(self):
        wiki = ("{{Infobox|a={{x}}}}\n== Head ==\n'''Water''' is a [[chemical compound|compound]] found all over "
                "the planet [[Earth]].<ref>source</ref>\n[[Category:Liquids]]")
        self.assertEqual(clean(wiki), "Water is a compound found all over the planet Earth.")


if __name__ == "__main__":
    unittest.main()
