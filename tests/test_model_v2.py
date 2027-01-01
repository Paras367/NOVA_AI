"""Usage: python -m unittest tests.test_model_v2 -v"""
import json
import unittest

import torch

from model.nova2 import Nova2
from model.transformer import NovaModel
from utils.checkpoint import latest_checkpoint, load_checkpoint
from utils.config import ROOT

SMALL = dict(vocab_size=50, n_layers=2, n_heads=2, embed_dim=32, context_length=16, dropout=0.0)


class ModelV2(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = Nova2(**SMALL).eval()
        self.ids = torch.randint(1, 50, (1, 10))

    def test_cannot_see_future(self):
        changed = self.ids.clone()
        changed[0, 6:] = (changed[0, 6:] % 49) + 1
        self.assertTrue(torch.allclose(self.model(self.ids)[0][0, :6], self.model(changed)[0][0, :6], atol=1e-5))

    def test_cache_gives_same_answer(self):
        full = self.model(self.ids)[0]
        first, _, past = self.model(self.ids[:, :6])
        parts = [first]
        for i in range(6, 10):
            logits, _, past = self.model(self.ids[:, i:i + 1], past=past)
            parts.append(logits)
        self.assertTrue(torch.allclose(full, torch.cat(parts, 1), atol=1e-4))

    def test_padding_changes_nothing(self):
        left = torch.cat([torch.zeros(1, 4, dtype=torch.long), self.ids], 1)
        logits = self.model(left, pad_id=0)[0]
        self.assertTrue(torch.isfinite(logits).all())
        right = torch.cat([self.ids, torch.zeros(1, 4, dtype=torch.long)], 1)
        self.assertTrue(torch.allclose(self.model(right, pad_id=0)[0][:, :10], self.model(self.ids)[0], atol=1e-4))

    def test_generation_runs_past_context_and_stops_at_eos(self):
        self.assertEqual(len(self.model.generate([1, 2], 40)), 40)
        first = self.model.generate([1, 2], 1, temperature=0)[0]
        self.assertEqual(self.model.generate([1, 2], 40, temperature=0, eos_id=first), [])

    def test_full_size_and_loss(self):
        config = json.loads((ROOT / "config" / "model_v2.json").read_text())["model"]
        model = Nova2(**config)
        self.assertGreater(model.count_parameters(), 5_000_000)
        ids = torch.randint(5, 4000, (2, 32))
        targets = torch.randint(5, 4000, (2, 32))
        self.assertAlmostEqual(model(ids, targets)[1].item(), 8.3, delta=0.6)   # near ln(4000)


class OldModel(unittest.TestCase):
    def test_old_checkpoint_still_loads(self):
        path = latest_checkpoint("finetune")
        if not path:
            self.skipTest("no old checkpoint")
        state = load_checkpoint(path)
        NovaModel(**state["model_config"]).load_state_dict(state["model"])


if __name__ == "__main__":
    unittest.main()
