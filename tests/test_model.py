import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import GPT, Bigram, GPTConfig, generate, loss_from
from tokenizer import CharTokenizer
from train import get_batch, split

TEXT = (ROOT / "data" / "input.txt").read_text(encoding="utf-8")


def small_gpt():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=4, n_embd=32)).eval()


class ModelTest(unittest.TestCase):
    def test_tokenizer_round_trip_on_all_text(self):
        tok = CharTokenizer.from_text(TEXT)
        self.assertEqual(tok.decode(tok.encode(TEXT)), TEXT)
        self.assertEqual(len(tok.encode("কি")), 2)

    def test_split_loses_nothing(self):
        train, val = split(TEXT)
        self.assertEqual(len(train) + len(val), len(TEXT))
        self.assertAlmostEqual(len(val) / len(TEXT), 0.1, places=2)

    def test_targets_are_the_next_character(self):
        x, y = get_batch(torch.arange(100), 8, 4, "cpu")
        self.assertTrue(torch.equal(y, x + 1))

    def test_output_shapes(self):
        idx = torch.randint(50, (3, 16))
        self.assertEqual(small_gpt()(idx).shape, (3, 16, 50))
        self.assertEqual(Bigram(50)(idx).shape, (3, 16, 50))

    def test_no_looking_ahead(self):
        model, idx = small_gpt(), torch.randint(50, (1, 16))
        changed = idx.clone()
        changed[0, 10:] = (changed[0, 10:] + 1) % 50
        a, b = model(idx), model(changed)
        self.assertTrue(torch.allclose(a[0, :10], b[0, :10], atol=1e-6))
        self.assertFalse(torch.allclose(a[0, 10:], b[0, 10:], atol=1e-3))

    def test_uses_older_characters(self):
        model, idx = small_gpt(), torch.randint(50, (1, 16))
        changed = idx.clone()
        changed[0, 0] = (changed[0, 0] + 1) % 50
        self.assertFalse(torch.allclose(model(idx)[0, -1], model(changed)[0, -1], atol=1e-6))

    def test_untrained_loss_is_a_random_guess(self):
        idx, targets = torch.randint(50, (32, 16)), torch.randint(50, (32, 16))
        self.assertAlmostEqual(loss_from(small_gpt()(idx), targets).item(), math.log(50), delta=0.15)

    def test_generate_goes_past_the_block_size(self):
        self.assertEqual(generate(small_gpt(), torch.zeros(1, 1, dtype=torch.long), 30).shape, (1, 31))


if __name__ == "__main__":
    unittest.main()
