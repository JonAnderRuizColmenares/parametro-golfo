"""Verifica los índices y la reanudación a partir del corte HF."""
from pathlib import Path
import tempfile
import unittest

import torch

from .modeling_bretema import BretemaConfig, BretemaLM, pair_indices
from .train import TransitionBank, export, restore_export, fingerprint, batch_rows, STEPS


class MemoryTest(unittest.TestCase):
    def tiny(self):
        return BretemaLM(BretemaConfig(
            width=32, heads=2, layers=2, mlp=64, vocab_size=128,
            pointer=8, experts=4, expert_width=16, adaptive_bank=True,
            double_pair=True, wide_pairs=True, buckets=(131072, 131072), lexical=4))

    def test_hash(self):
        ids = torch.tensor([[16383, 16383, 1, 42, 18, 19, 42, 18]], dtype=torch.int32)
        indices, valid = pair_indices(ids, [131072]*2, True)
        self.assertEqual(valid.tolist(), [[False, True, False, False, True, True, True, True]])
        for i, h in enumerate((2654435761, 2246822519)):
            self.assertTrue(((indices[i] >= 0) & (indices[i] < 131072)).all())
            for j in (1, 4, 5, 6, 7):
                key = int(ids[0, j-1])*16384 + int(ids[0, j])
                self.assertEqual(int(indices[i][0, j]), (key*h % 2**32) // 2**15)
        with self.assertRaises(ValueError):
            BretemaConfig(wide_pairs=True, double_pair=True, buckets=[65536]*2)

    def test_loss_and_prefix(self):
        net = self.tiny()
        x = torch.tensor([[1, 5, 7, 9, 1, 7, 9, 8], [1, 7, 3, 5, 2, 3, 1, 42]])
        loss = net(x[:, :-1], labels=x[:, 1:], row_weights=torch.ones(2))
        loss.backward()
        for table in net.mem:
            self.assertTrue(table.weight.grad.isfinite().all())
            self.assertGreater(float(table.weight.grad.abs().sum()), 0)
        net.eval()
        with torch.no_grad():
            full = net(x).logits
            self.assertAlmostEqual(float(net(x, labels=x).loss), float(loss.detach()), places=5)
            for i in range(1, x.size(1)):
                torch.testing.assert_close(net(x[:, :i]).logits, full[:, :i], rtol=2e-5, atol=2e-5)

    def test_resume_ema_and_bank(self):
        model = self.tiny()
        bank = TransitionBank(8)
        bank.table.random_()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            export(model, out, bank)
            dest = out/"model.safetensors"
            other, target = self.tiny(), TransitionBank(8)
            with self.assertRaises(ValueError):
                restore_export(dest, "0"*64, other, target)
            restore_export(dest, fingerprint(dest), other, target)
            self.assertTrue(torch.equal(target.table, bank.table))
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(other.state_dict()[k], v), k)
            cfg = BretemaConfig.from_pretrained(out, local_files_only=True)
            self.assertTrue(cfg.wide_pairs and cfg.double_pair and cfg.transition_bits == 8)

    def test_all_rows(self):
        for step in range(STEPS):
            first = (40*step) % 500000
            self.assertEqual(batch_rows(step), slice(first, first+40))
        self.assertEqual(40*STEPS-500000, 249600)

    def test_complementary_views(self):
        from .train import lexical_mask, STEPS_PER_PASS, shards
        ids = torch.ones(10, 1000, dtype=torch.long)
        first = lexical_mask(ids, 7, 0, 101)
        other = lexical_mask(ids, 7+STEPS_PER_PASS, 0, 101)
        self.assertTrue(torch.equal(first.flip(-1), other))
        self.assertTrue(((first > 0) | (other > 0)).all())
        self.assertTrue((first.sum(-1) > 0).all())
        self.assertTrue(((first == 0).float().mean((0, 1))-.1).abs().max() < .015)
        self.assertFalse(torch.equal(first, lexical_mask(ids, 7, 1, 101)))
        for world in (1, 2, 4):
            groups = {sl.start % 4: lexical_mask(ids, 7, sl.start % 4, 101)
                      for rank in range(world) for sl in shards(7, rank, world)}
            self.assertEqual(len(groups), 4)
            self.assertTrue(torch.equal(first, groups[0]))

    def test_eval_is_deterministic(self):
        net = self.tiny().eval()
        ids = torch.tensor([[1, 5, 6, 12, 12, 2]])
        with torch.no_grad():
            a = net(ids).logits
            b = net(ids, lexical_mask=torch.zeros(1, 6, 2), residual_drop=.99).logits
            torch.testing.assert_close(a, b, atol=0, rtol=0)
