"""CPU-only regression checks. No checkpoint or network needed."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import ablations
import data
import direct
import layers
import model
import per_layer
import sensitivity
import train_baseline


class ReproductionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        # Two eight-token windows and the final next-token target.
        cls.tokens = np.arange(17, dtype=np.uint16)
        cls.records = json.loads((ablations.RESULTS / "partial.json").read_text())

    def setUp(self):
        torch.manual_seed(107)
        # Preserve GPT's block names, order, and 1:4 expansion at a much smaller width.
        patches = [
            patch.multiple(model, N_LAYER=2, N_HEAD=2, N_EMBD=8, BLOCK=8, VOCAB=24),
            patch.object(data, "BLOCK", 8),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.fp = model.GPT().eval()

    def test_checkpoint_directory_exists_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoints" / "baseline.pt"
            record = Path(tmp) / "runs" / "baseline.json"

            def train(args, splits):
                self.assertTrue(checkpoint.parent.is_dir())
                return self.fp, 1

            with (
                patch("sys.argv", ["train_baseline.py", "--out", str(checkpoint), "--record", str(record)]),
                patch.object(data, "load", return_value={}),
                patch.object(train_baseline, "train", side_effect=train),
                patch.object(train_baseline, "evaluate", return_value={"test": 1.0}),
                patch("builtins.print"),
            ):
                train_baseline.main()
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(json.loads(record.read_text())["selected_step"], 1)

    def test_baseline_warmup_only(self):
        self.assertEqual(train_baseline.lr_multiplier(step=500, warmup=500, steps=500), 1.0)

    def test_schedules(self):
        sizes = dict(attn_c_attn=3, attn_c_proj=1, mlp_c_fc=4, mlp_c_proj=4)
        weights = {
            f"transformer.h.{block}.{k.replace('_', '.', 1)}": m * 768**2
            for k, m in sizes.items()
            for block in range(12)
        }
        # The schedule includes the 70 exploratory allocation runs.
        self.assertEqual(len(self.records["runs"]), 270)
        for row in self.records["runs"].values():
            widths = {name: ablations.width(row, name) for name in weights}
            self.assertEqual(sum(b > 0 for b in widths.values()), row["layers_replaced"])
            self.assertEqual(sum(weights[n] for n, b in widths.items() if b), row["weights_replaced"])
            self.assertEqual(sum(weights[n] * b for n, b in widths.items()), row["sign_bits"])

    def test_subset_keeps_random_stream(self):
        full, sub = copy.deepcopy(self.fp), copy.deepcopy(self.fp)
        layers.binarize(full, "hadamard", 2, 1337)
        ablations.replace(
            sub, dict(seed=1337, config="mlp", b=2, layers_replaced=4, weights_replaced=1024, sign_bits=2048)
        )
        for n, layer in model.body(sub):
            if ".mlp." in n:
                torch.testing.assert_close(layer.G.signs, full.get_submodule(n).G.signs, rtol=0, atol=0)
            else:
                self.assertIsInstance(layer, torch.nn.Linear)

    def test_fixed_and_rotated(self):
        losses = [self.fp(x, y).item() for x, y in per_layer.windows(self.tokens, "cpu", 2)]
        for construction in ("orthogonal", "hadamard", "hadamard_rotated"):
            row = dict(construction=construction, b=3, seed=1337)
            values = ablations.fixed(copy.deepcopy(self.fp), row, self.tokens, "cpu", 2)
            # Keep the archive field name even for this two-window test.
            self.assertTrue(all(np.isfinite(x) for x in values["per_layer"].values()))
            self.assertAlmostEqual(values["fp_loss_16_windows"], sum(losses) / 2)
            self.assertEqual(len(values["per_layer"]), 8)

    def test_scaled_error_agrees_on_shared_inputs(self):
        row = dict(construction="hadamard", b=1, seed=1337)
        fixed = ablations.fixed(copy.deepcopy(self.fp), row, self.tokens, "cpu", count=2)
        layers.binarize(self.fp, "hadamard", 1, 1337)
        pooled = direct.scaled_error(self.fp, self.tokens, "cpu", windows=2)
        measured = per_layer.errors(self.fp, self.tokens, "cpu", count=2)
        self.assertEqual(pooled, measured["scaled_error"])

        # Only the first projection is guaranteed to see the same inputs in both experiments.
        first = "transformer.h.0.attn.c_attn"
        self.assertEqual(fixed["per_layer"][first], measured["layers"][first]["scaled_error"])

    def test_error_pooling(self):
        layers.binarize(self.fp, "hadamard", 1, 1337)
        result = per_layer.errors(self.fp, self.tokens, "cpu", count=2)
        e, t = map(sum, zip(*result["by_type"].values()))
        self.assertAlmostEqual((e / t) ** 0.5, result["error_after_sin"])

    def test_gradients(self):
        for variant, method in sensitivity.VARIANTS.items():
            net = copy.deepcopy(self.fp)
            if method == "ours":
                layers.binarize(net, "hadamard", 1, 1437)
            else:
                layers.quantize(net, 1, 1437 if method == "rotated" else None)
            extra = sensitivity.configure(net, variant)
            # One tensor per projection for row scales or learned steps.
            # Scalar quantization of both operands also learns an input gain.
            count = len(model.body(net))
            expected = {
                "exact": count,
                "surrogate": count,
                "learned": count,
                "scalar-lsq": 2 * count,
                "weights-only-lsq": count,
                "rotated-lsq": 2 * count,
                "weights-only": 0,
                "recomputed": 0,
            }
            self.assertEqual(len(extra), expected[variant])
            train = [layer.weight for _, layer in model.body(net)] + extra
            net.requires_grad_(False)
            for p in train:
                p.requires_grad_(True)
            x, y = next(per_layer.windows(self.tokens, "cpu", 1))
            net(x, y).backward()
            for p in train:
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            torch.optim.AdamW(train).step()

    def test_paley_pair_identity_and_hadamard_norm(self):
        h = layers.paley12().double()
        x = torch.randn(5, 12, dtype=torch.double)
        plus, minus = x[:, ::2] + x[:, 1::2], x[:, ::2] - x[:, 1::2]
        for row in h:
            pair = torch.where(row[::2] == row[1::2], plus, minus)
            torch.testing.assert_close((pair * row[::2]).sum(-1), x @ row)
        for n in (768, 3072):
            g = layers.HadamardBlocks(n, 1, "cpu")
            x = torch.randn(1, n)
            torch.testing.assert_close(g(x).norm(), n**0.5 * x.norm())


if __name__ == "__main__":
    unittest.main()
