"""CPU checks for the learned parameters in Section 3.5.5 and the saved validation sweeps."""

import json
import math
import statistics
import unittest
from pathlib import Path

import torch
from torch import nn

import finetune
import layers
import revision_runs
import sensitivity
import tables

RESULTS = Path(__file__).parent / "results"


class DerivativeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_exact_scale_derivative_changes_only_scale_gradient(self):
        dense = nn.Linear(8, 4)
        projection = layers.HadamardBlocks(8, 3, "cpu")
        base = layers.HypersphereLinear(dense, projection)
        exact = sensitivity.ExactScales(dense, projection)
        exact.D = nn.Parameter(exact.D)
        x = torch.randn(2, 3, 8, requires_grad=True)
        output = exact(x)
        upstream = torch.randn_like(output)
        reference = base(x)
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        gx, gw, gd = torch.autograd.grad(output, (x, dense.weight, exact.D), upstream)
        ref_x, ref_w = torch.autograd.grad(reference, (x, dense.weight), upstream)
        torch.testing.assert_close(gx, ref_x)
        torch.testing.assert_close(gw, ref_w)
        norm = x.norm(dim=-1, keepdim=True)
        sine = torch.sin(exact.estimate(x / norm) * math.pi / 2)
        torch.testing.assert_close(gd, (upstream * norm * sine).sum((0, 1)))

    def test_scale_derivatives_use_identical_weight_clipping(self):
        weight, scale = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(1))
        for variant in ("surrogate", "exact", "learned"):
            weight.grad, scale.grad = torch.tensor([3.0, 4.0]), torch.tensor([12.0])
            finetune.clip_gradients(variant, [weight], [weight, scale])
            norm = 13.0 if variant == "learned" else 5.0
            torch.testing.assert_close(weight.grad, torch.tensor([3.0, 4.0]) / norm)
            torch.testing.assert_close(
                scale.grad, torch.tensor([12.0 / norm if variant == "learned" else 12.0])
            )

    def test_step_gradients_at_and_beyond_both_clipping_limits(self):
        for b in tables.BITS:
            h = 2 ** (b - 1)
            v = torch.tensor([[-h - 1, -h, -0.25, 0, 0.25, h, h + 1]])
            w = (2 * v).requires_grad_()
            step = torch.tensor([2.0], requires_grad=True)
            quantized = sensitivity.LearnedStep.apply(w, step, b)
            grad = torch.arange(1.0, 8.0).view(1, -1)
            quantized.backward(grad)
            q = torch.tensor([[0.5 - h, 0.5 - h, -0.5, 0.5, 0.5, h - 0.5, h - 0.5]])
            torch.testing.assert_close(quantized, q * 2)
            # The weight derivative passes through at -h and stops at +h.
            torch.testing.assert_close(w.grad, torch.tensor([[0.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0]]))
            dq = q.clone()
            dq[:, 1:5] -= v[:, 1:5]
            torch.testing.assert_close(step.grad, (grad * dq).sum(1) / math.sqrt(w.shape[-1] * (h - 0.5)))

    def test_rotated_weights_require_rotated_inputs(self):
        rotation = layers.HadamardBlocks(8, 1, "cpu")
        layer = layers.ScalarLinear(nn.Linear(8, 4), 1, rotation)
        with self.assertRaisesRegex(ValueError, "same rotation"):
            sensitivity.ScalarVariant(layer, learn=True, quantize_inputs=False)

    def test_unrotated_variant_quantizes_inputs_and_trains_gain(self):
        x = torch.randn(2, 8)
        for b in tables.BITS:
            layer = layers.ScalarLinear(nn.Linear(8, 4), b)
            variant = sensitivity.ScalarVariant(layer, learn=True, quantize_inputs=True)
            xq, _ = layers.round_scalar(x, b, layers.INPUT_FRACTIONS)
            wq, _ = layers.round_scalar(layer.weight, b, layers.WEIGHT_FRACTIONS)
            y = variant(x)
            torch.testing.assert_close(y, nn.functional.linear(xq, wq, layer.bias))
            y.sum().backward()
            torch.testing.assert_close(variant.gain.grad, (xq @ wq.T).sum())


class SavedResultsTest(unittest.TestCase):
    def test_completed_cells_and_selection(self):
        rows = tables.variant_rows(RESULTS)
        fp = json.loads((RESULTS / "baseline.json").read_text())["test"]
        expected = {
            "exact": [(3.573, 0.011), (2.135, 0.002), (1.717, 0.001), (1.343, 0.001)],
            "scalar-lsq": [(6.216, 0.041), (1.738, 0.004), (1.272, 0.002), (1.0411, 0.0008)],
            "rotated-lsq": [(3.351, 0.015), (1.392, 0.001), (1.139, 0.001), (1.0043, 0.0004)],
        }
        for method, cells in expected.items():
            for b, target in zip(tables.BITS, cells):
                selected = tables.learned_cell(rows, method, b)
                self.assertEqual(sorted(r["seed"] for r in selected), [1337, 1338, 1339])
                values = [r["test"] / fp for r in selected]
                digits = 4 if b == 6 and method != "exact" else 3
                self.assertEqual(
                    (round(statistics.mean(values), digits), round(statistics.stdev(values), digits)), target
                )
        commands = list(revision_runs.commands(RESULTS))
        self.assertEqual(len(commands), len(set(commands)))
        self.assertTrue(any("--variant scalar-lsq --b 3" in c for c in commands))

    def test_surrogate_selection_requires_sweep_and_matched_seeds(self):
        rows = tables.variant_rows(RESULTS)
        matched = [r for r in rows if r["method"] == "surrogate"]
        self.assertEqual(len(matched), 8)
        selected = tables.learned_cell(rows, "surrogate", 1)
        self.assertEqual(sorted(r["seed"] for r in selected), [1337, 1338, 1339])
        chosen = min((r for r in matched if r["seed"] == 1337), key=lambda r: (r["val_b"], r["mult"]))
        self.assertEqual({r["mult"] for r in selected}, {chosen["mult"]})
        for r in matched:
            self.assertFalse(tables.learned_cell([x for x in rows if x is not r], "surrogate", 1))
        commands = list(revision_runs.commands(RESULTS))
        self.assertEqual(sum("--variant surrogate " in c for c in commands), 8)
        self.assertFalse(any("--variant learned " in c for c in commands))

    def test_incomplete_sweep_does_not_produce_a_cell(self):
        rows = tables.variant_rows(RESULTS)
        self.assertFalse(tables.learned_cell([r for r in rows if r["seed"] != 1339], "exact", 2))
        self.assertFalse(tables.learned_cell([r for r in rows if r["mult"] != 10], "exact", 1))
        self.assertFalse(tables.learned_cell([r for r in rows if r["lr"] <= 0.001], "scalar-lsq", 1))
        with self.assertRaises(ValueError):
            tables.learned_cell(rows + rows, "scalar-lsq", 1)


if __name__ == "__main__":
    unittest.main()
