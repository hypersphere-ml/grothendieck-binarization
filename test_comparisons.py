"""CPU-only regression checks of the matched decoder, GPTQ and saved measurements."""

import contextlib
import copy
import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import layers
from comparisons import gptq, one_bit, report


class DecoderTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1437)
        self.w = torch.nn.Linear(768, 32)
        self.g = layers.HadamardBlocks(768, 1, "cpu")
        self.x = torch.randn(2, 11, 768)
        self.h = layers.HypersphereLinear(self.w, self.g)
        self.sq = layers.ScalarLinear(self.w, 1, self.g)
        self.dec = one_bit.Extension(self.h)
        self.dec.mode = "native"

    @torch.no_grad()
    def test_reported_endpoints(self):
        for cell, ref in [("1", self.sq), ("4", self.h)]:
            self.dec.cell = cell
            torch.testing.assert_close(self.dec(self.x), ref(self.x), rtol=0, atol=0)

    @torch.no_grad()
    def test_signal_before_bias(self):
        # z is the sign product mean, u = pi*z/2. The scales a and b
        # are the scalar and hypersphere scales defined in one_bit.py.
        norm, _, z, rotated, a, u = self.dec.parts(self.x)
        b = norm * self.h.D
        zs = rotated.sign() @ self.dec.weight_signs.T / self.w.in_features
        expected = {
            "1g": a * zs * (math.pi**2 / 4),
            "2s": a * torch.sin(zs * math.pi / 2) * (2 / math.pi),
            "3": b * u,
            "4r": b * torch.sin(u) * (4 / math.pi**2),
            "1h": a * z,
            "2h": a * torch.sin(u) * (2 / math.pi),
        }
        for cell, value in expected.items():
            self.dec.cell = cell
            torch.testing.assert_close(self.dec(self.x), value + self.w.bias, rtol=1e-5, atol=1e-5)

    @torch.no_grad()
    def test_fixed_inputs(self):
        for cell in ("measure", "bins"):
            self.dec.acc.clear()
            self.dec.cell = cell
            torch.testing.assert_close(self.dec(self.x), self.w(self.x), rtol=0, atol=0)
            if cell == "measure":
                m = self.dec.summary()
                self.assertAlmostEqual(m["3"]["power"] * m["norm_match"] ** 2, m["4"]["power"])
            else:
                # The first field in each cosine bin counts output entries.
                counts = self.dec.acc[0][report.BIN_HEADER :: report.BIN_FIELDS]
                self.assertEqual(counts.sum().item(), self.x.shape[0] * self.x.shape[1] * self.w.out_features)

    def test_all_one_bit_settings_with_small_cpu_model(self):
        # Use all 48 modules. Reduce only the hidden size, sequence length and window count.
        model = one_bit.model
        original_score = one_bit.score
        with (
            patch.multiple(model, N_HEAD=2, N_EMBD=8, BLOCK=8, VOCAB=32),
            patch.object(one_bit, "WINDOW", 8),
            patch.object(torch.cuda, "get_device_name", return_value="cpu"),
            patch.object(one_bit, "score", side_effect=lambda net, tokens, n: original_score(net, tokens, 1)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            net = model.GPT().eval()
            x = torch.randint(32, (9,))
            with patch.object(model, "load", side_effect=lambda *_: copy.deepcopy(net)):
                row = one_bit.evaluate(1437, None, x, x)
            self.assertEqual(row["sq"], row["1"])
            self.assertEqual(row["h"], row["4"])
            self.assertEqual(len(row["bins"]), 48)
            for key in report.full + ["part_" + key for key in report.partial]:
                self.assertTrue(math.isfinite(row[key][0]))

    def test_gptq_against_exact_conditioning(self):
        with contextlib.redirect_stdout(io.StringIO()):
            gptq.test()

    def test_gptq_rejects_invalid_codes(self):
        # A row spanning [0, 7] has unit spacing, so each weight is its own code.
        weights = torch.tensor([[0.0, 7.0]])
        for code in (-1.0, 0.5, 8.0, math.nan):
            with self.subTest(code=code), patch.object(gptq, "project", return_value=torch.tensor([code])):
                with self.assertRaisesRegex(ValueError, "three-bit grid"):
                    gptq.solve(weights, torch.eye(2), groupsize=0)

    def test_gptq_quantizes_all_blocks_and_removes_hooks(self):
        model = one_bit.model
        with (
            patch.multiple(model, N_HEAD=2, N_EMBD=8, BLOCK=8, VOCAB=32),
            tempfile.TemporaryDirectory() as tmp,
        ):
            net = model.GPT().eval()
            stop = Path(tmp) / "STOP"
            tokens = torch.randint(32, (8, 8))
            rows = gptq.quantize_body(net, tokens, group=4, use_gptq=True, stop_file=stop)
            self.assertEqual([row[0] for row in rows], [name for name, _ in model.body(net)])
            self.assertEqual(len(rows), 48)
            self.assertTrue(all(math.isfinite(row[2]) for row in rows))
            self.assertTrue(all(not layer._forward_pre_hooks for _, layer in model.body(net)))
            stop.touch()
            with self.assertRaisesRegex(SystemExit, "before block 0"):
                gptq.quantize_body(net, tokens, group=4, use_gptq=True, stop_file=stop)


class RecordsTest(unittest.TestCase):
    def test_missing_gptq_window_is_rejected(self):
        source = Path(__file__).parent / "results/gptq/scores_1337.json"
        record = report.read_gptq_run(source, 1337)
        record["runs"]["gptq_row"]["loss"].pop()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / source.name
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "window losses for gptq_row"):
                report.read_gptq_run(path, 1337)

    def test_missing_timing_measurement_is_rejected(self):
        source = Path(__file__).parent / "results/timing.csv"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / source.name).write_text("\n".join(source.read_text().splitlines()[:-1]))
            with self.assertRaisesRegex(ValueError, "25 timing measurements"):
                report.timings(root, root)

    def test_saved_results(self):
        results = Path(__file__).parent / "results"
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            out = Path(directory)
            for check in (report.projections, report.gptq, report.timings, report.one_bit):
                check(results, out)

            def rows(name):
                with (out / (name + ".csv")).open() as f:
                    return list(csv.DictReader(f))

            self.assertEqual(len(rows("pretrained_per_matrix")), 48)
            timing = {
                (x["method"], x["sweep"]): float(x["median_us"])
                for x in rows("timing_summary")
                if x["component"] == "full"
            }
            self.assertAlmostEqual(timing["sign", "0"], 29.85, places=2)
            self.assertAlmostEqual(timing["rot6", "1"], 43.90, places=2)
            draws = [
                float(x["ratio"])
                for x in rows("gptq_results")
                if x["grid"] == "row" and x["windows"] == "280" and x["method"] == "gptq"
            ]
            self.assertEqual(len(draws), 3)
            self.assertAlmostEqual(sum(draws) / 3, 1.202, places=3)
            arms = {
                x["arm"]: float(x["mean"])
                for x in rows("one_bit_paired")
                if x["attention_output_only"] == "False" and x["windows"] == "280"
            }
            self.assertEqual([round(arms[k]) for k in ("1", "1g", "4")], [14789, 886, 884])
            self.assertNotIn("2", arms)

    def test_corrupted_pair_is_rejected(self):
        results = Path(__file__).parent / "results/one_bit"
        data = [json.loads((results / f"{seed}.json").read_text()) for seed in report.seeds]
        report.check_paired(data)
        data[0]["1"][0] += 1
        with self.assertRaises(ValueError):
            report.check_paired(data)


if __name__ == "__main__":
    unittest.main()
