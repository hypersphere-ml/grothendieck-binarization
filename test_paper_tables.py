"""Checks of tables.py and additional_tables.py. Standard library only: python -m unittest test_paper_tables"""

import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

import additional_tables
import tables

RESULTS = Path(__file__).parent / "results"
SEEDS = range(1337, 1342)


def output(function, *args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        function(*args)
    return out.getvalue()


def columns(text, label, after=""):
    """The cells of the first row that starts with the label, below the first line that starts with `after`."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(after))
    row = next(line for line in lines[start:] if line.startswith(label))
    return re.split(r"\s{2,}", row[len(label) :].strip())


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def per_layer_record(test, draws):
    """A record of per_layer.py for Hadamard blocks at b = 6 with two matrices; draws holds their scaled errors by draw."""
    direct = {
        str(seed): dict(
            construction="hadamard",
            b=6,
            seed=seed,
            test=2 * test,
            scaled_error=sum(pair) / 2,
            layers={name: dict(scaled_error=v) for name, v in zip("xy", pair)},
        )
        for seed, pair in zip(SEEDS, draws)
    }
    return dict(
        test=test,
        concentration=dict(x=dict(n=768, input_top1=0.3), y=dict(n=768, input_top1=0.1)),
        direct=direct,
    )


class TablesTest(unittest.TestCase):
    DRAWS = [(0.50, 0.70), (0.52, 0.69), (0.54, 0.66), (0.56, 0.63), (0.58, 0.62)]  # means 0.54 and 0.66

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        write(self.root / "baseline.json", dict(test=10.0))

    def add_direct(self, b, errors):
        for seed, error in zip(SEEDS, errors):
            write(
                self.root / "direct" / f"hadamard_b{b}_seed{seed}.json",
                dict(construction="hadamard", b=b, seed=seed, test=30.0, scaled_error=error),
            )

    def test_archive_and_fresh_sweeps_cannot_be_combined(self):
        write(self.root / "finetune/variants/fresh.json", {})
        write(self.root / "learned.json", [])
        with self.assertRaisesRegex(ValueError, "separate"):
            tables.variant_rows(self.root)

    def test_mismatched_baseline_in_appendix_is_rejected(self):
        write(self.root / "per_layer/baseline.json", per_layer_record(12.0, self.DRAWS))
        with self.assertRaisesRegex(ValueError, "different checkpoints"):
            output(additional_tables.main, [str(self.root)])

    def test_summary_labels_missing_runs(self):
        self.assertEqual(tables.summary([], 5), "-")
        self.assertEqual(tables.summary([2.0], 1), "2.0000")
        self.assertEqual(tables.summary([1.0, 3.0], 5), "2.0000 +- 1.41 [2/5]")

    def test_choose_lr(self):
        ladder = [
            dict(lr=lr, val_b=val_b, selected_step=50) for lr, val_b in ((1e-3, 4), (1e-4, 3), (3e-4, 2))
        ]
        self.assertEqual(tables.choose_lr(ladder), (3e-4, True))
        self.assertEqual(tables.choose_lr(ladder[1:]), (3e-4, False))
        self.assertEqual(tables.choose_lr([{**r, "selected_step": 0} for r in ladder]), (1e-4, True))
        self.assertEqual(tables.choose_lr([]), (None, True))

    def test_table2_from_per_layer_records(self):
        write(self.root / "per_layer/baseline.json", per_layer_record(10.0, self.DRAWS))
        write(self.root / "per_layer/gpt2.json", per_layer_record(20.0, self.DRAWS[:3]))
        self.add_direct(6, [0.1] * 5)  # must not be mixed into a cell that per_layer.py measured
        text = output(tables.main, self.root)
        pooled = [sum(pair) / 2 for pair in self.DRAWS]
        # The range is over the means of the matrices, not over single draws, which reach 0.500 and 0.700.
        self.assertEqual(
            columns(text, "hadamard, b = 6"),
            [tables.summary(pooled, 5), "0.540-0.660", tables.summary(pooled[:3], 5), "0.520-0.683"],
        )
        self.assertEqual(columns(text, "hadamard, b = 1"), ["-"] * 4)
        self.assertEqual(columns(text, "baseline", after="Section 3.4"), ["2.0000 +- 0", "1 of 2"])
        self.assertEqual(columns(text, "GPT-2 small", after="Section 3.4"), ["2.0000 +- 0 [3/5]", "1 of 2"])

    def test_table2_falls_back_to_direct_runs(self):
        self.add_direct(1, [0.590, 0.591, 0.592, 0.593, 0.594])
        text = output(tables.main, self.root)
        self.assertEqual(columns(text, "hadamard, b = 1"), ["0.59200 +- 0.00158", "-", "-", "-"])
        self.assertIn("baseline.json is missing", text)

    def test_table2_leaves_out_another_checkpoint(self):
        write(self.root / "per_layer/baseline.json", per_layer_record(12.0, self.DRAWS))
        text = output(tables.main, self.root)
        self.assertEqual(columns(text, "hadamard, b = 6"), ["-"] * 4)
        self.assertIn("another checkpoint", text)


class AdditionalTablesTest(unittest.TestCase):
    def test_fit(self):
        intercept, slope = additional_tables.fit([0.5 + 0.01 * b for b in tables.BITS])
        self.assertAlmostEqual(intercept, 0.5)
        self.assertAlmostEqual(slope, 0.01)

    def test_missing_or_duplicate_draws_do_not_give_a_slope(self):
        rows = [
            dict(construction="hadamard", seed=k, b=b, scaled_error=b / 100, per_layer={"x": b / 100})
            for b in tables.BITS
            for k in SEEDS
        ]
        self.assertAlmostEqual(additional_tables.pooled_slope(rows, "hadamard"), 0.01)
        self.assertIsNone(additional_tables.pooled_slope(rows[:-1], "hadamard"))
        duplicate = rows[:-1] + [rows[-2]]
        self.assertIsNone(additional_tables.pooled_slope(duplicate, "hadamard"))
        for incomplete in (rows[:-1], duplicate):
            report = output(additional_tables.fixed_inputs, dict(enumerate(incomplete)))
            self.assertIn("incomplete", report.split("least-squares lines")[-1])
            self.assertNotIn("+0.01 b", report)

    def test_compare_matches_rate_and_seeds(self):
        def row(method, lr, mult, seed, test):
            return dict(method=method, b=2, lr=lr, mult=mult, seed=seed, test=test)

        rows = [row("ours", 1e-3, 1.0, seed, test) for seed, test in ((1337, 20), (1338, 90), (1339, 90))]
        rows += [row("learned", 1e-3, 0.03, 1337, 21), row("learned", 1e-3, 1.0, 1337, 70)]
        rows += [row("learned", 3e-4, 0.03, seed, 50) for seed in (1337, 1338, 1339)]
        settings = ("ours", 1e-3, 1.0), ("learned", 1e-3, 0.03)
        self.assertEqual(
            additional_tables.compare(rows, 10, 2, *settings, (1337,)), ("2.0000", "2.1000", "+5.00%")
        )
        # Without the seeds of one side, the other side drops them too, and both cells say so.
        self.assertEqual(
            additional_tables.compare(rows, 10, 2, *settings, (1337, 1338, 1339)),
            ("2.0000 [1/3]", "2.1000 [1/3]", "+5.00%"),
        )
        self.assertEqual(additional_tables.compare(rows, 10, 3, *settings, (1337,)), ("-", "-", "-"))

    def test_repeated_variant_runs_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixed = dict(method="ours", b=2, lr=0.001, steps=1600, seed=1337, test=21.0)
            write(root / "finetune" / "fixed.json", fixed)
            write(root / "finetune" / "long.json", {**fixed, "steps": 6400})
            write(
                root / "finetune" / "variants" / "learned.json",
                {**fixed, "variant": "learned", "scale_mult": 0.03},
            )
            rows = additional_tables.fresh_sweep(root)
            self.assertEqual([(r["method"], r["mult"]) for r in rows], [("ours", 1.0), ("learned", 0.03)])

    def test_duplicate_mlp_draws_are_rejected(self):
        row = dict(seed=1337, mlp_errors={"x": {}})
        with self.assertRaisesRegex(ValueError, "Multiple fixed-input"):
            additional_tables.mlp_draws({"first": row, "second": row})

    def test_incomplete_output_errors_are_reported(self):
        cells = {str(seed): {} for seed in SEEDS[:-1]}
        text = output(additional_tables.output_errors, cells)
        self.assertIn("incomplete output errors", text)
        self.assertNotIn("%", text)

    def test_partial_labels_missing_cells(self):
        runs = {
            str(i): dict(config=config, b=1, seed=seed, test=40.0)
            for i, (config, seed) in enumerate([("attn", 1337), ("attn", 1338), ("all", 1337)])
        }
        text = output(additional_tables.attention_and_mlp, dict(test=10.0, runs=runs))
        self.assertEqual(columns(text, "Attention"), ["4.0000 +- 0 [2/5]", "-", "-", "-"])
        self.assertEqual(columns(text, "All"), ["4.0000 [1/5]", "-", "-", "-"])


class SuppliedRecordsTest(unittest.TestCase):
    """The records in results/ fill every cell, and those copied between files agree."""

    def assertComplete(self, text):
        self.assertNotRegex(text, r"\[\d+/\d+\]")
        self.assertNotRegex(text, r"(?m)  -(\s|$)")
        self.assertNotRegex(text, r"missing|left out|incomplete|not reported")

    def test_tables(self):
        text = output(tables.main, RESULTS)
        self.assertEqual(re.findall(r"(?m)^Table \d", text), ["Table 1", "Table 2", "Table 3"])
        self.assertIn("with fine-tuning and learned scales or step sizes", text)
        self.assertComplete(text)

    def test_additional_tables(self):
        text = output(additional_tables.main, [str(RESULTS)])
        self.assertNotIn("Extra:", text)
        self.assertComplete(text)
        heading = "Appendix B.1: average scaled error, slope per bit"
        self.assertEqual(columns(text, "baseline", after=heading), ["0.00256", "0.00004", "0.00214"])
        self.assertEqual(columns(text, "GPT-2 small", after=heading), ["0.00159", "0.00001", "0.00543"])
        extra = output(additional_tables.main, [str(RESULTS), "--extra"])
        for phrase in ("rotated hadamard", "sum of separate blocks", "exploratory allocations"):
            self.assertNotIn(phrase, text)
            self.assertIn(phrase, extra)

    def test_per_layer_agrees_with_direct(self):
        for r in json.loads((RESULTS / "per_layer/baseline.json").read_text())["direct"].values():
            path = RESULTS / "direct" / f"{r['construction']}_b{r['b']}_seed{r['seed']}.json"
            self.assertAlmostEqual(r["scaled_error"], json.loads(path.read_text())["scaled_error"], places=6)

    def test_fixed_row_norms_are_the_runs_of_table_3(self):
        rows = additional_tables.rename(json.loads((RESULTS / "sensitivity.json").read_text()))
        self.assertLessEqual({r["method"] for r in rows}, set(additional_tables.NAMES.values()))
        for b, (lr, seeds) in additional_tables.ROW_NORMS.items():
            for seed in seeds:
                run = json.loads(
                    (RESULTS / "finetune" / f"ours_b{b}_lr{lr:g}_steps1600_seed{seed}.json").read_text()
                )
                (row,) = tables.select(rows, method="ours", b=b, lr=lr, seed=seed)
                self.assertEqual((row["test"], row["selected_step"]), (run["test"], run["selected_step"]))


if __name__ == "__main__":
    unittest.main()
