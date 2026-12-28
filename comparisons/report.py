"""Regenerate the supplementary CSVs from saved records using only the standard library.

The default reports cover per-layer errors, GPTQ, CPU timing and the paired
one-bit experiment. See comparisons/README.md for the exact decoder formulas.
"""

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

TEST_WINDOWS = 280
# The second check drops the last three windows containing the repeated final article.
# Shorter passages also occur in training elsewhere in the test split.
WINDOW_COUNTS = (TEST_WINDOWS, TEST_WINDOWS - 3)
WINDOW_LENGTH = 1024
TRAIN_TOKENS = 119_721_489
VOCAB_SIZE = 50_257
BODY_WEIGHTS = 84_934_656
BASELINE_PERPLEXITY = 16.37107
TIMING_ROUNDS = 25
TASKS_PER_ROUND = 4 * 6 + 1  # Four methods plus the separate rotated spacing search.

# Record IDs must match comparisons.one_bit. The endpoints are 1 (rotated
# scalar) and 4 (hypersphere). 2s adds curvature to 1, and 3 linearizes 4.
# g/r rescale the signal, m matches norms, h uses hypersphere sign arithmetic,
# and p perturbs the gain. The partial runs change attention outputs only.
seeds = range(1437, 1442)
EQUIVALENCE_MARGIN = 0.05  # Nats per token, exploratory paired comparison.
T95 = 2.776445105  # Two-sided Student t critical values for five draws (4 df).
T90 = 2.131846786
BIN_ENDS = (0.05, 0.2, 0.5, 1)  # Absolute cosine of the FP weight row and input.
BIN_HEADER = 3
BIN_FIELDS = 8
full = "1 2s 3 4 1g 3m 4r 1h 2h 1gh 1p 4p".split()
partial = "1 2s 3 4 1h 2h".split()


def check_paired(data):
    """Check native endpoints (sq, h), direct formulas (common_*) and paired rotations."""
    if len({d["signs"] for d in data}) != 5:
        raise ValueError("expected five distinct rotation sets")
    for seed, d in zip(seeds, data, strict=True):
        if d["seed"] != seed or d["1"] != d["sq"] or d["4"] != d["h"]:
            raise ValueError(f"endpoint disagrees on {seed}")
        if seed == 1437 and (d["sq_repeat"] != d["sq"] or d["h_repeat"] != d["h"]):
            raise ValueError("non-repeatable endpoint")
        for name in (
            full
            + ["part_" + key for key in partial]
            + (["fp", "common_1", "common_4"] if seed == 1437 else [])
        ):
            if len(d[name]) != TEST_WINDOWS or not all(map(math.isfinite, d[name])):
                raise ValueError(f"incomplete scores {seed} {name}")
        if len(d["fixed"]) != 48 or set(d["fixed"]) != set(d["bins"]):
            raise ValueError(f"incomplete validation measurements on {seed}")


def avg(xs):
    return math.fsum(xs) / len(xs)


def evaluate(data, part, n, report):
    """Paired differences use log perplexity in nats, not arithmetic means of perplexity ratios."""
    fp = avg(data[0]["fp"][:n])
    prefix = "part_" if part else ""
    records = [{k: avg(d[prefix + k][:n]) for k in (partial if part else full)} for d in data]

    def vec(name):
        return [x[name] for x in records]

    def diff(a, b):
        return [u - v for u, v in zip(vec(a), vec(b), strict=True)]

    print(
        "\n",
        "ATTN OUT" if part else "ALL",
        n,
        "windows. FP",
        round(math.exp(fp), 5),
        "uniform",
        round(VOCAB_SIZE / math.exp(fp), 2),
    )
    for name in records[0]:
        vals = [math.exp(x - fp) for x in vec(name)]
        print(f"{name:>3} rho {avg(vals):.5f} ± {st.stdev(vals):.4f} geo {math.exp(avg(vec(name)) - fp):.5f}")
        report.append([part, n, "PPL ratio", name, *vals, avg(vals), st.stdev(vals), "", "", "", ""])
    pairs = [("2s", "1"), ("4", "3"), ("2h", "1h"), ("3", "1h"), ("4", "2h"), ("1h", "1"), ("2h", "2s")]
    if not part:
        pairs += [
            ("4", "3m"),
            ("1g", "1"),
            ("3", "1g"),
            ("3", "1gh"),
            ("4", "1g"),
            ("4r", "4"),
            ("1p", "1"),
            ("4p", "4"),
            ("3", "1"),
            ("4", "2s"),
        ]
    contrasts = {a + "-" + b: diff(a, b) for a, b in pairs}
    for arm in ["2s-1", "2h-1h"]:
        contrasts["interaction with " + arm] = [
            a - b for a, b in zip(contrasts["4-3"], contrasts[arm], strict=True)
        ]
    for name, x in contrasts.items():
        mu = avg(x)
        sd = st.stdev(x)
        # Two-sided 95% and 90% Student t intervals with four degrees of freedom.
        half = T95 * sd / math.sqrt(len(x))
        eq = T90 * sd / math.sqrt(len(x))
        print(
            f"{name} {mu:+.6f} 95% [{mu - half:+.6f},{mu + half:+.6f}] equiv={abs(mu) + eq < EQUIVALENCE_MARGIN} by draw",
            ",".join(f"{v:+.5f}" for v in x),
        )
        report.append([part, n, "nats", name, *x, mu, sd, mu - half, mu + half, mu - eq, mu + eq])


def one_bit(root, out):
    """Write per-draw ratios and paired differences in nats for the one-bit comparison."""
    data = [json.loads((root / "one_bit" / f"{i}.json").read_text()) for i in seeds]
    check_paired(data)
    report = []
    for part in (False, True):
        for n in WINDOW_COUNTS:
            evaluate(data, part, n, report)
    with (out / "one_bit_paired.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "attention_output_only",
                "windows",
                "unit",
                "arm",
                *seeds,
                "mean",
                "sd",
                "lower95",
                "upper95",
                "lower90",
                "upper90",
            ]
        )
        w.writerows(report)
    # For each projection, fields 0..2 are the tie count, sign differences and correction error.
    # Each subsequent bin contains a count, target energy, and six squared-error sums.
    bins = [row for d in data for row in d["bins"].values()]
    tot = [sum(col) for col in zip(*bins, strict=True)]
    print("bin end, entries, relative RMSE for 1h 2h 3 4 3m 2s")
    for j, lim in enumerate(BIN_ENDS):
        start = BIN_HEADER + j * BIN_FIELDS
        count, t, *err = tot[start : start + BIN_FIELDS]
        print(lim, int(count), [round(math.sqrt(e / t), 7) for e in err] if t > 0 else None)
    pilot = data[0]
    for cell, ref in [("common_1", "sq"), ("common_4", "h")]:
        change = math.expm1(avg(pilot[cell]) - avg(pilot[ref]))
        print("Direct formula diagnostic, excluded:", cell, f"{change:+.3%}")


def read_gptq_run(path, seed):
    """Check the calibration draw, loss vectors and per-layer diagnostics."""
    record = json.loads(path.read_text())
    positions = record["positions"]
    if record["seed"] != seed or len(positions) != 128 or len(set(positions)) != 128:
        raise ValueError(f"{path}: expected seed {seed} with 128 distinct calibration windows")
    if any(i % WINDOW_LENGTH or not 0 <= i <= TRAIN_TOKENS - WINDOW_LENGTH for i in positions):
        raise ValueError(f"{path}: calibration window outside the aligned training grid")
    expected = {"fp", "gptq_row", "gptq_128"}
    if seed == 1337:
        expected.update(["rtn_row", "rtn_128"])
    if set(record["runs"]) != expected:
        raise ValueError(f"{path}: expected runs {sorted(expected)}")

    for name, run in record["runs"].items():
        losses = run["loss"]
        if len(losses) != TEST_WINDOWS or not abs(math.log(run["ppl"]) - st.mean(losses)) < 1e-10:
            raise ValueError(f"{path}: missing or inconsistent window losses for {name}")
        if name == "fp":
            if not abs(run["ppl"] - BASELINE_PERPLEXITY) < 1e-4:
                raise ValueError(f"{path}: the baseline differs from the released checkpoint")
            continue
        # Each row is [layer name, weight count, relative squared error, dead inputs].
        rows = run["layers"]
        if len(rows) != 48 or len({row[0] for row in rows}) != 48:
            raise ValueError(f"{path}: expected 48 distinct layers for {name}")
        if sum(row[1] for row in rows) != BODY_WEIGHTS or any(row[3] for row in rows):
            raise ValueError(f"{path}: unexpected weight count or dead inputs for {name}")
    return record


def gptq(root, out):
    """Appendix B.3. FP is scored with each run, deterministic RTN only once.

    Only GPTQ uses calibration. Leave the calibration seed blank for FP and RTN.
    """
    runs = [read_gptq_run(root / "gptq" / f"scores_{seed}.json", seed) for seed in (1337, 1338, 1339)]
    if len({x["hashes"][f"train_{x['seed']}.npy"] for x in runs}) != 3:
        raise ValueError("Expected three distinct GPTQ calibration samples")
    with (out / "gptq_results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["windows", "grid", "method", "calibration_seed", "ppl", "ratio"])
        for n in WINDOW_COUNTS:
            for key in ("fp", "rtn_row", "gptq_row", "rtn_128", "gptq_128"):
                ratios = []
                ppls = []
                for x in runs:
                    if key not in x["runs"]:
                        continue
                    ppl = math.exp(st.mean(x["runs"][key]["loss"][:n]))
                    ratio = ppl / math.exp(st.mean(x["runs"]["fp"]["loss"][:n]))
                    ratios.append(ratio)
                    ppls.append(ppl)
                    writer.writerow(
                        [
                            n,
                            key.split("_")[-1],
                            key.split("_")[0],
                            x["seed"] if key.startswith("gptq") else "",
                            ppl,
                            ratio,
                        ]
                    )
                print(
                    n,
                    key,
                    "PPL",
                    st.mean(ppls),
                    "ratio",
                    st.mean(ratios),
                    "sd",
                    st.stdev(ratios) if len(ratios) > 1 else None,
                )


def timings(root, out):
    """Table 6. Check the rounds and summarize the per-call timing distribution."""
    with (root / "timing.csv").open() as f:
        records = list(csv.DictReader(f))
    if len(records) != TIMING_ROUNDS * TASKS_PER_ROUND:
        raise ValueError("Expected 25 timing measurements in each of 25 rounds")
    with (out / "timing_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "component", "sweep", "q25_us", "median_us", "q75_us"])
        for method, component, sweep in sorted({(x["method"], x["component"], x["sweep"]) for x in records}):
            rows = [
                r for r in records if (r["method"], r["component"], r["sweep"]) == (method, component, sweep)
            ]
            if sorted(int(r["round"]) for r in rows) != list(range(TIMING_ROUNDS)):
                raise ValueError(f"Missing or duplicate rounds for {method}, {component}, sweep {sweep}")
            stats = st.quantiles([float(r["us_per_call"]) for r in rows], n=4, method="inclusive")
            writer.writerow([method, component, sweep, *stats])
            print(method, component, sweep, *[round(x, 3) for x in stats])


def projections(root, out):
    """Table 5. The fixed_b columns use Hadamard blocks on floating-point inputs."""
    record = json.loads((root / "per_layer/gpt2.json").read_text())
    fixed = json.loads((root / "fixed.json").read_text())
    names = {
        "attn.c_attn": ("QKV", 2304),
        "attn.c_proj": ("Attn. out", 768),
        "mlp.c_fc": ("MLP in", 3072),
        "mlp.c_proj": ("MLP out", 768),
    }
    cols = [f"{c}_b{b}" for c in ("hadamard", "orthogonal") for b in (1, 2, 3, 6)]
    with (out / "pretrained_per_matrix.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "block",
                "projection",
                "name",
                "m",
                "n",
                "fp_mean_max_squared_unit_input",
                *cols[:4],
                *[f"fixed_b{b}" for b in (1, 2, 3, 6)],
                *cols[4:],
            ]
        )
        for i in range(12):
            for kind, (label, m) in names.items():
                name = f"transformer.h.{i}.{kind}"
                info = record["concentration"][name]
                means = [
                    st.mean(
                        record["direct"][f"{key}_seed{s}"]["layers"][name]["scaled_error"]
                        for s in range(1337, 1342)
                    )
                    for key in cols
                ]
                frozen = [
                    st.mean(
                        fixed[f"frozen_gpt2_hadamard_b{b}_seed{s}"]["per_layer"][name]
                        for s in range(1337, 1342)
                    )
                    for b in (1, 2, 3, 6)
                ]
                writer.writerow(
                    [i + 1, label, name, m, info["n"], info["input_top1"], *means[:4], *frozen, *means[4:]]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", nargs="?", type=Path, default=Path("results"), help="saved runs (default: results/)"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("runs/reports"), help="CSV directory (default: runs/reports/)"
    )
    functions = {"gptq": gptq, "timing": timings, "one-bit": one_bit, "projections": projections}
    parser.add_argument("--only", choices=functions, help="write only the selected report")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.only:
        functions[args.only](args.directory, args.out)
    else:
        for action in functions.values():
            action(args.directory, args.out)
