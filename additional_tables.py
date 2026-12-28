"""Table 4 and diagnostics for Sections 3.5.5 and 3.6 and Appendix B.1.

python additional_tables.py              # the reported measurements
python additional_tables.py runs         # new measurements
python additional_tables.py --extra      # include additional comparisons
"""

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from tables import (
    BITS,
    CONSTRUCTIONS,
    MODELS,
    PREDICTED,
    WIDTH,
    learned_cell,
    matrix_means,
    select,
    summary,
    variant_rows,
)

DRAW_SEEDS = range(1337, 1342)  # five draws of G without fine-tuning
DRAWS = len(DRAW_SEEDS)
SEEDS = (1337, 1338, 1339)  # fine-tuning runs

# The method names in sensitivity.json, without the bit width: the method, or the variant, of finetune.py. All of its runs
# use the 1,600-step budget. The fixed scales and rotated controls come from Table 3.
NAMES = {
    "sign:D=frozen": "ours",
    "sign:D=learned": "learned",
    "sign": "recomputed",
    "wbab:rot=0:act=xnor": "scalar",
    "int": "weights-only",
    "lit": "weights-only-lsq",
    "wbab:rot=1": "rotated",
    "wbab:rot=1:lit=1": "rotated-lsq",
}

# Earlier runs with joint clipping. Each width maps to a common weight rate
# and the seeds available for both methods. At two bits only seed 1337 used
# the selected fixed-scale rate (1e-3) for the learned scales too.
ROW_NORMS = {1: (1e-3, SEEDS), 2: (1e-3, SEEDS[:1]), 3: (3e-4, SEEDS)}
ROW_NORM_MULT = 0.03  # the learning rate of D relative to that of the weights

# Additional one-bit comparison: the step that minimizes the squared error, against a learned one.
LEARNED_STEPS = {"weights and inputs, rotated": ("rotated", "rotated-lsq")}


def replaced(record):
    """Test perplexity / floating point by (configuration, b), then by seed; b is 0 for configurations that mix widths."""
    groups = defaultdict(dict)
    for r in record["runs"].values():
        groups[r["config"], r.get("b", 0)][r["seed"]] = r["test"] / record["test"]
    return dict(groups)


def attention_and_mlp(record):
    groups = replaced(record)
    labels = {
        "attn": "Attention",
        "mlp": "MLPs",
        "type_mlp_c_fc": "First MLP",
        "type_mlp_c_proj": "Second MLP",
        "blocks0-5": "Blocks 1-6",
        "blocks6-11": "Blocks 7-12",
        "all": "All",
    }
    print("Table 4: test perplexity / baseline, without fine-tuning")
    print(f"{'Layers':<16}" + "".join(f"{b:>{WIDTH}}" for b in BITS))
    for config, label in labels.items():
        cells = [summary(list(groups.get((config, b), {}).values()), DRAWS) for b in BITS]
        print(f"{label:<16}" + "".join(f"{c:>{WIDTH}}" for c in cells))


def output_errors(cells):
    """Median across 12 layers of each type, then mean over five draws."""
    if set(cells) != {str(i) for i in DRAW_SEEDS}:
        print("Section 3.6: incomplete output errors. Expected draws 1337 through 1341.")
        return
    for layer in ("mlp.c_fc", "mlp.c_proj"):
        medians = []
        for rows in cells.values():
            group = [rows[f"transformer.h.{i}.{layer}"] for i in range(12)]
            medians.append(statistics.median(r["error_sq"] / r["target_sq"] for r in group))
        print(f"Section 3.6: {layer}, relative squared output error {100 * statistics.mean(medians):.3f}%")


def fit(ys):
    """Intercept and slope of the least-squares line through the points (b, y), b in BITS."""
    center = statistics.mean(BITS)
    slope = sum((b - center) * y for b, y in zip(BITS, ys, strict=True)) / sum(
        (b - center) ** 2 for b in BITS
    )
    return statistics.mean(ys) - center * slope, slope


def complete_draws(cell):
    """Require the five projection seeds used in Appendix B.1, each exactly once."""
    return sorted(r["seed"] for r in cell) == list(DRAW_SEEDS)


def pooled_slope(runs, construction):
    """Slope in b of the unrounded row-weighted mean, using the same five draws at each width."""
    means = []
    for b in BITS:
        cell = select(runs, b=b, construction=construction)
        if not complete_draws(cell):
            return None
        means.append(statistics.mean(r["scaled_error"] for r in cell))
    return fit(means)[1]


def appendix_slopes(cells, records):
    print("\nAppendix B.1: average scaled error, slope per bit")
    print(" " * 18 + "fixed Hadamard    fixed orthogonal    Table 2 Hadamard")
    for name, label in MODELS.items():
        frozen = [r for r in cells.values() if r.get("model", "baseline") == name]
        direct = list((records.get(name) or {}).get("direct", {}).values())
        values = [
            pooled_slope(frozen, "hadamard"),
            pooled_slope(frozen, "orthogonal"),
            pooled_slope(direct, "hadamard"),
        ]
        print(
            f"{label:<16}"
            + "".join(f"{v:>20.5f}" if v is not None else f"{'incomplete':>20}" for v in values)
        )


def fixed_inputs(cells, extra=False):
    groups = defaultdict(list)
    for r in cells.values():
        if r["construction"] == "hadamard_rotated" and not extra:
            continue
        name = {"hadamard_rotated": "rotated hadamard"}.get(r["construction"], r["construction"])
        groups[f"{MODELS[r.get('model', 'baseline')]}, {name}"].append(r)
    print(f"\nAppendix B.1: scaled error with fixed floating-point inputs (1 - 4/pi^2 = {PREDICTED:.4f})")
    if extra:
        print("Extra: rotated hadamard is a separate control on the baseline only.")
    print(" " * 30 + "".join(f"{f'b = {b}':>26}" for b in BITS))
    grouped = {label: [select(runs, b=b) for b in BITS] for label, runs in sorted(groups.items())}
    for label, by_width in grouped.items():
        values = [
            summary([r["scaled_error"] for r in cell], DRAWS) if complete_draws(cell) else "incomplete"
            for cell in by_width
        ]
        print(f"{label:<30}" + "".join(f"{v:>26}" for v in values))
    print(
        "least-squares lines in b through the means over the draws, and the largest slopes of single matrices"
    )
    for label, by_width in grouped.items():
        if not all(complete_draws(cell) for cell in by_width):
            print(f"{label:<30}incomplete: a line needs seeds 1337 through 1341 at every b")
            continue
        intercept, slope = fit([statistics.mean(r["scaled_error"] for r in found) for found in by_width])
        slopes = {
            name: fit([statistics.mean(r["per_layer"][name] for r in found) for found in by_width])[1]
            for name in groups[label][0]["per_layer"]
        }
        steepest = sorted(slopes, key=slopes.get, reverse=True)[:4]
        print(
            f"{label:<30}{intercept:.5f} {slope:+.3g} b;  "
            + ", ".join(f"{name.removeprefix('transformer.')} {slopes[name]:+.3g}" for name in steepest)
        )


def rename(rows):
    """The rows of sensitivity.json under finetune.py's names."""
    return [{**r, "method": NAMES.get(re.sub(r":b=\d+", "", r["method"]), r["method"])} for r in rows]


def compare(rows, baseline, b, first, second, seeds):
    """Test perplexity / baseline in two settings (method, learning rate, scale multiplier), and the change from the first to
    the second, all over the same seeds: those of `seeds` that both settings have."""
    sides = [
        {r["seed"]: r["test"] / baseline for r in select(rows, b=b, method=method, lr=lr, mult=mult)}
        for method, lr, mult in (first, second)
    ]
    common = [seed for seed in seeds if all(seed in side for side in sides)]
    before, after = ([side[seed] for seed in common] for side in sides)
    change = [100 * (y / x - 1) for x, y in zip(before, after, strict=True)]
    text = f"{statistics.mean(change):+.2f}%" if change else "-"
    if len(change) > 1:
        text += f" +- {statistics.stdev(change):.2f}"
    return summary(before, len(seeds)), summary(after, len(seeds)), text


def chosen(rows, b, method):
    """Select the lowest validation B perplexity for the exploratory report.

    The extra report lists the best setting tried, even at a sweep endpoint.
    Table 3 uses the separate selection rules in tables.learned_cell.
    """
    ladder = select(rows, b=b, method=method, seed=SEEDS[0])
    if not ladder:
        return None
    best = min(ladder, key=lambda r: (r["val_b"], r["lr"], r["mult"]))
    return method, best["lr"], best["mult"]


def learned_scales(rows, baseline):
    header = "".join(f"{c:>{WIDTH}}" for c in ("fixed", "learned")) + f"{'change':>20}"
    print(
        "\nExtra: fixed D vs D learned with joint clipping (earlier runs), at the same rate of\n"
        f"the weights and over the same seeds; the rate of D is {ROW_NORM_MULT:g} times that of the weights"
    )
    print(f"{'b':<3}{'rate':<8}{'seeds':<19}" + header)
    for b, (lr, seeds) in ROW_NORMS.items():
        fixed, learned, change = compare(
            rows, baseline, b, ("ours", lr, 1.0), ("learned", lr, ROW_NORM_MULT), seeds
        )
        print(f"{b:<3}{lr:<8g}{', '.join(map(str, seeds)):<19}{fixed:>{WIDTH}}{learned:>{WIDTH}}{change:>20}")

    print(
        "\nExtra: the same for the steps of scalar quantization at one bit, each at its best setting on validation\n"
        "partition B; the learned rotated setting also learns one scale of the rounded inputs per layer"
    )
    print(" " * 30 + header)
    for label, methods in LEARNED_STEPS.items():
        settings = [chosen(rows, 1, method) for method in methods]
        if None in settings:
            print(f"{label:<30}{'-':>{WIDTH}}{'-':>{WIDTH}}{'-':>20}")
            continue
        fixed, learned, change = compare(rows, baseline, 1, *settings, SEEDS)
        (_, fixed_lr, _), (_, learned_lr, mult) = settings
        print(
            f"{label:<30}{fixed:>{WIDTH}}{learned:>{WIDTH}}{change:>20}\n"
            f"{'  rate':<30}{fixed_lr:>{WIDTH}g}{f'{learned_lr:g} (steps: x {mult:g})':>{WIDTH}}"
        )


def extra_partial(record):
    groups = replaced(record)

    keys = [(f"only_block{i}", 6) for i in range(12)]
    if all(set(groups.get(k, {})) == set(DRAW_SEEDS) for k in keys + [("all", 6)]):

        def loss(key):
            return statistics.mean(map(math.log, groups[key].values()))

        joint = loss(("all", 6))
        separate = sum(loss(k) for k in keys)
        print(
            f"Extra: six-bit cross-entropy increase, joint {joint:.2f}, "
            f"sum of separate blocks {separate:.2f} nats per token"
        )

    print("\nExtra: exploratory allocations selected on test data.")
    averages = {r["config"]: r["average_bits"] for r in record["runs"].values() if "average_bits" in r}
    for name, b in sorted(averages.items()):
        ratios = list(groups[name, 0].values())
        uniform = list(groups.get(("all", b), {}).values())
        print(f"{name:<26} mean width {b}, {summary(ratios, DRAWS)}, uniform {summary(uniform, DRAWS)}")

    print(
        "\nExtra: loss of all layers binarized beyond the sum for attention and MLP alone, in nats per token"
    )
    for b in BITS:
        both, attn, mlp = (groups.get((config, b), {}) for config in ("all", "attn", "mlp"))
        excess = [
            math.log(both[s] / (attn[s] * mlp[s])) for s in sorted(both.keys() & attn.keys() & mlp.keys())
        ]
        print(f"{b}  {summary(excess, DRAWS):>{WIDTH}}")


def extra_sweep(rows, baseline):
    print(
        "\nExtra: test perplexity / baseline for the methods in this sweep, using settings selected on partition B"
    )
    for b, method in sorted({(r["b"], r["method"]) for r in rows}):
        setting = chosen(rows, b, method)
        if setting:
            _, lr, mult = setting
            values = [r["test"] / baseline for r in select(rows, b=b, method=method, lr=lr, mult=mult)]
            print(
                f"b = {b}  {method:<18}rate {lr:<8g}scales x {mult:<6g}{summary(values, len(SEEDS)):>{WIDTH}}"
            )


def extra_output_by_type(totals):
    print(
        "\nExtra: relative output error of the baseline's layers by type, Hadamard blocks at b = 6, pooled over draws of G"
    )
    for kind, (error, target) in totals.items():
        print(f"{kind:<18}{math.sqrt(error / target):.3f}")


def extra_per_matrix(label, record):
    runs = list(record.get("direct", {}).values())
    print(
        f"\nExtra: the matrices of the {label} model, each averaged over draws of G: how many have a scaled error within 1% of\n"
        "1 - 4/pi^2 and how many over 5% above it; then the relative output error, pooled before and after the sin map, and\n"
        "per matrix after it"
    )
    print(
        " " * 20
        + "".join(
            f"{c:>10}" for c in ("within 1%", "> 5%", "before", "after", "smallest", "median", "largest")
        )
    )
    for construction in CONSTRUCTIONS[:2]:
        for b in BITS:
            cell = select(runs, construction=construction, b=b)
            if not cell:
                continue
            excess = [v / PREDICTED - 1 for v in matrix_means(cell).values()]
            output = list(matrix_means(cell, "error_after_sin").values())
            before, after = (
                statistics.mean(r[key] for r in cell) for key in ("error_before_sin", "error_after_sin")
            )
            print(
                f"{construction + f', b = {b}':<20}{sum(abs(e) <= 0.01 for e in excess):>10}{sum(e > 0.05 for e in excess):>10}"
                f"{before:>10.3f}{after:>10.3f}{min(output):>10.2f}{statistics.median(output):>10.2f}{max(output):>10.2f}"
                + ("" if len(cell) == DRAWS else f" [{len(cell)}/{DRAWS}]")
            )

    shares = {name: layer["input_top1"] for name, layer in record["concentration"].items()}
    at_six = matrix_means(select(runs, construction="hadamard", b=6))
    print(
        "largest shares of the inputs' squared norm on their largest coordinate; scaled error, Hadamard blocks at b = 6"
    )
    for name in sorted(shares, key=shares.get, reverse=True)[:4]:
        print(f"  {name:<30}{shares[name]:>6.0%}" + (f"{at_six[name]:>8.3f}" if at_six else f"{'-':>8}"))


def fresh_sweep(root):
    """Read new fixed and learned runs from finetune.py without mixing in other budgets."""
    rows = []
    for folder in (root / "finetune", root / "finetune/variants"):
        for path in sorted(folder.glob("*.json")):
            row = json.loads(path.read_text())
            if row["steps"] == 1600:
                rows.append(
                    {**row, "method": row.get("variant") or row["method"], "mult": row.get("scale_mult", 1.0)}
                )
    return rows


def mlp_draws(fixed):
    """Read per-draw MLP measurements embedded in fresh fixed-input records."""
    draws = {}
    for row in fixed.values():
        if row.get("mlp_errors"):
            seed = str(row["seed"])
            if seed in draws:
                raise ValueError(f"Multiple fixed-input MLP measurements for seed {seed}")
            draws[seed] = row["mlp_errors"]
    return draws


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path("results"),
        help="the run records (default %(default)s)",
    )
    p.add_argument(
        "--extra", action="store_true", help="also print the measurements that are not in the paper"
    )
    a = p.parse_args(argv)
    if not a.directory.is_dir():
        p.error(f"{a.directory} is not a directory")

    def read(name):
        path = a.directory / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None

    baseline, partial, fixed, sweep = map(read, ("baseline", "partial", "fixed", "sensitivity"))
    if partial:
        attention_and_mlp(partial)
    else:
        print(f"Section 3.6: partial.json is missing. Use ablations.py partial with --out {a.directory}.")
    records = {name: read(f"per_layer/{name}") for name in MODELS}
    if (
        baseline
        and records["baseline"]
        and not math.isclose(records["baseline"]["test"], baseline["test"], rel_tol=1e-4)
    ):
        raise ValueError("per_layer/baseline.json and baseline.json refer to different checkpoints")
    if fixed:
        appendix_slopes(fixed, records)
        fixed_inputs(fixed, a.extra)
    else:
        print(f"\nAppendix B.1: fixed.json is missing. Use ablations.py fixed with --out {a.directory}.")
    # Published measurements have their own file. Fresh runs embed them in fixed.json.
    output_errors(read("mlp_errors") or mlp_draws(fixed or {}))
    matched = learned_cell(variant_rows(a.directory), "surrogate", 1)
    if matched and baseline:
        values = [r["test"] / baseline["test"] for r in matched]
        print(
            f"Section 3.5.5: one bit, surrogate scale derivative, multiplier {matched[0]['mult']:g}:",
            summary(values, len(SEEDS)),
        )
    else:
        print("\nSection 3.5.5: incomplete surrogate sweep, missing seeds or missing baseline.json")

    if not a.extra:
        print("\n(--extra also prints the measurements that are not in the paper)")
        return
    sweep = rename(sweep) if sweep else fresh_sweep(a.directory)
    if partial:
        extra_partial(partial)
    if sweep and baseline:
        learned_scales(sweep, baseline["test"])
        extra_sweep(sweep, baseline["test"])
    totals = read("output_by_type")
    if not totals and records["baseline"]:
        cells = [
            r["by_type"]
            for r in select(records["baseline"].get("direct", {}).values(), construction="hadamard", b=6)
            if "by_type" in r
        ]
        if len(cells) == DRAWS:
            totals = {kind: [sum(cell[kind][i] for cell in cells) for i in (0, 1)] for kind in cells[0]}
    if totals:
        extra_output_by_type(totals)
    for name, record in records.items():
        if record:
            extra_per_matrix(MODELS[name], record)


if __name__ == "__main__":
    main()
