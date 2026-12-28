"""Print Tables 1–3, the related measurements in Section 3.4 and the longer-budget comparison.
Use additional_tables.py for Table 4 and the diagnostics in Section 3 and Appendix B.1.

    python tables.py            # the runs reported in the paper
    python tables.py runs       # your runs
"""

import argparse
import json
import math
import statistics
from pathlib import Path

BITS = (1, 2, 3, 6)
CONSTRUCTIONS = ("hadamard", "orthogonal", "gaussian", "rademacher")
METHODS = ("ours", "scalar", "rotated")
MODELS = {"baseline": "baseline", "gpt2": "GPT-2 small"}  # per_layer.py --model: the name printed
WIDTH = 30
PREDICTED = 1 - 4 / math.pi**2  # the scaled error that Corollary 2.4 and Theorem 2.8 predict
CONCENTRATED = (
    0.20  # Appendix B.2 counts the layers whose inputs have a larger share on their largest coordinate
)


def select(runs, **match):
    return [r for r in runs if all(r[k] == v for k, v in match.items())]


def summary(values, expected):
    """Mean and sample standard deviation; "-" for a cell without runs, [k/n] for a cell with fewer runs than the paper."""
    if not values:
        return "-"
    mean = f"{statistics.mean(values):#.5g}".rstrip(".")
    text = mean if len(values) == 1 else f"{mean} +- {statistics.stdev(values):.3g}"
    return text if len(values) == expected else f"{text} [{len(values)}/{expected}]"


def choose_lr(ladder):
    """The learning rate selected from the seed-1337 runs at each rate: the best perplexity on validation partition B, or the
    lowest rate when no rate improves on the starting weights. Also whether the rate is inside the rates tried."""
    ladder = sorted(ladder, key=lambda r: r["lr"])
    if not ladder:
        return None, True
    if all(r["selected_step"] == 0 for r in ladder):
        return ladder[0]["lr"], True
    best = min(ladder, key=lambda r: (r["val_b"], r["lr"]))
    return best["lr"], ladder[0]["lr"] < best["lr"] < ladder[-1]["lr"]


def matrix_means(runs, key="scaled_error"):
    """The value of each weight matrix, averaged over the draws of G; empty when the runs have no values per matrix."""
    if not runs or any("layers" not in r for r in runs):
        return {}
    return {name: statistics.mean(r["layers"][name][key] for r in runs) for name in runs[0]["layers"]}


def load_models(root, baseline, direct):
    """Per model of Table 2, its floating-point test perplexity, its runs and its input concentrations, from the records of
    per_layer.py; also notes on what is missing. A cell of the baseline that per_layer.py has not measured falls back to the
    runs of direct.py, which measure the same pooled error but keep no values per matrix."""
    models, notes = {}, []
    for name, label in MODELS.items():
        path = root / "per_layer" / f"{name}.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        if not record:
            notes.append(
                f"{label}: {path} is missing. Use per_layer.py --model {name} with --out {path.parent}."
            )
        elif name == "baseline" and not math.isclose(record["test"], baseline, rel_tol=1e-4):
            notes.append(
                f"{label}: {path} is left out, as it is for another checkpoint (test {record['test']:.4f})"
            )
            record = {}
        runs = list(record.get("direct", {}).values())
        if name == "baseline":
            measured = {(r["construction"], r["b"]) for r in runs}
            runs += [r for r in direct if (r["construction"], r["b"]) not in measured]
        models[name] = dict(
            test=record.get("test", baseline if name == "baseline" else None),
            runs=runs,
            concentration=record.get("concentration", {}),
        )
    return models, notes


def table2(models, notes):
    print(
        f"\nTable 2: scaled error without fine-tuning (1 - 4/pi^2 = {PREDICTED:.4f}): all matrices pooled, over draws of G; then\n"
        "the range over the matrices, each averaged over the draws"
    )
    print(" " * 20 + "".join(f"{label:>{WIDTH}}{'range':>15}" for label in MODELS.values()))
    for construction in CONSTRUCTIONS[:2]:
        for b in BITS:
            line = f"{construction + f', b = {b}':<20}"
            for model in models.values():
                runs = select(model["runs"], construction=construction, b=b)
                means = list(matrix_means(runs).values())
                span = f"{min(means):.3f}-{max(means):.3f}" if means else "-"
                line += f"{summary([r['scaled_error'] for r in runs], 5):>{WIDTH}}{span:>15}"
            print(line)

    print(
        "\nSection 3.4 checkpoints: additional six-bit Hadamard perplexity ratios, and the Appendix B.2 count of\n"
        f"layers whose inputs have, on average, over {CONCENTRATED:.0%} of their squared norm on their largest coordinate"
    )
    print(" " * 20 + f"{'perplexity ratio':>{WIDTH}}{'layers':>15}")
    for name, model in models.items():
        ratios = [r["test"] / model["test"] for r in select(model["runs"], construction="hadamard", b=6)]
        shares = [layer["input_top1"] for layer in model["concentration"].values()]
        count = f"{sum(share > CONCENTRATED for share in shares)} of {len(shares)}" if shares else "-"
        print(f"{MODELS[name]:<20}{summary(ratios, 5):>{WIDTH}}{count:>15}")
    pretrained = models["gpt2"]
    orthogonal = select(pretrained["runs"], construction="orthogonal", b=6)
    if orthogonal:
        values = [row["test"] / pretrained["test"] for row in orthogonal]
        print("GPT-2 small, orthogonal blocks at six bits", summary(values, 5))
    for note in notes:
        print(f"({note})")


def variant_rows(root):
    """Read the published sweeps or a fresh finetune.py output directory.

    The older sensitivity archive supplies only the one-bit rotated learned
    steps. All other Table 3 variants are in learned.json.
    """
    rows = []
    fresh = sorted((root / "finetune/variants").glob("*.json"))
    if fresh and any((root / f).exists() for f in ("sensitivity.json", "learned.json")):
        raise ValueError(f"{root}: keep fresh variant runs separate from the archived sweeps")
    if (root / "sensitivity.json").is_file():
        for r in json.loads((root / "sensitivity.json").read_text()):
            if r["method"] == "wbab:b=1:rot=1:lit=1":
                rows.append(dict(r, method="rotated-lsq"))
    if (root / "learned.json").is_file():
        rows.extend(json.loads((root / "learned.json").read_text()))
    for path in fresh:
        r = json.loads(path.read_text())
        if r["steps"] == 1600 and r["variant"] in ("exact", "surrogate", "scalar-lsq", "rotated-lsq"):
            rows.append(dict(r, method=r["variant"], mult=r["scale_mult"]))
    return rows


def learned_cell(rows, method, b):
    """Choose settings on validation B at seed 1337 and return all three runs.

    Scale variants select a multiplier at one bit. Scalar methods choose
    a weight learning rate per width with the step multiplier fixed at 1.
    An empty result means missing runs, an unsupported width, or a sweep
    whose optimum still needs bracketing.
    """
    group = select(rows, method=method, b=b)
    if method == "surrogate":
        # Section 3.5.5 repeats a fixed six-point sweep, including both endpoints.
        lr = 1e-3
        ladder = select(group, seed=1337, lr=lr)
        if b != 1 or sorted(r["mult"] for r in ladder) != [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
            return []
        mult = min(ladder, key=lambda r: (r["val_b"], r["mult"]))["mult"]
    elif method == "exact":
        # Reuse the paper’s fixed-scale weight rates, including for fresh runs.
        lr = {1: 1e-3, 2: 1e-3, 3: 3e-4, 6: 3e-4}[b]
        # The scale multiplier was chosen at one bit, then held fixed at every width.
        ladder = select(rows, method="exact", b=1, lr=1e-3, seed=1337)
        if not {0.1, 0.3, 1.0, 3.0, 10.0}.issubset({r["mult"] for r in ladder}):
            return []
        mult = min(ladder, key=lambda r: r["val_b"])["mult"]
        if mult in (min(r["mult"] for r in ladder), max(r["mult"] for r in ladder)):
            return []
    else:
        mult = 1.0
        ladder = select(group, seed=1337, mult=mult)
        if len({r["lr"] for r in ladder}) < 3:
            return []
        if method == "scalar-lsq":
            # The unrotated sweep compared rates that improved on the initial
            # checkpoint on A. The rotated sweep used the original choose_lr rule.
            moved = [r for r in ladder if r["selected_step"] > 0]
            rates = [r["lr"] for r in ladder]
            lr = min(moved, key=lambda r: (r["val_b"], r["lr"]))["lr"] if moved else min(rates)
            interior = not moved or min(rates) < lr < max(rates)
        else:
            lr, interior = choose_lr(ladder)
        if not interior:
            return []
    selected = select(group, lr=lr, mult=mult)
    if len({r["seed"] for r in selected}) != len(selected):
        raise ValueError(f"Duplicate records for {method} at {b} bits")
    return selected if {r["seed"] for r in selected} == {1337, 1338, 1339} else []


def main(directory):
    root = Path(directory)
    if not (root / "baseline.json").exists():
        raise SystemExit(
            f"{root / 'baseline.json'} is missing. Use train_baseline.py --evaluate with your checkpoint "
            f"and --record {root / 'baseline.json'}."
        )
    baseline = json.loads((root / "baseline.json").read_text())["test"]
    direct = [json.loads(p.read_text()) for p in sorted((root / "direct").glob("*.json"))]
    finetuned = [json.loads(p.read_text()) for p in sorted((root / "finetune").glob("*.json"))]

    def ratios(runs):
        return [r["test"] / baseline for r in runs]

    print(f"Baseline test perplexity {baseline:.4f}\n")
    print("Table 1: test perplexity / baseline without fine-tuning, over draws of G")
    print("b  " + "".join(f"{c:>{WIDTH}}" for c in CONSTRUCTIONS))
    for b in BITS:
        cells = [summary(ratios(select(direct, construction=c, b=b)), 5) for c in CONSTRUCTIONS]
        print(f"{b}  " + "".join(f"{c:>{WIDTH}}" for c in cells))

    table2(*load_models(root, baseline, direct))

    print("\nTable 3: test perplexity / baseline")
    print("without fine-tuning" + "".join(f"{m:>{WIDTH}}" for m in METHODS))
    for b in BITS:
        cells = [
            summary(ratios(select(direct, construction="hadamard", b=b)), 5),
            summary(ratios(select(finetuned, method="scalar", b=b, steps=0)), 1),
            summary(ratios(select(finetuned, method="rotated", b=b, steps=0)), 5),
        ]
        print(f"{b:<19}" + "".join(f"{c:>{WIDTH}}" for c in cells))
    print("with fine-tuning (learning rate)")
    for b in BITS:
        line = f"{b:<19}"
        for m in METHODS:
            runs = select(finetuned, method=m, b=b, steps=1600)
            lr, inside = choose_lr(select(runs, seed=1337))
            cell = summary(ratios(select(runs, lr=lr)), 3)
            if lr is not None:
                cell += f" ({lr:g})" + ("" if inside else "!")
            line += f"{cell:>{WIDTH}}"
        print(line)
    print(
        "(! = the chosen rate is at an end of the rates in this directory; to repeat the selection, extend the grid)"
    )

    variants = variant_rows(root)
    if variants:
        incomplete = False
        print("with fine-tuning and learned scales or step sizes (Table 3, last four rows)")
        print(f"{'bits':<19}" + "".join(f"{m:>{WIDTH}}" for m in METHODS))
        for b in BITS:
            cells = []
            for method in ("exact", "scalar-lsq", "rotated-lsq"):
                runs = learned_cell(variants, method, b)
                if runs:
                    # Match the precision of the six-bit scalar cells in Table 3.
                    digits = 4 if b == 6 and method != "exact" else 3
                    values = ratios(runs)
                    cells.append(
                        f"{statistics.mean(values):.{digits}f} +- {statistics.stdev(values):.{digits}f}"
                    )
                else:
                    incomplete = True
                    cells.append("not reported")
            print(f"{b:<19}" + "".join(f"{c:>{WIDTH}}" for c in cells))

        if incomplete:
            print("For unreported cells, check the validation sweep, the selected rate and seeds 1337–1339.")

    print("\nExtra, not in the paper: one bit, seed 1337, at the chosen rate, 6,400 against 1,600 steps")
    for m in METHODS:
        runs = select(finetuned, method=m, b=1, seed=1337)
        lr = choose_lr(select(runs, steps=1600))[0]
        long, short = (ratios(select(runs, steps=s, lr=lr)) for s in (6400, 1600))
        if long and short:
            print(f"  {m:8}{long[0]:.2f} (from {short[0]:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", nargs="?", default="results", help="run records (default: results/)")
    main(parser.parse_args().directory)
