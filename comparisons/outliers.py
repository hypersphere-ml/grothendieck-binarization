"""Rebuild the concentration measurements and outlier figures on the CPU."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from safetensors import safe_open

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


CHECKPOINTS = {"baseline": "Trained on WikiText-103", "gpt2": "Pretrained GPT-2 small"}
PROJECTIONS = {
    "attn.c_attn": "QKV",
    "attn.c_proj": "Attention out",
    "mlp.c_fc": "MLP in",
    "mlp.c_proj": "MLP out",
}


def read(path):
    return json.loads(path.read_text())


def uniform_concentration(n):
    """Estimate the mean largest squared coordinate of a random unit vector in R^n."""
    rng = np.random.default_rng(2251 + n)
    peaks = []
    for _ in range(32):
        squares = rng.normal(size=(512, n)) ** 2
        peaks.extend(squares.max(1) / squares.sum(1))
    return np.mean(peaks)


def projection_rows(checkpoint, get_weight, inputs, fixed, refs):
    """Combine each layer's concentration statistics with its fixed-input error slope."""
    if len(inputs) != 48:
        raise ValueError(f"{checkpoint} requires 48 projection records, found {len(inputs)}")
    prefix = "gpt2_" if checkpoint == "gpt2" else ""
    errors = {
        bits: [
            fixed[f"frozen_{prefix}hadamard_b{bits}_seed{seed}"]["per_layer"] for seed in range(1337, 1342)
        ]
        for bits in (1, 2, 3, 6)
    }
    # The widths have mean 3 and sum of squared deviations 14.
    rows = []
    for name, info in inputs.items():
        weights = get_weight(name).numpy().astype("float64")
        if weights.ndim != 2 or weights.shape[1] != info["n"]:
            raise ValueError(
                f"{checkpoint} {name} expects a weight matrix with {info['n']} columns, got {weights.shape}"
            )
        squares = weights**2
        squares /= squares.sum(1, keepdims=True)
        peaks = squares.max(1)
        slope = (
            sum((bits - 3) * np.mean([draw[name] for draw in draws]) for bits, draws in errors.items()) / 14
        )
        block, kind = name.split(".", 3)[2:]
        rows.append(
            dict(
                checkpoint=checkpoint,
                block=int(block) + 1,
                projection=PROJECTIONS[kind],
                name=name,
                width=info["n"],
                weight_mean=peaks.mean(),
                weight_max=peaks.max(),
                peak_row=int(peaks.argmax()) + 1,
                input_mean=info["input_top1"],
                slope=slope,
                uniform=refs[info["n"]],
            )
        )
    return rows


def summarize(checkpoint, rows, get_weight):
    """Print correlations and collect the two pairs of weight profiles for this checkpoint."""
    peak = max(rows, key=lambda x: x["weight_max"])
    steep = max(rows, key=lambda x: x["slope"])
    for key in ["weight_mean", "weight_max", "input_mean"]:
        x = [r[key] for r in rows]
        print(
            checkpoint,
            key,
            "median",
            np.median(x),
            "max",
            max(x),
            "r(slope)",
            np.corrcoef(x, [r["slope"] for r in rows])[0, 1],
        )
    print("largest weight coordinate", peak["name"], "steepest", steep["name"])
    narrow = [r for r in rows if r["width"] == 768]
    for field in ["input_mean", "weight_mean"]:
        print(
            checkpoint,
            field,
            "correlation at width 768",
            np.corrcoef([r[field] for r in narrow], [r["slope"] for r in narrow])[0, 1],
        )
    profiles = []
    for v in (peak, steep):
        W = get_weight(v["name"]).numpy().astype("float64")
        unit = W / np.linalg.norm(W, axis=1, keepdims=True)
        # Compare the most concentrated row with the middle row ranked by its peak.
        middle = np.argsort((unit**2).max(axis=1))[len(W) // 2]
        profiles.append((v, unit[v["peak_row"] - 1], unit[middle]))
    return profiles


def collect_measurements(args, refs):
    fixed = read(args.records / "fixed.json")
    records = []
    profiles = []

    def collect(checkpoint, get_weight):
        inputs = read(args.records / "per_layer" / f"{checkpoint}.json")["concentration"]
        rows = projection_rows(checkpoint, get_weight, inputs, fixed, refs)
        records.extend(rows)
        profiles.extend(summarize(checkpoint, rows, get_weight))

    baseline = torch.load(args.baseline, map_location="cpu", weights_only=True, mmap=True)
    collect("baseline", lambda name: baseline[name + ".weight"])

    with safe_open(str(args.gpt2), framework="pt") as pretrained:

        def gpt2_weight(name):
            # GPT-2 Conv1D stores weights transposed relative to nn.Linear.
            key = name + ".weight"
            if key not in pretrained.keys():
                key = key.removeprefix("transformer.")
            return pretrained.get_tensor(key).T

        collect("gpt2", gpt2_weight)
    return records, profiles


def plot_scatter(rows, out):
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.9))
    for i, m in enumerate(CHECKPOINTS):
        rs = [z for z in rows if z["checkpoint"] == m]
        y = np.array([float(z["slope"]) for z in rs])
        mlp = np.array([z["projection"].startswith("MLP") for z in rs])
        for col, key in enumerate(("weight_mean", "input_mean")):
            ax = axes[i, col]
            x = np.array([float(z[key]) for z in rs])
            r = f"{np.corrcoef(x, y)[0, 1]:.2f}"
            ax.plot(x[~mlp], y[~mlp], "bo", markersize=4, linewidth=0, label="Attention layers")
            ax.plot(x[mlp], y[mlp], "r^", markersize=4, linewidth=0, label="MLP layers")
            # Keep the published axes and expand them when fresh measurements fall outside.
            lower, upper = -0.002, 0.047 if i == 0 else 0.0156
            ax.set_ylim(min(lower, 1.05 * y.min()), max(upper, 1.05 * y.max()))
            ax.set_xlim(0, 1.12 * max(float(z[key]) for z in rows))
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1 if col == 0 else 0))
            ax.set_title(CHECKPOINTS[m] + r", $r=" + r + "$", fontsize=13)
            if col == 0:
                ax.set_ylabel("Slope per bit")
            if i == 1:
                ax.set_xlabel(
                    "Mean largest squared coordinate of " + ("weight rows" if col == 0 else "inputs")
                )
            j = int(np.argmax(y))
            ax.annotate(
                f"Block {rs[j]['block']} {rs[j]['projection']}",
                (x[j], y[j]),
                xytext=(-7, -1),
                ha="right",
                va="center",
                textcoords="offset points",
                fontsize=10,
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="0.85", linewidth=0.5)
            ax.set_axisbelow(True)
    axes[0, 0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "scatter.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def plot_profiles(profiles, out):
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 4.2), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.135, top=0.865, hspace=0.68, wspace=0.16)
    for j, (v, extreme, typical) in enumerate(profiles):
        ax = axes.flat[j]
        ix = np.arange(1, len(extreme) + 1)
        ax.plot(ix, extreme, lw=0.6, color="#161616", rasterized=False)
        ax.plot(ix, typical, lw=0.35, alpha=1, color="#898989")
        h = int(np.argmax(abs(extreme)))
        ax.scatter([h + 1], [extreme[h]], color="#161616", s=16)
        ax.set_title(
            f"Block {v['block']} {v['projection']}  $\\cdot$  row {v['peak_row']}  $\\cdot$  {100 * v['weight_max']:.1f}\\% peak",
            fontsize=9.2,
        )
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlim(0, len(ix) + 1)
        if j % 2 == 0:
            ax.set_ylabel("Unit row entry")
        if j > 1:
            ax.set_xlabel("Input coordinate")
        ax.grid(axis="y", color="0.9")
    fig.text(0.28, 0.95, "Largest peak across all matrices", ha="center", weight="bold")
    fig.text(0.76, 0.95, "Largest peak in the steepest projection", ha="center", weight="bold")
    fig.savefig(out / "profiles.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=Path("baseline.pt"))
    ap.add_argument("--gpt2", type=Path, help="local GPT-2 small model.safetensors")
    ap.add_argument("--records", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("runs/reports"))
    args = ap.parse_args()
    if not args.gpt2:
        from huggingface_hub import hf_hub_download

        args.gpt2 = Path(hf_hub_download("openai-community/gpt2", "model.safetensors"))
    torch.set_num_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    refs = {n: uniform_concentration(n) for n in (768, 3072)}
    records, profiles = collect_measurements(args, refs)
    with open(out / "projection_concentration.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "text.latex.preamble": r"\usepackage{amsmath,amssymb,bm}",
            "axes.labelsize": 13,
            "legend.fontsize": 11,
            "legend.frameon": False,
        }
    )  # as in figures/common.py
    plot_scatter(records, out)
    plot_profiles(profiles, out)
    print("uniform reference", refs)


if __name__ == "__main__":
    main()
