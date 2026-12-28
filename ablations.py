"""Measurements with fixed inputs (Section 3.4) and partial replacement (Section 3.6).

The stored records supply the configuration names, bit schedules and seeds. Outputs are
computed from the checkpoint and tokens. Use a separate output directory for each checkpoint.
"""

import argparse
import copy
import json
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import data
import layers
import model
import per_layer

RESULTS = Path(__file__).parent / "results"


def width(row, name):
    """Return the number of Hadamard blocks, or zero to keep a floating-point layer.

    Explicit allocations give a width by layer or projection type. Uniform
    schedules select a whole group, a projection type, a block or half the model.
    """
    _, _, index, group, layer = name.split(".")
    if "bits_by_layer" in row:
        return row["bits_by_layer"][name]
    if "bits_by_kind" in row:
        return row["bits_by_kind"][f"{group}.{layer}"]
    config, b, block = row["config"], row["b"], int(index)
    if config in ("all", group, f"type_{group}_{layer}", f"only_block{block}"):
        return b
    if config == ("blocks0-5" if block < 6 else "blocks6-11"):
        return b
    return 0


def replace(net, row):
    torch.manual_seed(row["seed"])
    count = weights = bits = 0
    for name, layer in model.body(net):
        b = width(row, name)
        # Draw even the projections we discard to preserve the full-model random stream.
        projection = layers.HadamardBlocks(layer.in_features, b or row["b"], layer.weight.device)
        if b:
            net.set_submodule(name, layers.HypersphereLinear(layer, projection))
            count += 1
            weights += layer.weight.numel()
            bits += layer.weight.numel() * b
    if (count, weights, bits) != (row["layers_replaced"], row["weights_replaced"], row["sign_bits"]):
        raise ValueError(f"Inconsistent replacement schedule for {row['config']}")


class Rotated(nn.Module):
    """Extra control applying the same independent orthogonal rotation to inputs and weights."""

    def __init__(self, projection, n, generator, device):
        super().__init__()
        self.projection = projection
        self.N = projection.N
        q, r = torch.linalg.qr(torch.randn(n, n, device=device, generator=generator, dtype=torch.float64))
        self.register_buffer("Q", (q * torch.sign(torch.diagonal(r)).unsqueeze(0)).float())

    def forward(self, x):
        return self.projection(x @ self.Q.T)


@torch.no_grad()
def fixed(net, row, tokens, device, count=16):
    """Measure each projection on inputs from the floating-point model.

    Only the six-bit baseline Hadamard runs supply the MLP output errors in Section 3.6.
    """
    rotated = row["construction"] == "hadamard_rotated"
    layers.binarize(net, "hadamard" if rotated else row["construction"], row["b"], row["seed"])
    if rotated:
        # A separate stream for the optional rotation preserves the original draw of G.
        gen = torch.Generator(device=device).manual_seed(row["seed"] + 5000)
        for _, layer in model.body(net):
            layer.G = Rotated(layer.G, layer.weight.shape[1], gen, device)
    errors, sizes, output = {}, {}, {}
    measure_mlp = (
        row.get("model", "baseline") == "baseline" and row["construction"] == "hadamard" and row["b"] == 6
    )

    def measure(name):
        def hook(layer, inputs, _output):
            x = inputs[0]
            unit = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            w = layer.weight / layer.weight.norm(dim=1, keepdim=True).clamp_min(1e-8)
            target = (2 / torch.pi) * torch.asin(F.linear(unit, w).clamp(-1, 1))
            estimate = layer.estimate(unit)
            diff = estimate - target
            if measure_mlp and ".mlp." in name:
                # Section 3.6: compare the two layer outputs on the same input before adding bias.
                approx = x.norm(dim=-1, keepdim=True) * (layer.D * torch.sin(estimate * torch.pi / 2))
                ref = F.linear(x, layer.weight).double()
                record = output.setdefault(name, dict(error_sq=0.0, target_sq=0.0))
                record["error_sq"] += (approx.double() - ref).square().sum().item()
                record["target_sq"] += ref.square().sum().item()
            errors[name] = errors.get(name, 0.0) + diff.double().square().sum().item()
            sizes[name] = sizes.get(name, 0) + target.numel()
            # Later layers must receive exactly the original model's activations.
            return F.linear(x, layer.weight, layer.bias)

        return hook

    handles = [layer.register_forward_hook(measure(n)) for n, layer in model.body(net)]
    try:
        net.eval()
        losses = [net(x, y).item() for x, y in per_layer.windows(tokens, device, count)]
    finally:
        for handle in handles:
            handle.remove()
    sums = {n: layer.G.N * errors[n] for n, layer in model.body(net)}
    return dict(
        mlp_errors=output,
        per_layer={n: value / sizes[n] for n, value in sums.items()},
        scaled_error=sum(sums.values()) / sum(sizes.values()),
        fp_loss_16_windows=sum(losses) / len(losses),
    )


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase", choices=["fixed", "partial"], help="measure fixed-input error or replace a subset of layers"
    )
    p.add_argument("--baseline", default="baseline.pt")
    p.add_argument("--gpt2", help="local GPT-2 small model.safetensors")
    p.add_argument("--data", default="data")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--only", default="", help="regular expression on run names")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (args.phase + ".json")
    ref_path = RESULTS / path.name
    if path.resolve() == ref_path.resolve():
        p.error("choose an output directory outside results/")
    ref = json.loads(ref_path.read_text())
    partial = args.phase == "partial"
    # Partial runs live under "runs" alongside a baseline score. Fixed runs are keyed directly.
    plan = ref["runs"] if partial else ref
    if partial and any(row.get("model", "baseline") != "baseline" for row in plan.values()):
        p.error("The partial-replacement runs share one baseline perplexity and require the baseline model")
    runs = json.loads(path.read_text()) if path.exists() else ({"runs": {}} if partial else {})
    completed = runs["runs"] if partial else runs
    keys = [k for k in plan if re.search(args.only, k) and k not in completed]
    if not keys:
        print("No new runs match the selection.")
        return
    measurements = {"test", "per_layer", "scaled_error", "fp_loss_16_windows", "mlp_errors"}
    splits = data.load(args.data)
    for source in ("baseline", "gpt2"):
        selected = [k for k in keys if plan[k].get("model", "baseline") == source]
        if not selected:
            continue
        if source == "baseline":
            fp = model.load(args.baseline, args.device)
        else:
            if not args.gpt2:
                from huggingface_hub import hf_hub_download

                args.gpt2 = hf_hub_download(*per_layer.GPT2)
            fp = per_layer.load_gpt2(args.gpt2, args.device)
        fp.eval()
        if partial and "test" not in runs:
            runs["test"] = data.perplexity(fp, splits["test"], args.device)
        for key in selected:
            # Copy the published configuration and compute fresh measurements below.
            row = {k: v for k, v in plan[key].items() if k not in measurements}
            net = copy.deepcopy(fp)
            if partial:
                replace(net, row)
                row["test"] = data.perplexity(net, splits["test"], args.device)
                print(key, row["test"] / runs["test"], flush=True)
            else:
                row.update(fixed(net, row, splits["validation"], args.device))
                print(key, row["scaled_error"], flush=True)
            del net
            completed[key] = row
            save(path, runs)
        del fp


if __name__ == "__main__":
    main()
