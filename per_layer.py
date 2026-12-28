"""The measurements of direct.py for each of the 48 body layers (Table 2 and Section 3.4), on the baseline or on the
pretrained GPT-2 small checkpoint, which has the baseline's architecture.

    python per_layer.py --model baseline
    python per_layer.py --model gpt2       # downloads the checkpoint (548 MB) from Hugging Face on first use

For Hadamard and orthogonal blocks, each b and each draw of G, the model is binarized without fine-tuning as in
direct.py and the record holds its test perplexity and, per layer, over the first 16 validation windows: the scaled
error, and the relative error of the layer's output before and after the sin map. The record also holds, per layer,
how concentrated the inputs of the floating-point model are. Resume a run in the same directory.
Use a fresh --out directory when the checkpoint, device or software changes.
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data
import layers
import model as gpt

BITS = (1, 2, 3, 6)
SEEDS = (1337, 1338, 1339, 1340, 1341)
GPT2 = ("openai-community/gpt2", "model.safetensors")
TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def load_gpt2(path, device):
    """OpenAI's GPT-2 small as this repository's GPT: its Conv1D weights transposed, and the tanh form of GELU that it
    was trained with."""
    from safetensors.torch import load_file

    state = {}
    for key, value in load_file(path).items():
        key = key if key.startswith(("transformer.", "lm_head.")) else "transformer." + key
        if key.endswith((".attn.bias", ".attn.masked_bias")):  # the causal mask, not parameters
            continue
        state[key] = (value.t() if key.endswith(TRANSPOSED) else value).contiguous()
    state["lm_head.weight"] = state["transformer.wte.weight"]
    model = gpt.GPT()
    model.load_state_dict(state, strict=True)
    for module in model.modules():
        if isinstance(module, nn.GELU):
            module.approximate = "tanh"
    return model.to(device)


def windows(tokens, device, count):
    for i in range(count):
        window = torch.from_numpy(tokens[i * data.BLOCK : (i + 1) * data.BLOCK + 1].astype(np.int64)).to(
            device
        )
        yield window[None, :-1], window[None, 1:]


@torch.no_grad()
def loader_check(model, tokens, device):
    """The loss of load_gpt2's model and of transformers' GPT2LMHeadModel on the first test window."""
    from transformers import GPT2LMHeadModel

    reference = GPT2LMHeadModel.from_pretrained(GPT2[0]).to(device).eval()
    x, y = next(windows(tokens, device, 1))
    logits = reference(x).logits
    return dict(
        loss=model(x, y).item(),
        transformers_loss=F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item(),
    )


@torch.no_grad()
def concentration(model, tokens, device, count=16):
    """Per body layer, the mean over its inputs x_t of the largest squared coordinate of x_t / ||x_t||. A uniformly
    random direction in 768 dimensions gives about 0.015. A coordinate vector gives 1."""
    sums = {}

    def record(name):
        def measure(layer, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1]).double()
            unit = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            total, tokens_seen = sums.get(name, (0.0, 0))
            sums[name] = total + unit.square().amax(dim=-1).sum().item(), tokens_seen + x.shape[0]

        return measure

    hooks = [layer.register_forward_pre_hook(record(name)) for name, layer in gpt.body(model)]
    try:
        model.eval()
        for x, y in windows(tokens, device, count):
            model(x, y)
    finally:
        for hook in hooks:
            hook.remove()
    return {
        name: dict(n=layer.weight.shape[1], input_top1=sums[name][0] / sums[name][1])
        for name, layer in gpt.body(model)
    }


@torch.no_grad()
def errors(model, tokens, device, count=16):
    """direct.py's scaled_error, kept per layer. Each layer outputs f_G itself, so the inputs are those of the binarized
    model. Also per layer, the relative error sqrt(sum ||a - b||^2 / sum ||b||^2) of the estimate against
    (2/pi) arcsin(W_hat x_hat) (before the sin map) and of f_G(x; W) without the bias against W x (after it).
    Each by_type pair holds the sums of squared output errors and squared reference outputs."""
    rows = {}

    def record(name):
        def measure(layer, inputs, output):
            x = inputs[0]
            x_norm = x.norm(dim=-1, keepdim=True)
            x_hat = x / x_norm.clamp_min(1e-8)
            W_hat = layer.weight / layer.weight.norm(dim=1, keepdim=True).clamp_min(1e-8)
            estimate = layer.estimate(x_hat)
            target = (2 / torch.pi) * torch.asin(F.linear(x_hat, W_hat).clamp(-1.0, 1.0))
            f_G = x_norm * (layer.D * torch.sin(estimate * torch.pi / 2.0))
            Wx = F.linear(x, layer.weight)
            row = rows.setdefault(
                name, dict(N=layer.G.N, count=0, error=0.0, target=0.0, output_error=0.0, output=0.0)
            )
            row["count"] += target.numel()
            row["error"] += (estimate - target).double().square().sum().item()
            row["target"] += target.double().square().sum().item()
            row["output_error"] += (f_G - Wx).double().square().sum().item()
            row["output"] += Wx.double().square().sum().item()
            return f_G + (0 if layer.bias is None else layer.bias)

        return measure

    hooks = [layer.register_forward_hook(record(name)) for name, layer in gpt.body(model)]
    try:
        model.eval()
        for x, y in windows(tokens, device, count):
            model(x, y)
    finally:
        for hook in hooks:
            hook.remove()

    def total(key):
        return sum(row[key] for row in rows.values())

    return dict(
        scaled_error=sum(row["N"] * row["error"] for row in rows.values()) / total("count"),
        error_before_sin=math.sqrt(total("error") / total("target")),
        error_after_sin=math.sqrt(total("output_error") / total("output")),
        by_type={
            kind: [
                sum(row[k] for n, row in rows.items() if n.endswith("." + kind))
                for k in ("output_error", "output")
            ]
            for kind in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
        },
        layers={
            name: dict(
                scaled_error=row["N"] * row["error"] / row["count"],
                error_before_sin=math.sqrt(row["error"] / row["target"]),
                error_after_sin=math.sqrt(row["output_error"] / row["output"]),
            )
            for name, row in rows.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=("baseline", "gpt2"), required=True)
    p.add_argument("--baseline", default="baseline.pt", help="the baseline checkpoint (default %(default)s)")
    p.add_argument("--gpt2", help="GPT-2 small's model.safetensors (default: downloaded from Hugging Face)")
    p.add_argument(
        "--check-loader",
        action="store_true",
        help="gpt2: also compare the loaded model's loss with transformers' (needs transformers)",
    )
    p.add_argument("--data", default="data", help="the token cache (default %(default)s)")
    p.add_argument(
        "--out",
        default="runs/per_layer",
        help="use a fresh directory for each checkpoint and setup (default %(default)s)",
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    splits = data.load(a.data)
    if a.model == "baseline":
        fp = gpt.load(a.baseline, a.device)
    else:
        if a.gpt2 is None:
            from huggingface_hub import hf_hub_download

            a.gpt2 = hf_hub_download(*GPT2)
        fp = load_gpt2(a.gpt2, a.device)
    fp.eval()

    path = Path(a.out) / f"{a.model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(path.read_text()) if path.exists() else dict(model=a.model)

    def save():
        # A partial write must not erase the last complete set of measurements.
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1) + "\n")
        tmp.replace(path)

    if "test" not in record:
        record["test"] = data.perplexity(fp, splits["test"], a.device)
        record["concentration"] = concentration(fp, splits["validation"], a.device)
        save()
    if a.check_loader and a.model == "gpt2" and "loader_check" not in record:
        record["loader_check"] = loader_check(fp, splits["test"], a.device)
        save()
    print(f"{a.model}: test perplexity {record['test']:.4f}", flush=True)

    cells = record.setdefault("direct", {})
    for seed in SEEDS:
        for construction in ("hadamard", "orthogonal"):
            for b in BITS:
                key = f"{construction}_b{b}_seed{seed}"
                if key in cells:
                    continue
                model = copy.deepcopy(fp)
                layers.binarize(model, construction, b, seed)
                cells[key] = dict(
                    construction=construction,
                    b=b,
                    seed=seed,
                    test=data.perplexity(model, splits["test"], a.device),
                    **errors(model, splits["validation"], a.device),
                )
                save()
                print(
                    f"{key}: test {cells[key]['test']:.5g}  scaled error {cells[key]['scaled_error']:.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
