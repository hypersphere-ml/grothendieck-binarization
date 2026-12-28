"""Binarize the baseline's 48 body layers with f_G and N = b n, without fine-tuning, for one construction of G, one b and one
draw of G: the test perplexity (Table 1) and the scaled error on the first 16 validation windows (Table 2).

    python direct.py --construction hadamard --b 1 --seed 1337
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
import layers
import model as gpt


@torch.no_grad()
def scaled_error(model, tokens, device, windows=16):
    """Average the scaled layer errors over the first validation windows.

    Each layer contributes N times its squared sign-estimator error. Dividing
    by the total number of output entries weights layers by their row counts.
    The hook passes f_G to the next layer without surrogate rounding.
    """
    sse = {}

    def measure_and_forward(layer, inputs, _output):
        x_norm = inputs[0].norm(dim=-1, keepdim=True)
        x_hat = inputs[0] / x_norm.clamp_min(1e-8)
        W_hat = layer.weight / layer.weight.norm(dim=1, keepdim=True).clamp_min(1e-8)
        estimate = layer.estimate(x_hat)
        target = (2 / torch.pi) * torch.asin(F.linear(x_hat, W_hat).clamp(-1.0, 1.0))
        error, count = sse.get(layer, (0.0, 0))
        sse[layer] = error + (estimate - target).double().square().sum().item(), count + target.numel()
        return x_norm * (layer.D * torch.sin(estimate * torch.pi / 2.0)) + (
            0 if layer.bias is None else layer.bias
        )

    hooks = [layer.register_forward_hook(measure_and_forward) for _, layer in gpt.body(model)]
    try:
        model.eval()
        for i in range(windows):
            window = torch.from_numpy(tokens[i * data.BLOCK : (i + 1) * data.BLOCK + 1].astype(np.int64)).to(
                device
            )
            model(window[None, :-1], window[None, 1:])
    finally:
        for hook in hooks:
            hook.remove()
    return sum(layer.G.N * error for layer, (error, _) in sse.items()) / sum(
        count for _, count in sse.values()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--construction", choices=layers.CONSTRUCTIONS, required=True, help="the construction of G"
    )
    p.add_argument("--b", type=int, required=True, help="N = b n")
    p.add_argument("--seed", type=int, required=True, help="the draw of G")
    p.add_argument("--baseline", default="baseline.pt", help="the baseline checkpoint (default %(default)s)")
    p.add_argument("--data", default="data", help="the token cache (default %(default)s)")
    p.add_argument(
        "--out", default="runs/direct", help="the directory of the run records (default %(default)s)"
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.b <= 0:
        p.error("--b must be positive")

    splits = data.load(a.data)
    model = gpt.load(a.baseline, a.device)
    layers.binarize(model, a.construction, a.b, a.seed)
    result = dict(
        construction=a.construction,
        b=a.b,
        seed=a.seed,
        test=data.perplexity(model, splits["test"], a.device),
        scaled_error=scaled_error(model, splits["validation"], a.device),
    )
    print(result)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.construction}_b{a.b}_seed{a.seed}.json").write_text(
        json.dumps(result, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
