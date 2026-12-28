"""Compare one-bit decoders with the rotation and input data held fixed.

The record IDs follow comparisons/README.md. For mean sign product z and
angle u = pi*z/2, the four basic signals before bias are

    1  A*z              scalar scale, linear
    2  A*(2/pi)*sin(u)  scalar scale, sine
    3  B*u              hypersphere scale, linear
    4  B*sin(u)         hypersphere scale, sine

A is the product of rotated L1 norms divided by width. B is the product
of L2 norms. Record 2s uses the scalar implementation's sign arithmetic.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import layers
import model
import numpy as np
import torch
import torch.nn.functional as F

WINDOW = 1024
REFERENCE_SEED = 1437
TEST_WINDOWS = 280
VALIDATION_WINDOWS = 16
PI = math.pi


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.cpu().to(torch.int8).numpy().tobytes())
    return h.hexdigest()


def make(seed, kind, checkpoint):
    net = model.load(checkpoint, "cuda").eval()
    if kind == "sq":
        layers.quantize(net, 1, seed)
        blocks = [layer.rotation for n, layer in model.body(net)]
    else:
        layers.binarize(net, "hadamard", 1, seed)
        blocks = [layer.G for n, layer in model.body(net)]
    if len(blocks) != 48:
        raise ValueError(f"Expected 48 GPT-2 projections, found {len(blocks)}")
    signs = [g.signs for g in blocks]
    return net, digest(signs)


class Decoder(torch.nn.Module):
    """Evaluate formulas and collect fixed-input measurements for one projection."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.n = layer.G.N
        self.rotation_scale = 1 / math.sqrt(self.n)
        self.weight_signs = layer.G(layer.weight).sign()
        self.rotated_weight = layer.G(layer.weight) * self.rotation_scale
        self.mean_abs_weight = self.rotated_weight.abs().mean(-1)
        # Match ScalarLinear.forward exactly. Replacing w + (q - w) by q
        # changes FP32 rounding and can change the downstream token losses.
        rounded, _ = layers.round_scalar(self.rotated_weight, 1, ())
        self.quantized_weight = self.rotated_weight + (rounded - self.rotated_weight)
        self.unit_weight = layer.weight / layer.weight.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.cell = "1"
        self.norm_match = 1.0
        self.mode = "common"
        self.acc = []

    def parts(self, x):
        """Return input norm, normalized signs, z, rotated input, A and u."""
        layer = self.layer
        norm = x.norm(dim=-1, keepdim=True)
        sx = layer.G(x / norm.clamp_min(1e-8)).sign()
        z = sx @ self.weight_signs.T / self.n
        xr = layer.G(x) * self.rotation_scale
        a = xr.abs().mean(-1, keepdim=True) * self.mean_abs_weight * self.n
        u = z * PI / 2.0
        return norm, sx, z, xr, a, u

    def forward(self, x):
        layer = self.layer
        if self.cell == "fp":
            return F.linear(x, layer.weight, layer.bias)
        norm, sx, z, xr, a, u = self.parts(x)
        sin = u.sin()
        raw1 = a * z
        raw2 = a * (sin * (2 / PI))
        raw3 = norm * (layer.D * u)
        raw4 = norm * (layer.D * sin)
        if self.cell == "measure":
            return self.measure(x, sx, z, xr, raw1, raw2, raw3, raw4)
        if self.mode == "common":
            y = {
                "1": raw1 * 1.0,
                "2": raw2,
                "3": raw3,
                "4": raw4 * 1.0,
                "1g": raw1 * (PI**2 / 4),
                "4r": raw4 * (4 / PI**2),
                "3m": raw3 * self.norm_match,
            }[self.cell]
            return y + layer.bias
        if self.cell in ("1", "1g"):
            # Native SQ reduction in all SQ variants. Apply corrections to the pre-bias signal.
            xq = layers.round_scalar(xr, 1, ())[0]
            bias_output = F.linear(xq, self.quantized_weight, layer.bias)
            signal = F.linear(xq, self.quantized_weight)
            gain = 1.0 if self.cell == "1" else PI**2 / 4
            delta = signal * gain - signal
            return bias_output + delta
        y = raw4 if self.cell in ("4", "4r") else raw3
        gain = {"4": 1.0, "4r": 4 / PI**2, "3": 1.0, "3m": self.norm_match}[self.cell]
        surrogate = layer.D * F.linear(x, self.unit_weight) + layer.bias
        # Preserve the addition and subtraction used by HypersphereLinear
        # even under no_grad. Their rounding matters for the endpoint check.
        return (y * gain + layer.bias) + surrogate - surrogate

    def measure(self, x, sx, z, xr, raw1, raw2, raw3, raw4):
        """Collect diagnostics, then pass the original activations to the next layer."""
        layer = self.layer
        target = F.linear(x, layer.weight)
        native1 = F.linear(layers.round_scalar(xr, 1, ())[0], self.quantized_weight)
        native4 = layer(x)

        def sq(v):
            return v.square().sum(dtype=torch.float64)

        # The first ten fields are totals across tokens. Each of the four
        # signals then contributes power, squared error and dot product.
        counts = [
            sq(target),
            sq(raw1 - native1),
            sq((raw4 + layer.bias) - native4),
            (sx == 0).sum(),
            (sx != xr.sign()).sum(),
            z.abs().sum(dtype=torch.float64),
            (z.abs() > 0.05).sum(),
            (z.abs() > 0.2).sum(),
            z.numel() * z.new_ones(()),
            sx.numel() * sx.new_ones(()),
        ]
        for y in (raw1, raw2, raw3, raw4):
            counts.extend((sq(y), sq(y - target), (y * target).sum(dtype=torch.float64)))
        self.acc.append(torch.stack(counts))
        return F.linear(x, layer.weight, layer.bias)

    def summary(self):
        z = torch.stack(self.acc).sum(0).tolist()
        d = dict(
            target=z[0],
            sq_round=z[1],
            h_round=z[2],
            ties=z[3],
            different=z[4],
            sumabs=z[5],
            over05=z[6],
            over2=z[7],
            scores=z[8],
            inputs=z[9],
            weight_ties=int((self.weight_signs == 0).sum()),
        )
        for j in range(4):
            power, err, dot = z[10 + 3 * j : 13 + 3 * j]
            d[str(j + 1)] = dict(power=power, err=err, dot=dot)
        d["norm_match"] = math.sqrt(d["4"]["power"] / d["3"]["power"])
        return d


class Extension(Decoder):
    """Evaluate the controls alongside the reference decoders.

    The suffixes s and h select scalar and hypersphere sign arithmetic.
    The suffix p perturbs the gain, g and r rescale it by pi²/4 and its
    reciprocal, and 3m matches the output norm of 4 on validation inputs.
    """

    def forward(self, x):
        if self.cell in ("fp", "measure", "1", "3", "4", "1g", "3m", "4r"):
            return super().forward(x)
        layer = self.layer
        norm, sx, z, xr, a, u = self.parts(x)
        if self.cell == "bins":
            return self.bins(x, norm, sx, z, xr, a, u)
        if self.cell in ("2s", "1p"):
            xq = layers.round_scalar(xr, 1, ())[0]
            base = F.linear(xq, self.quantized_weight, layer.bias)
            if self.cell == "2s":
                zs = xr.sign() @ self.weight_signs.T / self.n
                correction = a * ((zs * PI / 2).sin() * (2 / PI) - zs)
            else:
                signal = F.linear(xq, self.quantized_weight)
                correction = signal * (1 + 2**-20) - signal
            return base + correction
        if self.cell == "1h":
            y = a * z
        elif self.cell == "2h":
            y = a * (u.sin() * (2 / PI))
        elif self.cell == "1gh":
            y = (a * z) * (PI**2 / 4)
        elif self.cell == "4p":
            y = norm * (layer.D * u.sin()) * (1 + 2**-20)
        else:
            raise ValueError(self.cell)
        surrogate = layer.D * F.linear(x, self.unit_weight) + layer.bias
        return (y + layer.bias) + surrogate - surrogate

    def bins(self, x, norm, sx, z, xr, a, u):
        layer = self.layer
        y = F.linear(x, layer.weight)
        cosine = F.linear(x / norm.clamp_min(1e-8), self.unit_weight).abs()
        sign = xr.sign()
        zs = sign @ self.weight_signs.T / self.n
        c1 = a * z
        c2 = a * (u.sin() * (2 / PI))
        c3 = norm * (layer.D * u)
        c4 = norm * (layer.D * u.sin())
        xq = layers.round_scalar(xr, 1, ())[0]
        c2s = F.linear(xq, self.quantized_weight) + a * ((zs * PI / 2).sin() * (2 / PI) - zs)
        # Stored bin records begin with three diagnostics. Each cosine bin
        # then holds a count, target energy and six squared errors in order
        # 1h, 2h, 3, 4, 3m, 2s. See comparisons.report.one_bit.
        fields = [
            (sign == 0).sum(),
            (sign != sx).sum(),
            (c2s - a * ((zs * PI / 2).sin() * (2 / PI))).square().sum(dtype=torch.float64),
        ]
        for lo, hi in [(-1, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]:
            mask = (cosine > lo) & (cosine <= hi)
            fields.extend([mask.sum(), (mask * y.square()).sum(dtype=torch.float64)])
            for pred in [c1, c2, c3, c4, c3 * self.norm_match, c2s]:
                fields.append((mask * (pred - y).square()).sum(dtype=torch.float64))
        self.acc.append(torch.stack(fields))
        return F.linear(x, layer.weight, layer.bias)


def score(net, tok, n):
    if len(tok) < n * WINDOW + 1:
        raise ValueError(f"Expected {n} full windows with next-token targets")
    losses = []
    for i in range(n):
        s = tok[i * WINDOW : (i + 1) * WINDOW + 1]
        losses.append(net(s[None, :-1], s[None, 1:]))
    values = torch.stack(losses).double().cpu().tolist()
    if len(values) != n or not all(math.isfinite(x) for x in values):
        raise ValueError(f"Expected {n} finite window losses")
    return values


def reference_losses(seed, checkpoint, test):
    """Score the unmodified release implementations for the endpoint checks."""
    record = dict(seed=seed, device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    if seed == REFERENCE_SEED:
        record["fp"] = score(model.load(checkpoint, "cuda").eval(), test, TEST_WINDOWS)
    for family in ("sq", "h"):
        net, signs = make(seed, family, checkpoint)
        if record.setdefault("signs", signs) != signs:
            raise ValueError("different sign rotations")
        record[family] = score(net, test, TEST_WINDOWS)
        if seed == REFERENCE_SEED:
            record[family + "_repeat"] = score(net, test, TEST_WINDOWS)
            if record[family] != record[family + "_repeat"]:
                raise RuntimeError("non-repeatable endpoint")
        del net
    return record


@torch.no_grad()
def evaluate(seed, checkpoint, valid, test):
    """Check both endpoints before evaluating any matched controls."""
    record = reference_losses(seed, checkpoint, test)
    net, signs = make(seed, "h", checkpoint)
    if record["signs"] != signs:
        raise ValueError("different rotations")
    dec = {}
    for name, layer in model.body(net):
        dec[name] = Extension(layer)
        net.set_submodule(name, dec[name])

    def select(cell, part=False, mode="native"):
        for name, layer in dec.items():
            layer.cell = cell if not part or name.endswith("attn.c_proj") else "fp"
            layer.mode = mode
            layer.acc.clear()

    for cell, ref in [("1", "sq"), ("4", "h")]:
        if seed == REFERENCE_SEED:
            select(cell, mode="common")
            record["common_" + cell] = score(net, test, TEST_WINDOWS)
        select(cell)
        record[cell] = score(net, test, TEST_WINDOWS)
        if record[cell] != record[ref]:
            raise RuntimeError(f"cell {cell} did not reproduce every reference loss")
    # The scale for 3m is computed once per matrix, using only the validation inputs.
    select("measure")
    fp_loss = score(net, valid, VALIDATION_WINDOWS)
    record["fixed"] = {n: x.summary() for n, x in dec.items()}
    for n, x in dec.items():
        x.norm_match = record["fixed"][n]["norm_match"]
    select("bins")
    if score(net, valid, VALIDATION_WINDOWS) != fp_loss:
        raise RuntimeError("fixed inputs changed during binning")
    record["bins"] = {n: torch.stack(x.acc).sum(0).tolist() for n, x in dec.items()}
    # Controls run on all projections or just the 12 attention outputs.
    for part, arms in [(False, "2s 3 4r 3m 1g 1h 2h 1gh 1p 4p"), (True, "1 2s 3 4 1h 2h")]:
        for cell in arms.split():
            name = ("part_" if part else "") + cell
            print("scoring", seed, name, flush=True)
            select(cell, part)
            record[name] = score(net, test, TEST_WINDOWS)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("baseline.pt"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, choices=range(1437, 1442), required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/one_bit"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out / f"{args.seed}.json"
    if target.exists():
        parser.error(f"{target} exists. Choose a fresh directory.")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def load(split):
        data = np.load(args.data / f"wikitext103_{split}.npy")
        return torch.from_numpy(data.astype(np.int64)).cuda()

    result = evaluate(args.seed, args.baseline, load("validation"), load("test"))
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
    tmp.rename(target)
