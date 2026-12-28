"""Three-bit weight-only GPTQ, adapted to model.py from the release. See comparisons/README.md."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

# The paper compares GPTQ and nearest rounding on this exact checkpoint and split.
BASELINE_SHA256 = "cbe0114fb5c91cb8e3101bccb288194a6d9a73c44c64260d2bf9c3210b14404a"
TEST_SHA256 = "2f73d1117531192cdeab83d85a4038deb296a031a9c71e9020a0f8cfce1f5815"


def grid(W, group):
    """One affine grid per contiguous group per row. Return spacing and zero code."""
    v = W.reshape(len(W), -1, group)
    lo = v.amin(-1).clamp_max(0)
    hi = v.amax(-1).clamp_min(0)
    span = hi - lo
    s = torch.where(span > 0, span / 7, torch.ones_like(span))
    return s, (-lo / s).round().clamp(0, 7)


def project(x, s, z):
    return ((x / s).round().add(z).clamp_(0, 7) - z) * s


def solve(W, H, groupsize=128, blocksize=128):
    """Return dequantized weights on the original per-row or per-group grid.

    Use GPTQ (Frantar et al., Algorithm 1) when H is the input Gram matrix.
    With H=None, round each weight independently on exactly the same grid.
    A group size of zero selects one grid per row.
    """
    n = W.shape[1]
    g = groupsize or n
    if g < 1 or n % g or blocksize < 1:
        raise ValueError("The group size must divide the row width and block size must be positive")
    s, z = grid(W, g)
    if H is None:
        return project(W.reshape(len(W), -1, g), s[..., None], z[..., None]).reshape_as(W)
    M = W.clone()
    G = H.clone()
    dead = G.diagonal() == 0
    G[dead, dead] = 1
    M[:, dead] = 0
    G.diagonal().add_(G.diagonal().mean() * 0.01)
    inv = torch.cholesky_inverse(torch.linalg.cholesky(G))
    U = torch.linalg.cholesky(inv, upper=True)
    quantized = torch.empty_like(W)
    for start in range(0, n, blocksize):
        end = min(start + blocksize, n)
        part = M[:, start:end].contiguous()
        errors = torch.empty_like(part)
        # Compensate for each rounded column within the current block immediately.
        for j in range(start, end):
            r = j - start
            q = project(part[:, r], s[:, j // g], z[:, j // g])
            quantized[:, j] = q
            e = (part[:, r] - q) / U[j, j]
            errors[:, r] = e
            part[:, r:] -= e[:, None] * U[j, j:end]
        # Update all remaining blocks with a single matrix multiplication.
        if end < n:
            M[:, end:].addmm_(errors, U[start:end, end:], alpha=-1)
    codes = quantized.reshape(len(W), -1, g) / s[..., None] + z[..., None]
    # Allow for floating-point roundoff when recovering codes from dequantized weights.
    if not ((codes - codes.round()).abs().max() < 1e-4 and codes.min() > -1e-4 and codes.max() < 7.0001):
        raise ValueError("GPTQ produced weights outside the three-bit grid")
    return quantized


def test():
    # Reference updates by solving the remaining free problem after each fixed column.
    gen = torch.Generator().manual_seed(827)
    for g in (4, 12):
        for _ in range(5):
            w = torch.randn(7, 12, dtype=torch.float64, generator=gen)
            x = torch.randn(100, 12, dtype=w.dtype, generator=gen)
            h = x.T @ x
            d = h + torch.eye(12, dtype=w.dtype) * h.diagonal().mean() * 0.01
            s, z = grid(w, g)
            ref = w.clone()
            for j in range(12):
                residual = ref[:, :j] - w[:, :j]
                rest = w[:, j:] - torch.linalg.solve(d[j:, j:], d[j:, :j] @ residual.T).T
                ref[:, j] = project(rest[:, 0], s[:, j // g], z[:, j // g])
            for b in (1, 5, 12):
                torch.testing.assert_close(solve(w, h, g, b), ref, atol=0, rtol=0)
            if g == 12:
                torch.testing.assert_close(solve(w, h, groupsize=0), ref, atol=0, rtol=0)
            torch.testing.assert_close(
                solve(w, torch.eye(12, dtype=w.dtype), g), solve(w, None, g), atol=0, rtol=0
            )
    print("Independent constrained solves, diagonal control and three block sizes passed.", flush=True)


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_calibration_windows(train_file, seed, output):
    """Save the 128 disjoint training windows used by both grid settings."""
    train = np.load(train_file, mmap_mode="r")
    if train.shape != (119_721_489,):
        raise ValueError(f"Unexpected WikiText-103 training split in {train_file}")
    positions = np.random.default_rng(seed).choice(len(train) // 1024, size=128, replace=False) * 1024
    if np.any(np.diff(np.sort(positions)) < 1024):
        raise ValueError("GPTQ calibration windows overlap")
    np.save(output, np.stack([train[i : i + 1024] for i in positions]).astype(np.uint16))
    return positions


def input_grams(block, targets, batches):
    """Measure all four projection inputs before quantizing any part of this block."""
    grams = {}

    def capture(module, inputs):
        x = inputs[0].flatten(0, 1)
        if module in grams:
            grams[module].addmm_(x.T, x)
        else:
            grams[module] = x.T @ x

    handles = [layer.register_forward_pre_hook(capture) for _, layer in targets]
    try:
        for batch in batches:
            block(batch)
    finally:
        for handle in handles:
            handle.remove()
    return grams


@torch.no_grad()
def quantize_body(net, calibration, group, use_gptq, stop_file):
    """Quantize in block order, forwarding each quantized block's outputs to the next."""
    import model

    transformer = net.transformer
    batches = []
    if use_gptq:
        positions = torch.arange(calibration.shape[1], device=calibration.device)
        batches = [transformer.wte(t) + transformer.wpe(positions) for t in calibration.split(4)]

    projections = model.body(net)
    if len(projections) != 48:
        raise ValueError(f"Expected 48 GPT-2 projections, found {len(projections)}")
    rows = []
    for index, block in enumerate(transformer.h):
        if stop_file.exists():
            raise SystemExit(f"Stopped before block {index} because {stop_file} exists")
        prefix = f"transformer.h.{index}."
        targets = [(name, layer) for name, layer in projections if name.startswith(prefix)]
        if len(targets) != 4:
            raise ValueError(f"Expected 4 projections in block {index}, found {len(targets)}")
        grams = input_grams(block, targets, batches) if use_gptq else {}
        for name, layer in targets:
            weight = layer.weight
            gram = grams[layer] if use_gptq else None
            quantized = solve(weight, gram, group)
            error = (quantized - weight).square().sum() / weight.square().sum()
            dead_inputs = int((gram.diagonal() == 0).sum()) if use_gptq else 0
            # Preserve the layout of the published layer records.
            rows.append([name, weight.numel(), error.item(), dead_inputs])
            weight.copy_(quantized)
        if use_gptq:
            batches = [block(x) for x in batches]
    return rows


@torch.no_grad()
def main():
    import model

    device = "cuda"
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(917)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=Path("baseline.pt"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs/gptq"))
    ap.add_argument("--seed", type=int, choices=(1337, 1338, 1339), required=True)
    args = ap.parse_args()
    source, root, seed = args.data, args.out, args.seed
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"scores_{seed}.json"
    if out.exists():
        ap.error(f"{out} already exists. Choose a fresh --out.")
    test()
    checkpoint = args.baseline
    data = source / "wikitext103_test.npy"
    if digest(checkpoint) != BASELINE_SHA256:
        ap.error("use the released baseline.pt for this matched comparison")
    if digest(data) != TEST_SHA256:
        ap.error(f"{data} does not match the WikiText-103 test tokens for this comparison")

    def inputs(f):
        return torch.tensor(np.load(f).astype("int64"), device=device)

    t = inputs(data)
    windows = (len(t) - 1) // 1024
    if windows != 280:
        raise ValueError(f"Expected 280 complete test windows, found {windows}")
    calfile = root / f"train_{seed}.npy"
    positions = write_calibration_windows(source / "wikitext103_train.npy", seed, calfile)
    cal = inputs(calfile)
    if cal.shape != (128, 1024):
        raise ValueError(f"Expected calibration shape (128, 1024), got {tuple(cal.shape)}")
    record = dict(
        seed=seed,
        device=torch.cuda.get_device_name(),
        version=str(torch.__version__),
        positions=positions.tolist(),
        hashes={
            "model.py": digest(Path(model.__file__)),
            calfile.name: digest(calfile),
            data.name: digest(data),
            "baseline.pt": digest(checkpoint),
        },
        runs={},
    )
    start = time.monotonic()

    def score(net, label, rows):
        losses = []
        for j in range(280):
            w = t[j * 1024 : j * 1024 + 1025]
            losses.append(net(w[None, :-1], w[None, 1:]))
        y = torch.stack(losses).double().cpu().tolist()
        ppl = math.exp(math.fsum(y) / len(y))
        if not math.isfinite(ppl):
            raise ValueError(f"Nonfinite perplexity for {label}")
        record["runs"][label] = dict(ppl=ppl, loss=y, layers=rows)
        print(label, ppl, round(time.monotonic() - start, 2), "sec", flush=True)
        return ppl

    net = model.load(checkpoint, device).eval()
    baseline = score(net, "fp", [])
    if abs(baseline - 16.37107) >= 0.001:
        raise ValueError(f"Expected the released baseline perplexity, got {baseline}")
    del net
    # Nearest rounding is deterministic. Only the first seed needs that control.
    methods = ["rtn", "gptq"] if seed == 1337 else ["gptq"]
    for group, grid_name in [(128, "128"), (0, "row")]:
        for method in methods:
            net = model.load(checkpoint, device).eval()
            rows = quantize_body(net, cal, group, method == "gptq", root / "STOP")
            if sum(row[1] for row in rows) != 84_934_656:
                raise ValueError("Expected all 48 GPT-2 small weight matrices")
            score(net, f"{method}_{grid_name}", rows)
            del net
    record["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    out.with_suffix(".partial").write_text(json.dumps(record, allow_nan=False) + "\n")
    out.with_suffix(".partial").rename(out)
    print("peak", record["peak_gib"], flush=True)


if __name__ == "__main__":
    main()
