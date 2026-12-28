"""Fine-tune one method at bit width b for Table 3.

We run up to 1,600 steps of AdamW (betas 0.9 and 0.95, no weight decay) on the 48 body weight
matrices and any optional scales, step sizes and gains. We clip the gradient norm at 1. For the
exact and surrogate derivatives of the row scales, we clip only the weight gradients. For all
other variants we clip the gradients of all trainable parameters together.

We use bf16 autocast, no dropout and batches of 48 windows of 1,024 tokens. The learning rate
rises linearly over 200 steps, then follows a cosine schedule down to a tenth of its peak.
We evaluate on validation partition A at the start and every 50 steps. Training stops after
ten consecutive evaluations without a 0.1% improvement. We select the state with the lowest
perplexity on A, including the initial state as a candidate. We then evaluate it on partition B
and the test split.

--steps 0 skips fine-tuning. The longer comparison (--steps 6400) uses a 400-step warmup and
evaluates every 100 steps. Any sufficient improvement resets patience. A miss counts toward stopping only at or
below half the peak learning rate (steps 100 and 200, then from step 3,700 onward).

    python finetune.py --method ours --b 1 --lr 1e-3 --seed 1337

G (ours) or R (rotated) is drawn with seed + 100 and the batches with seed + 1001, as in the reported runs.
"""

import argparse
import json
import math
from pathlib import Path

import torch

import data
import layers
import sensitivity
import model as gpt

SCHEDULE = {1600: (200, 50), 6400: (400, 100)}  # steps: (warmup steps, evaluation interval)
PATIENCE, MIN_IMPROVEMENT = 10, 0.001
MICRO_BATCH, ACCUMULATION = 12, 4


def lr_multiplier(step, warmup, steps):
    """Linear warmup, then cosine decay to 0.1 of the peak rate."""
    if step < warmup:
        return step / warmup
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup) / (steps - warmup))))


def clip_gradients(variant, weights, trainable):
    """Both scale derivatives use the same norm bound on the weights alone."""
    params = weights if variant in ("surrogate", "exact") else trainable
    return torch.nn.utils.clip_grad_norm_(params, 1.0)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--method",
        choices=("ours", "scalar", "rotated"),
        required=True,
        help="ours: hypersphere binarization with Hadamard blocks; scalar or rotated scalar quantization",
    )
    p.add_argument("--b", type=int, required=True, help="about b bits per weight (for ours, N = b n)")
    p.add_argument("--lr", type=float, default=0.0, help="the peak learning rate, required when --steps > 0")
    p.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="draws G or R with seed + 100, the batches with seed + 1001 (default %(default)s)",
    )
    p.add_argument(
        "--steps",
        type=int,
        choices=(0, *SCHEDULE),
        default=1600,
        help="0: no fine-tuning; 1600: the paper; 6400: the extra runs (default %(default)s)",
    )
    p.add_argument("--baseline", default="baseline.pt", help="the baseline checkpoint (default %(default)s)")
    p.add_argument("--data", default="data", help="the token cache (default %(default)s)")
    p.add_argument(
        "--out", default="runs/finetune", help="the directory of the run records (default %(default)s)"
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--variant",
        choices=sensitivity.VARIANTS,
        help="scale derivative, learned scalar steps or a supplementary control (see README)",
    )
    p.add_argument(
        "--scale-mult",
        type=float,
        help="scale/weight rate ratio (required for surrogate, default 3 for exact, 0.03 for learned, otherwise 1)",
    )
    a = p.parse_args()
    if a.variant == "surrogate" and a.scale_mult is None:
        p.error("specify --scale-mult for the surrogate sweep (see revision_runs.py)")
    if a.scale_mult is None:
        a.scale_mult = {"exact": 3.0, "learned": 0.03}.get(a.variant, 1.0)
    if a.b <= 0:
        p.error("--b must be positive")
    if a.variant and (
        a.method != sensitivity.VARIANTS[a.variant] or (a.variant.startswith("weights-only") and a.b != 1)
    ):
        p.error(
            f"--variant {a.variant} requires --method {sensitivity.VARIANTS[a.variant]}"
            + (" and --b 1" if a.variant.startswith("weights-only") else "")
        )
    if (
        not math.isfinite(a.scale_mult)
        or a.scale_mult <= 0
        or (a.scale_mult != 1 and a.variant in (None, "weights-only", "recomputed"))
    ):
        p.error("--scale-mult must be positive and requires a variant with trainable scales")
    if not math.isfinite(a.lr) or (a.steps and a.lr <= 0):
        p.error("--lr must be positive when --steps > 0")

    return a


def fit(model, weights, scales, train_tokens, val_a, args):
    """Keep the best validation A state, including the initial state, and restore it."""
    trainable = weights + scales
    # Training uses autocast. Validation and test scoring run outside it.
    best = data.perplexity(model, val_a, args.device)
    best_step = 0
    curve = [[best_step, best]]
    kept = [w.detach().clone() for w in trainable]

    # Any improvement selects a checkpoint. Patience resets only for a 0.1% drop.
    patience_reference = best
    misses = 0
    stopped = "budget"
    if not args.steps:
        return curve, best_step, best, stopped

    warmup, interval = SCHEDULE[args.steps]
    groups = [dict(params=weights)]
    if scales:
        groups.append(dict(params=scales))
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    generator = torch.Generator().manual_seed(args.seed + 1001)
    for step in range(1, args.steps + 1):
        model.train()
        multiplier = lr_multiplier(step, warmup, args.steps)
        optimizer.param_groups[0]["lr"] = args.lr * multiplier
        if scales:
            optimizer.param_groups[1]["lr"] = args.lr * args.scale_mult * multiplier
        optimizer.zero_grad(set_to_none=True)
        for _ in range(ACCUMULATION):
            x, y = data.batch(train_tokens, MICRO_BATCH, generator, args.device)
            with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16):
                loss = model(x, y)
            (loss / ACCUMULATION).backward()
        clip_gradients(args.variant, weights, trainable)
        optimizer.step()
        if step % interval != 0 and step < args.steps:
            continue
        ppl = data.perplexity(model, val_a, args.device)
        curve.append([step, ppl])
        print(f"step {step}: validation A {ppl:.3f}", flush=True)
        if ppl < best:
            best, best_step, kept = ppl, step, [w.detach().clone() for w in trainable]
        if ppl < patience_reference * (1 - MIN_IMPROVEMENT):
            patience_reference, misses = ppl, 0
        elif args.steps == 1600 or multiplier <= 0.5:
            # The longer schedule counts misses only at or below half the peak rate.
            misses += 1
        if misses >= PATIENCE:
            stopped = f"patience at step {step}"
            break
    with torch.no_grad():
        for w, k in zip(trainable, kept, strict=True):
            w.copy_(k)
    return curve, best_step, best, stopped


def main():
    a = parse_args()
    splits = data.load(a.data)
    model = gpt.load(a.baseline, a.device)
    if a.method == "ours":
        layers.binarize(model, "hadamard", a.b, a.seed + 100)
    else:
        layers.quantize(model, a.b, a.seed + 100 if a.method == "rotated" else None)
    scales = sensitivity.configure(model, a.variant)
    weights = [layer.weight for _, layer in gpt.body(model)]
    model.requires_grad_(False)
    for w in weights + scales:
        w.requires_grad_(True)

    val_a, val_b = data.validation_partitions(splits["validation"])
    curve, best_step, best, stopped = fit(model, weights, scales, splits["train"], val_a, a)
    result = dict(
        method=a.method,
        b=a.b,
        lr=a.lr,
        steps=a.steps,
        seed=a.seed,
        curve=curve,
        selected_step=best_step,
        stopped=stopped,
        val_a=best,
        val_b=data.perplexity(model, val_b, a.device),
        test=data.perplexity(model, splits["test"], a.device),
    )
    if a.variant:
        result.update(variant=a.variant, scale_mult=a.scale_mult)
        a.out = Path(a.out) / "variants"
    print({k: v for k, v in result.items() if k != "curve"})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    name = f"{a.method}_b{a.b}_lr{a.lr:g}_steps{a.steps}_seed{a.seed}.json"
    if a.variant:
        name = f"{a.variant}_mult{a.scale_mult:g}_{name}"
    (Path(a.out) / name).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
