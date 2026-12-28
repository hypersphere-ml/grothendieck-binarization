"""Print the commands behind the learned rows of Table 3 and the surrogate check. Never launch jobs."""

from pathlib import Path

from tables import variant_rows


def commands(root):
    # variant_rows puts the CLI variant in "method". Map it back to the
    # base method without importing PyTorch. All runs use the default 1,600 steps.
    methods = {"exact": "ours", "surrogate": "ours", "scalar-lsq": "scalar", "rotated-lsq": "rotated"}
    rows = variant_rows(root)
    for r in sorted(rows, key=lambda x: (x["method"], x["b"], x["seed"], x["lr"], x["mult"])):
        variant = r["method"]
        yield (
            f"python finetune.py --method {methods[variant]} --variant {variant} --b {r['b']} "
            f"--lr {r['lr']:g} --scale-mult {r['mult']:g} --seed {r['seed']}"
        )


if __name__ == "__main__":
    for command in commands(Path(__file__).parent / "results"):
        print(command)
