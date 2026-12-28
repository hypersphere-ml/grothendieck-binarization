# Grothendieck identity hypersphere binarization

This repository accompanies *Theory and applications of Grothendieck identity hypersphere binarization*.
The scripts and saved results cover Tables 1–6 and the additional comparisons in Section 3 and Appendix B.
The accuracy runs use floating-point simulation. The separate CPU benchmark uses packed weights.

The layer approximates a linear layer $x \mapsto Wx$, with $W$ an $m \times n$ matrix, by

```math
f_G(x; W) = \|x\| \, D \sin\Bigl(\frac{\pi}{2N} \mathrm{sign}(W G^\top) \mathrm{sign}(G x)\Bigr),
```

where $D$ is the diagonal matrix of the row norms of $W$, $G$ is a random $N \times n$ matrix, and $\sin$ and
$\mathrm{sign}$ act entrywise (Section 3.1). Deployed, the layer stores the $m \times N$ signs
$\mathrm{sign}(W G^\top)$, which is $N/n$ bits per weight, the $m$ row norms, and the $N$ random signs that
define a Hadamard-block $G$.

## Checking the reported numbers

From the repository root, use Python 3.11 or later. These three commands use only the standard library.
They read the saved measurements in [results/](results/) and need no checkpoint, data download or GPU.

```bash
python tables.py
python additional_tables.py
python -m comparisons.report
```

`tables.py` prints Tables 1–3, including the learned scales and step sizes. `additional_tables.py`
reports Table 4, the output errors in Section 3.6 and all six slopes in Appendix B.1.
The slopes use unrounded means across five draws at 1, 2, 3 and 6 bits, weighting each layer
by its number of output rows. The last command
writes the per-layer errors (Table 5) and CPU timings (Table 6) to `runs/reports/`. It also checks
the matched one-bit comparison and weight-only GPTQ. See [Appendix B](comparisons/README.md)
for the commands to regenerate Figure 4 and repeat those measurements.

Each ratio uses the floating-point test perplexity of the same checkpoint. Lower is better.
Spreads are sample standard deviations over projection draws, fine-tuning seeds or GPTQ calibration samples,
as appropriate. Timing intervals are interquartile ranges.

After [setup](#setup), run `python -m unittest discover` to check the saved results and small CPU models.
To repeat the experiments, start with the [baseline](#baseline), then follow the steps for
[Tables 1 and 2](#tables-1-and-2), [Table 3](#table-3-without-fine-tuning) or the
[supplementary experiments](comparisons/README.md).

## Using the layer

```python
from layers import CONSTRUCTIONS, HypersphereLinear

linear = model.fc                    # a trained nn.Linear; n = linear.in_features
# N = 2n rows of Hadamard blocks: 2 bits per weight
G = CONSTRUCTIONS["hadamard"](linear.in_features, 2, linear.weight.device)
model.fc = HypersphereLinear(linear, G)
```

The constructions of $G$ are `hadamard` (Hadamard blocks; $n$ a power of 2, or 12 times one), `orthogonal` (orthogonal
blocks), `gaussian` and `rademacher`. The PyTorch layers simulate quantization in floating point. The C++ timing code packs the weights.

## Setup

```bash
pip install -r requirements.txt
```

For the original comparisons we used Python 3.14, PyTorch 2.13 (2.14 for `per_layer.py` and `ablations.py`) and NVIDIA RTX 5090 GPUs (32 GB). Training the
baseline peaks at about 15 GB of GPU memory. On first use, `train_baseline.py`, `direct.py`, `per_layer.py`,
`ablations.py` and `finetune.py` download `wikitext-103-raw-v1` from Hugging Face and write its GPT-2 tokens to `data/`. Run the commands
from the repository root.

## Reproducing the paper

By default, `train_baseline.py` writes `runs/baseline.json`. The direct, per-layer and fine-tuning scripts
save JSON records in `runs/direct/`, `runs/per_layer/` and `runs/finetune/`, respectively.
New fine-tuning variants go in `runs/finetune/variants/`. The published variants are grouped in
`results/learned.json` and `results/sensitivity.json`. Keep the two sets of records in separate directories.
To print the tables from your runs, use

```bash
python tables.py runs
```

### Protocol

- Perplexity is computed over consecutive non-overlapping 1024-token windows, each scored without earlier context.
- The first 120 windows of the validation split form validation partition A and the remaining 125 form partition B.
  A selects the checkpoint and B selects learning rates. The [additional matched one-bit comparison](comparisons/README.md#additional-matched-one-bit-comparison) is exploratory.
- The experiments binarize or quantize the 48 linear layers of the transformer blocks; the token and position
  embeddings (the output layer is tied to the token embedding), the biases and the layer norms stay in floating point.

### Arguments

The following options appear in the commands below.

| script | argument | meaning |
|---|---|---|
| `direct.py` | `--construction` | the construction of $G$: `hadamard`, `orthogonal`, `gaussian` or `rademacher` |
| | `--b` | $N = bn$ |
| | `--seed` | the draw of $G$ |
| `per_layer.py` | `--model` | `baseline`, or `gpt2` (the pretrained GPT-2 small checkpoint) |
| `finetune.py` | `--method` | the column of Table 3: `ours` (our hypersphere binarization with Hadamard blocks), `scalar` (scalar quantization) or `rotated` (rotated scalar quantization) |
| | `--b` | about $b$ bits per weight (for `ours`, $N = bn$) |
| | `--lr` | the peak learning rate |
| | `--steps` | `0` (no fine-tuning), `1600` (the paper; the default) or `6400` (the longer budget, not in the paper) |
| | `--seed` | $G$ or $R$ is drawn with seed + 100 and the batches with seed + 1001 (default 1337) |
| | `--variant` | [learned scales or step sizes](#learned-scales-and-step-sizes), or a supplementary control |
| | `--scale-mult` | scale learning rate divided by weight learning rate. Required for `surrogate`, defaults to 3 for `exact`, 0.03 for `learned` and 1 otherwise |
| `ablations.py` | `--only` | regular expression selecting run names |
| `additional_tables.py` | `--extra` | include exploratory comparisons |
| `train_baseline.py` | `--evaluate` | score this checkpoint instead of training one |
| | `--out` | where to save the trained checkpoint |
| | `--record` | where to write the baseline scores (default `runs/baseline.json`) |
| `direct.py`, `per_layer.py`, `ablations.py`, `finetune.py` | `--baseline` | the baseline checkpoint (default `baseline.pt`) |
| | `--out` | directory for the run records. See the [example for a new checkpoint](#baseline) |

### Baseline

Download [baseline.pt](https://github.com/hypersphere-ml/grothendieck-binarization/releases/download/v1.0/baseline.pt)
(498 MB) into the repository root. The revised experiments use the original v1.0 checkpoint.
Use the scripts in this checkout because the v1.0 source archive predates the revised experiments.

SHA-256 for `baseline.pt` is `cbe0114fb5c91cb8e3101bccb288194a6d9a73c44c64260d2bf9c3210b14404a`.

```bash
python train_baseline.py --evaluate baseline.pt     # validation A 14.48, validation B 17.65, test 16.37
```

This command replaces any existing `runs/baseline.json`. Use `--record` to save scores for a different checkpoint separately.

To train a baseline instead (about 8 hours on an RTX 5090):

```bash
python train_baseline.py --out my_baseline.pt --record my_runs/baseline.json
```

Keep each checkpoint's scores and measurements together so the tables use the right baseline.
For this example, pass `--baseline my_baseline.pt` and set `--out` to `my_runs/direct` for
`direct.py`, `my_runs/per_layer` for `per_layer.py`, `my_runs` for `ablations.py` and
`my_runs/finetune` for `finetune.py`. Read these results with `python tables.py my_runs`
and `python additional_tables.py my_runs`.

We trained the baseline with the following settings.

- GPT-2 small from random initialization, 80,000 steps of AdamW (betas 0.9 and 0.95, weight decay 0.3 on the matrices
  and embeddings), dropout 0.1, gradient norm clipped at 1, bfloat16 autocast;
- batches of 48 windows of 1024 tokens drawn at random from the training split;
- learning rate rising linearly to 3e-4 over 500 steps, then a cosine schedule to zero;
- the kept state is the one with the best perplexity on partition A, scored every 500 steps (ours: step 77,500);
- dropout and weight decay chosen from a small grid by perplexity on partition B.

### Figures 1-3

The scripts write `figures/fig00a.eps`, `fig00b.eps`, `fig01.eps` and `fig02.eps`. Figures 2 and 3 need LaTeX, dvips
and Ghostscript (matplotlib's `usetex`). Figure 2 evaluates 140,000 batches of 100 inputs.
Figure 3 includes 25,500 QR factorizations. Importing the scripts skips these calculations.

```bash
python figures/fig00.py
python figures/fig01.py
python figures/fig02.py
```

### Tables 1 and 2

Each run takes under a minute on an RTX 5090.

```bash
for c in hadamard orthogonal gaussian rademacher; do
  for b in 1 2 3 6; do
    for s in 1337 1338 1339 1340 1341; do
      python direct.py --construction $c --b $b --seed $s
    done
  done
done
```

### Table 2 and the pretrained checkpoint

`per_layer.py` repeats the runs of Tables 1 and 2 for Hadamard and orthogonal blocks and keeps the measurements of each
of the 48 layers: the scaled error, and the relative error of the layer's output before and after the $\sin$ map. It
also measures how concentrated the inputs of the floating-point model are on single coordinates. With `--model gpt2`
it does the same for the pretrained GPT-2 small checkpoint (Table 2), which it downloads from Hugging Face
(`openai-community/gpt2`, 548 MB). You can resume interrupted runs using the same commands.

```bash
python per_layer.py --model baseline
python per_layer.py --model gpt2
```

GPT-2 small has the baseline's architecture, so `per_layer.py` loads its weights into the same `GPT` class. With
`--check-loader` (needs the `transformers` package) it also records the loss of the loaded model and of
`transformers`' own GPT-2 on the first test window; ours were 2.816049 and 2.816049.

### Table 3 without fine-tuning

Our method's column is Table 1's Hadamard column; scalar quantization is deterministic; rotated scalar quantization is
averaged over five draws of $R$.

```bash
for b in 1 2 3 6; do
  python finetune.py --method scalar --b $b --steps 0
  for s in 1337 1338 1339 1340 1341; do python finetune.py --method rotated --b $b --steps 0 --seed $s; done
done
```

### Table 3 with fine-tuning

Each run takes 12-100 minutes on an RTX 5090:

```bash
for s in 1337 1338 1339; do
  python finetune.py --method ours --b 1 --lr 1e-3 --seed $s      # and so on for each cell of the table below
done
```

- A run fine-tunes the 48 weight matrices for up to 1,600 steps and keeps the state with the best perplexity on
  partition A, scored at the start and every 50 steps; the full protocol is in `finetune.py`.
- For each method and bit width we chose the learning rate at seed 1337 by the kept state's perplexity on partition B,
  from the grid {1, 3} x 10^k extended until the chosen rate was at neither end of the rates tried, or the lowest rate
  when every run kept its starting weights. Seeds 1338 and 1339 were then run at the chosen rate.
- `results/finetune` holds every rate we tried; `tables.py` applies the rule to the runs it finds and marks a chosen
  rate at an end of them with `!`.

The chosen learning rates, by bit width b:

| b | ours | scalar | rotated |
|---|---|---|---|
| 1 | 1e-3 | 1e-3 | 1e-3 |
| 2 | 1e-3 | 3e-4 | 3e-4 |
| 3 | 3e-4 | 3e-4 | 3e-5 |
| 6 | 3e-4 | 3e-6 | 1e-7 |

At six bits with rotation and recomputed step sizes, every rate at seed 1337 kept the initial
weights. We therefore used the lowest rate, 1e-7. Seeds 1337 and 1339 kept the initial weights,
and seed 1338 kept the weights from step 50.

### Holding the inputs fixed and replacing subsets of layers

```bash
python ablations.py fixed
python ablations.py partial
python additional_tables.py runs
```

The first command scores each layer on the original floating-point inputs, then passes its exact output
to the next layer. The default report separates these measurements from the changing inputs
of Table 2. The extra rotation of weights and inputs is a baseline-only control, excluded
from the Appendix B.1 slopes, Table 5 and Figure 4.
The second command scores the seven subsets in Table 4 at four widths and five draws. It
also runs a separate one-block-at-a-time comparison at six bits. These commands read
the schedules and seeds from `results/fixed.json` and `results/partial.json`. They compute fresh scores
from the tokens and checkpoints and save completed runs under `runs/`. Use a new `--out` directory when
changing checkpoints, devices or software versions. To try a single run, use
`python ablations.py partial --only '^attn_b6_seed1337$'`. Block indices start at zero in the records
and at one in the paper.

For the rotation control, the one-block comparison and 14 exploratory uneven bit allocations, use `python additional_tables.py --extra`.
Each allocation uses the same number of weight bits as its uniform comparator. The five seeds
match, but changing widths changes the random draws. We identified the best allocation on the test
split. To skip those 70 runs when reproducing the paper, use `python ablations.py partial --only '^(?!alloc)'`.

### Learned scales and step sizes

The last four rows of Table 3 use the same 1,600-step budget as the fixed-scale rows.
Run `python revision_runs.py` to print the commands for the learned rows of Table 3,
their validation sweeps and the one-bit surrogate check. It does not launch any runs.
For example, these commands run one seed at one bit for each method.

```bash
python finetune.py --method ours --variant exact --b 1 --lr 1e-3 --scale-mult 3 --seed 1337
python finetune.py --method ours --variant surrogate --b 1 --lr 1e-3 --scale-mult 0.03 --seed 1337
python finetune.py --method scalar --variant scalar-lsq --b 1 --lr 1e-3 --seed 1337
python finetune.py --method rotated --variant rotated-lsq --b 1 --lr 1e-3 --seed 1337
```

**Row scales.** For both derivatives we clip only the weight gradients, at a global
norm of 1. Both use the surrogate for the weights and inputs. The weight learning
rate matches the fixed-scale run at each width (0.001 at one and two bits, 0.0003
at three and six). We ran both variants on RTX 5090 GPUs with PyTorch 2.14.

* `exact` differentiates the forward expression with respect to each row scale.
  At one bit we selected a scale learning rate of 3 times the weight learning
  rate on validation B from multipliers 0.1, 0.3, 1, 3 and 10. We kept this
  multiplier at the other widths.
* `surrogate` differentiates the surrogate with respect to each scale as well.
  For this one-bit comparison in Section 3.5.5, we repeated the original
  six-point sweep (0.03, 0.1, 0.3, 1, 3 and 10). Select the multiplier with
  the lowest validation B perplexity at seed 1337, breaking ties toward the
  smaller multiplier. Repeat that setting for seeds 1338 and 1339. The selected
  multiplier was 0.03, the lowest value tried. This fixed sweep allowed an endpoint optimum.

**Scalar quantization.** Both variants learn one step per weight row and one gain per layer
on the quantized inputs. Steps and gains use the weight learning rate. We use the same
midrise grid with and without rotation. At one bit we also swept the rotated step and gain
multiplier. The best setting on partition B was 1, which we kept for the other comparisons.

In the initial scalar runs, the weight gradient passes through rounding unchanged.
With learned step sizes, let $w$ be a weight entry after any rotation and $s$ the
row's step size, clamped below at $10^{-12}$. At $b$ bits, `LearnedStep` in
[`sensitivity.py`](sensitivity.py) passes the gradient with respect to $w$ through
unchanged for $-2^{b-1}s \leq w < 2^{b-1}s$ and sets it to zero otherwise. Entries
outside this interval can still contribute to the step-size gradient. We clip the
global gradient norm over all trainable parameters together.

We ran unrotated quantization on RTX 5090 GPUs with PyTorch 2.14.
The rotated runs used an RTX 5090 with PyTorch 2.13 at one bit and an L40S with
PyTorch 2.12.1 at higher widths. All used bfloat16 autocast.
At six bits with rotation and learned step sizes, all three seeds kept the initial weights.
The mean test perplexity ratio was 1.0043, compared with 1.0040 for recomputed step sizes.
These runs used different GPUs and PyTorch versions, and their initial test scores differed slightly.
A separate one-bit check on an RTX 8000 with float16 gave a mean ratio of 6.313 versus
6.216 on the RTX 5090. We kept the two sets of results separate. The archive includes
the validation sweeps and the seeds used in the comparisons, excluding hardware checks
and unused runs at unselected rates.

`results/learned.json` contains both row-scale sweeps and the new step-size runs.
The earlier one-bit rotated runs are in `results/sensitivity.json`. That file
also retains the original `learned` runs, which clipped scales and weights
jointly. Only the extra report uses those earlier row-scale runs.

To summarize a fresh run,
use `python tables.py runs` and `python additional_tables.py runs` after evaluating the baseline.
The scripts read `runs/finetune/variants/`. Include the rate sweeps when repeating selection.
For unrotated learned steps, compare rates that improved on the start on partition A.
If none did, take the smallest rate tried. Otherwise extend the sweep if the best rate
on partition B is an endpoint. Run seeds 1338 and 1339 at the selected rate.
For `exact`, use those seeds at the selected one-bit multiplier for every width. A missing
three-seed group or an unresolved optimum is marked “not reported”.

### Extra, not in the paper: a longer fine-tuning budget

At 1,600 steps every one- and two-bit run keeps one of its last two evaluations, so we also ran the one-bit cells at
seed 1337 for 6,400 steps (44-139 minutes each on an RTX 5090; warmup, evaluation interval and patience adjusted as
`finetune.py` states). `tables.py` prints them against the 1,600-step runs.

```bash
for m in ours scalar rotated; do python finetune.py --method $m --b 1 --lr 1e-3 --steps 6400 --seed 1337; done
```

## The paper mapped to the code

| paper | code |
|---|---|
| Figure 1 | [`figures/fig00.py`](figures/fig00.py) |
| Figures 2 and 3; the error $d_{G,W,x}$ of (2.1) | [`figures/fig01.py`](figures/fig01.py), [`figures/fig02.py`](figures/fig02.py); `errors` in [`figures/common.py`](figures/common.py) |
| the constructions of $G$ (Section 2; Hadamard blocks as in Section 3.3) | `CONSTRUCTIONS` in [`layers.py`](layers.py) |
| $f_G$, (3.1), (3.2) and (3.4), with the surrogate of Section 3.5 | `HypersphereLinear` in [`layers.py`](layers.py) |
| scalar and rotated scalar quantization, straight-through gradients (Section 3.5) | `round_scalar`, `ScalarLinear`, `quantize` in [`layers.py`](layers.py) |
| the baseline (Section 3.2); the 48 linear layers of the transformer blocks | `GPT`, `body` in [`model.py`](model.py); [`train_baseline.py`](train_baseline.py) |
| perplexity and the validation partitions | `perplexity`, `validation_partitions` in [`data.py`](data.py) |
| Tables 1 and 2; the scaled error (3.3) | [`direct.py`](direct.py) |
| Table 2, both checkpoints and per-layer measurements | [per_layer.py](per_layer.py), [tables.py](tables.py) |
| Table 3, fine-tuning and the choice of learning rate | [finetune.py](finetune.py), [tables.py](tables.py) |
| Table 4, Appendix B.1 slopes and learned scales (Table 3) | [ablations.py](ablations.py), [sensitivity.py](sensitivity.py), [additional_tables.py](additional_tables.py) |
| Tables 5 and 6, Figure 4, one-bit controls and GPTQ | [comparisons/](comparisons/README.md) |

## Notes

- With the released checkpoint, `train_baseline.py --evaluate`, `direct.py` and `finetune.py --steps 0` reproduce
  `results/` on the original setup. $G$ and $R$ come from the GPU's random number generator, so a seed gives the paper's draws only on
  a CUDA device.
- `per_layer.py --model baseline` reproduces the binarized runs of `results/per_layer/baseline.json` exactly, layer by
  layer; they are the Hadamard and orthogonal runs of `results/direct`. Under PyTorch 2.14, including the partial-replacement runs, the floating-point
  baseline's test perplexity is 16.3710658, against 16.3710654 in `results/baseline.json`.
- `results/per_layer/gpt2.json` and the input concentrations of `results/per_layer/baseline.json` were measured on a
  second RTX 5090 with another build of PyTorch 2.14. On the first card, GPT-2's scaled errors agree with it to eight
  digits for Hadamard blocks and to within 0.0001 for orthogonal blocks (0.006 for a single layer), each test
  perplexity to within 1.4%, and the input concentrations to six digits. The perplexity ratios that `tables.py`
  prints for GPT-2 change by at most 1.2%; the spread over draws of $G$ is 3% to 37%.
- Fine-tuning is not deterministic on a GPU. Reruns of the one-bit cells of our method and of scalar quantization at
  seed 1337 ended 0.6% and 2.3% from the reported scores, respectively.
- Training runs under bfloat16 autocast; every perplexity is computed in float32.
- Section 2.1 defines $\mathrm{sign}(0)=1$. In floating-point evaluations,
  [`layers.py`](layers.py) applies `torch.sign` to the projected weights and inputs, so exact
  zeros stay zero. In the one-bit check with fixed inputs (16 validation windows,
  five draws, 48 layers), 44 of 5,284,823,040 projected input entries were zero.
  The `ties` and `inputs` fields under `fixed` in [`results/one_bit/`](results/one_bit/) give the counts.
- At one bit, `round_scalar` also maps zero to zero for inputs and weights with
  recomputed spacings. With a learned weight step $s$, a zero weight rounds to
  $+s/2$. Inputs still use `round_scalar`. These rules apply with or without rotation.
- We report all 280 complete WikiText-103 test windows. The final article, "The Hustler (film)", also appears
  in training. Excluding the last three windows changes baseline perplexity from 16.371 to 16.376.
  We also checked for exact matches of at least 128 consecutive GPT-2 tokens anywhere in the training split.
  These passages cover 8,445 of 286,720 scored targets (2.9%) across 20 test windows. Excluding all 20
  raises baseline perplexity to 16.961. This removes unmatched text too, so the difference alone cannot
  tell us how much the model memorized.

The code is released under the MIT License (`LICENSE`).
