# Supplementary experiments

Work from the repository root. The saved results can be read without installing PyTorch.
To repeat the experiments, first follow the [baseline instructions](../README.md#baseline) to get
`baseline.pt` and the cached WikiText-103 arrays in `data/`. Generated records go under `runs/`.
Use a fresh output directory when changing software, device or checkpoint.

```bash
python -m comparisons.report
```

This checks the saved window scores and writes `pretrained_per_matrix.csv`, `one_bit_paired.csv`,
`gptq_results.csv` and `timing_summary.csv` under `runs/reports/`. The report gives results for
all 280 complete test windows and a sensitivity check on the first 277. The last test article also
appears in training. The one-bit and GPTQ runs used NVIDIA L40S GPUs with PyTorch 2.12.1 in FP32
with TF32 disabled. Weights in all 48 transformer projections were quantized. We left embeddings,
the tied output head, layer norms and biases in floating point.

## Per-matrix measurements and outliers, Table 5 and Figure 4

```bash
python -m comparisons.report --only projections
python -m comparisons.outliers
```

The first command averages the five draws for each matrix of pretrained GPT-2 small using
both the inputs from the binarized model and the fixed floating-point inputs. The second reads the fixed-input records, the baseline
checkpoint and the original GPT-2 weights. It downloads the latter from Hugging Face unless you pass
`--gpt2 /path/to/model.safetensors`. The plots use Matplotlib with LaTeX and Computer Modern.
Figure 4 is `scatter.pdf`. The script also saves `projection_concentration.csv` and a supplementary
view of individual weight rows in `profiles.pdf`.

The concentration statistic is the largest squared coordinate divided by the squared norm.
The per-layer slopes in Figure 4 use floating-point inputs held fixed across bit widths. Table 2 instead uses
the input each layer receives in the binarized model. The layer names in the records are
zero-based and the block and row numbers in the CSV are one-based.

To use your own measurements, follow the [per-layer](../README.md#table-2-and-the-pretrained-checkpoint)
instructions for both checkpoints, then run `python ablations.py fixed` to produce `runs/fixed.json`.
Then use `python -m comparisons.report runs --only projections` and
`python -m comparisons.outliers --records runs`. To build Table 4, also run `python ablations.py partial`,
then `python additional_tables.py runs`.

## Additional matched one-bit comparison

This is an exploratory evaluation before fine-tuning with the same rotations for both methods.
Table 3 uses different draws. To repeat the comparison on CUDA, run

```bash
for seed in 1437 1438 1439 1440 1441; do
  python -m comparisons.one_bit --seed "$seed"
done
python -m comparisons.report runs --only one-bit
```

For input width $n$ and shared orthogonal rotation $R$, let $z$ be the average product of the
projected signs. Put $A=\|Rw\|_1\|Rx\|_1/n$, $B=\|w\|_2\|x\|_2$ and $u=\pi z/2$.
The table describes the signal before adding the bias.

| Record | Signal or control |
|---|---|
| `1` | Rotated scalar quantization, $Az$ |
| `2s` | Scalar scale with sine, $A(2/\pi)\sin u$ |
| `3` | Linear approximation at the Hadamard scale, $Bu$ |
| `4` | Hypersphere binarization, $B\sin u$ |
| `1g`, `4r` | Multiply 1 by $\pi^2/4$ or 4 by $4/\pi^2$ |
| `3m` | Multiply 3 by the ratio of the output norms of 4 and 3 on 16 fixed-input validation windows, separately per projection and draw |
| `1h`, `2h`, `1gh` | Scalar formulas using the normalized signs and arithmetic of 4 |
| `1p`, `4p` | Multiply the signal by $1+2^{-20}$ as a numerical sensitivity check |

Each run checks the sign rotations and exact agreement with the release implementations
on all 280 losses for 1 and 4. If this fails, inspect the device, PyTorch build and arithmetic
before interpreting any differences. In the saved runs these checks passed on every draw.
The separate `common_1` and `common_4` direct-formula checks at the first seed missed our
0.1% tolerance. We exclude them from the comparison. Cell `2s` uses the scalar sign evaluation
order in both terms of the correction. It replaces an earlier version with inconsistent sign
evaluation. The `part_` records use only the 12 attention output projections.

The CSV reports arithmetic means and sample standard deviations of perplexity ratios.
Differences are paired by rotation and measured in nats per token. The descriptive
$t$ intervals with four degrees of freedom cover rotation variability on this checkpoint.
The bin analysis uses the absolute cosine of the original weight row and input at fixed
floating-point activations. Each projection's `fixed` record stores validation diagnostics, including the
scale for `3m`. Its `bins` record contains three totals followed by eight fields per cosine interval.
The field order is given in `Extension.bins` in [one_bit.py](one_bit.py).

## Three-bit weight-only GPTQ, Appendix B.3

```bash
for seed in 1337 1338 1339; do
  python -m comparisons.gptq --seed "$seed"
done
python -m comparisons.report runs --only gptq
```

This CUDA experiment uses FP32 inputs. It checks the SHA-256 hashes of the released
checkpoint and test tokens. Use `--baseline` to specify the location of that checkpoint.
To stop before the next transformer block, create a file named `STOP` in the output
directory (default `runs/gptq/`). Remove the file before restarting. We implemented
[GPTQ, Algorithm 1](https://arxiv.org/abs/2210.17323), with the original column order,
128-column updates and damping equal to 1% of the mean Gram diagonal. We use static
asymmetric min–max grids including zero, either one per row or one per 128 contiguous
weights in each row. The nearest-rounding controls use the same grids. They run once,
with the first seed. A 32-bit scale and a three-bit zero point add 35 bits per grid.

Each seed draws 128 disjoint training windows of 1,024 tokens. We record their zero-based
starting indices. Each transformer block receives the outputs of the preceding quantized
blocks. We collect the four input Gram matrices before quantizing that block. There is no
fine-tuning. Table 3 also quantizes the inputs and therefore uses a different precision.

## Single-token CPU timing, Table 6

The benchmark uses the block 4 attention output projection, 768 by 768, and 64 inputs
from the first validation window. The build below targets x86 with AVX2 and POPCNT.
The binary product counts bits with an AVX2 lookup. Set `CORE` to
an available core. The reference measurements used GCC 8.5.0 on an Intel Xeon E5-2660 v3.

```bash
python -m comparisons.fixture
g++ -O3 -fno-strict-aliasing -std=c++17 -mavx2 -mpopcnt -ffp-contract=off comparisons/timing.cpp -o runs/timing
runs/timing runs/bench.bin check  # verify only, without timing
taskset -c "$CORE" runs/timing runs/bench.bin > runs/timing.csv
python -m comparisons.report runs --only timing
```

The build disables strict aliasing for reads of packed data and floating-point contraction
to keep the multiplication and addition steps separate. The isolated spacing search uses
precomputed, normalized rotated inputs. The full rotated path searches on the unnormalized
transform and folds the normalization into the selected scale.

In `transform`, the order-64 butterflies cost 6 × 768 additions or subtractions.
For each of 64 columns, the order-12 step first computes six pairwise sums and six differences.
Each of the 12 outputs then adds six signed terms, using five additions. This gives
6 × (6 × 768 + 64 × (12 + 12 × 5)) = 55,296 additions or subtractions for six transforms.
The binary product independently uses 768 × 4,608 / 64 = 55,296 words of 64 bits.

The executable checks every integer accumulator against a scalar calculation and checks
the inputs and outputs against the PyTorch fixture before timing. It uses AVX2 for all three methods. The binary product uses XOR and a byte lookup
to count set bits. Both packed formats store
432 KiB of weights. The byte control uses 576 KiB for the same six-bit scalar values.
`sign`, `plain6`, `rot6` and `rot8` denote the sign method, scalar, rotated scalar and
rotated scalar in byte storage, respectively.

We time 25 rounds after three warm-up rounds. Each observation is the mean microseconds
per call over 256 calls. The order of methods and stages is shuffled. Sweep 0 reuses one
matrix and precedes each measurement with 256 additional calls whose times we discard.
Sweep 1 cycles through 256 copies without this extra pass. Offline weight conversion is excluded. The
full call includes the applicable transformations, norm, scalar step search, activation
encoding, dot products, lookup, bias and rescaling. Stages are timed separately. This
benchmark measures neither total model latency nor memory bandwidth.
