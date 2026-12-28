"""Build the binary reference data for Table 6 from the released checkpoint.

Run python -m comparisons.fixture from the repository root. The file is a
headerless stream of native-endian, row-major arrays. Keep the order, shapes
and dtypes below in sync with ScalarReference and Fixture in timing.cpp.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

import layers
import model

WIDTH = 768
BLOCKS = 6
SIGN_COUNT = BLOCKS * WIDTH
SAMPLES = 64
DRAW_SEED = 1337


def projection_inputs(net, tokens):
    """Take every 16th input to the attention output projection of block 4."""
    projection = net.transformer.h[3].attn.c_proj
    samples = []

    def collect(_module, inputs):
        samples.append(inputs[0].detach().clone())

    hook = projection.register_forward_pre_hook(collect)
    try:
        window = torch.tensor(tokens[:1024].astype("int64"))[None, :]
        hidden = net.transformer.wte(window) + net.transformer.wpe(torch.arange(1024))
        for block in net.transformer.h[:4]:
            hidden = block(hidden)
    finally:
        hook.remove()

    return projection, samples[0][0, ::16].contiguous()


def quantize(values, grid):
    """Represent each midrise level as an odd integer times half the spacing."""
    rounded, spacing = layers.round_scalar(values, 6, grid)
    codes = (2 * rounded / spacing).round().to(torch.int8)
    if not (codes % 2 == 1).all() or codes.abs().max() > 63:
        raise ValueError("Expected odd six-bit levels between -63 and 63")
    return codes, spacing / 2, rounded


def write_array(stream, tensor, shape, dtype=torch.float32):
    if tuple(tensor.shape) != shape or tensor.dtype != dtype:
        raise ValueError(f"Expected {shape} {dtype}, got {tuple(tensor.shape)} {tensor.dtype}")
    tensor.contiguous().numpy().tofile(stream)


def write_scalar_reference(stream, weights, inputs, bias):
    weight_codes, weight_scale, rounded_weights = quantize(weights, layers.WEIGHT_FRACTIONS)
    input_codes, input_scale, rounded_inputs = quantize(inputs, layers.INPUT_FRACTIONS)
    output = rounded_inputs @ rounded_weights.T + bias

    write_array(stream, weight_codes, (WIDTH, WIDTH), torch.int8)
    write_array(stream, weight_scale, (WIDTH, 1))
    write_array(stream, input_codes, (SAMPLES, WIDTH), torch.int8)
    write_array(stream, input_scale, (SAMPLES, 1))
    write_array(stream, output, (SAMPLES, WIDTH))


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("baseline.pt"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/bench.bin"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    net = model.load(args.baseline, "cpu").eval()
    layer, inputs = projection_inputs(net, np.load(args.data / "wikitext103_validation.npy"))
    weights = layer.weight
    torch.manual_seed(DRAW_SEED)
    transform = layers.HadamardBlocks(WIDTH, BLOCKS, "cpu")
    projected_weights = transform(weights)
    norms = inputs.norm(dim=1, keepdim=True)
    projected_inputs = transform(inputs / norms)
    print(
        "zero ties in weight / input", int((projected_weights == 0).sum()), int((projected_inputs == 0).sum())
    )
    if (projected_weights == 0).any() or (projected_inputs == 0).any():
        raise ValueError("The binary fixture cannot represent zero signs")

    weight_norms = weights.norm(dim=1)
    products = projected_inputs.sign() @ projected_weights.sign().T
    output = norms * weight_norms * torch.sin(products * (math.pi / (2 * SIGN_COUNT)))
    output = output + layer.bias

    # Rotated scalar quantization uses only the first normalized Hadamard block.
    def rotate(x):
        return transform(x)[:, :WIDTH] * (1 / math.sqrt(WIDTH))

    with args.out.open("wb") as stream:
        write_array(stream, inputs, (SAMPLES, WIDTH))
        write_array(stream, layer.bias, (WIDTH,))
        write_array(stream, transform.signs, (BLOCKS, WIDTH))
        write_array(stream, transform.H12, (12, 12))
        write_array(stream, projected_weights.sign().to(torch.int8), (WIDTH, SIGN_COUNT), torch.int8)
        write_array(stream, weight_norms, (WIDTH,))
        write_array(stream, output, (SAMPLES, WIDTH))

        # Fixture.scalar[0] is plain. Both packed and byte rotations use scalar[1].
        write_scalar_reference(stream, weights, inputs, layer.bias)
        write_scalar_reference(stream, rotate(weights), rotate(inputs), layer.bias)
        write_array(stream, torch.tensor(layers.INPUT_FRACTIONS, dtype=torch.float32), (8,))
        write_array(stream, projected_inputs.sign().to(torch.int8), (SAMPLES, SIGN_COUNT), torch.int8)


if __name__ == "__main__":
    main()
