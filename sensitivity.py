"""Fine-tuning variants for Table 3 and Section 3.5.5."""

import torch
from torch import nn
from torch.nn import functional as F

import layers
from model import body

# Each CLI variant names the base method it modifies. Both "learned" and
# "surrogate" use the same scale derivative. finetune.py controls clipping.
VARIANTS = {
    "surrogate": "ours",  # Section 3.5.5, clip the weights only as for exact
    "learned": "ours",  # earlier sensitivity runs with joint clipping
    "exact": "ours",
    "scalar-lsq": "scalar",  # learn weight steps and an input gain
    "recomputed": "ours",  # use the current row norms at every forward pass
    "weights-only": "scalar",  # unrotated one-bit weights and floating-point inputs
    "weights-only-lsq": "scalar",  # same control with learned weight steps
    "rotated-lsq": "rotated",  # learn steps in the rotated basis and an input gain
}


class Recomputed(layers.HypersphereLinear):
    """Recompute D each step. The surrogate is Wx."""

    def forward(self, x):
        bias = 0 if self.bias is None else self.bias
        with torch.no_grad():
            norm = x.norm(dim=-1, keepdim=True)
            code = self.estimate(x / norm.clamp_min(1e-8))
            value = norm * (self.weight.norm(dim=1) * torch.sin(code * torch.pi / 2)) + bias
        surrogate = F.linear(x, self.weight) + bias
        return value.to(surrogate.dtype) + surrogate - surrogate.detach()


class ExactScales(layers.HypersphereLinear):
    """Straight-through weight and input derivatives, exact row-scale derivative."""

    def forward(self, x):
        norm = x.norm(dim=-1, keepdim=True)
        bias = 0 if self.bias is None else self.bias
        with torch.no_grad():
            sine = torch.sin(self.estimate(x / norm.clamp_min(1e-8)) * torch.pi / 2.0)
            value = norm * (self.D * sine) + bias
        unit = self.weight / self.weight.norm(dim=1, keepdim=True).clamp_min(1e-8)
        surrogate = self.D.detach() * F.linear(x, unit) + bias
        # Preserve the original forward rounding. Supply only d(output)/dD here.
        scale_term = (self.D - self.D.detach()) * (norm * sine).detach()
        return value.to(surrogate.dtype) + surrogate - surrogate.detach() + scale_term.to(surrogate.dtype)


class LearnedStep(torch.autograd.Function):
    """Symmetric midrise grid with a learned spacing per row."""

    @staticmethod
    def forward(ctx, weight, step, bits):
        half = 1 << (bits - 1)
        scale = step.clamp_min(1e-12).unsqueeze(-1)
        v = weight / scale
        q = v.floor().clamp(-half, half - 1) + 0.5
        ctx.save_for_backward(v, q, (v >= -half) & (v < half))
        # Scale the step gradient by the row width and largest positive level.
        ctx.factor = 1.0 / (weight.shape[-1] * (half - 0.5)) ** 0.5
        return q * scale

    @staticmethod
    def backward(ctx, grad):
        v, q, inside = ctx.saved_tensors
        # Weight gradients pass through on [-half, half). Clipped weights
        # still contribute their quantized level q to the step gradient.
        ds = (grad * torch.where(inside, q - v, q)).sum(-1) * ctx.factor
        return grad * inside, ds, None


class ScalarVariant(layers.ScalarLinear):
    def __init__(self, layer, learn, quantize_inputs):
        if not quantize_inputs and layer.rotation is not None:
            raise ValueError("A weight rotation requires the same rotation on the inputs")
        super().__init__(layer, layer.bits, layer.rotation)
        if learn:
            w = self.rotate(self.weight.detach())
            if self.bits == 1:
                step = 2 * w.abs().mean(-1)
            else:
                step = layers.round_scalar(w, self.bits, layers.WEIGHT_FRACTIONS)[1].squeeze(-1)
            self.step = nn.Parameter(step)
        if quantize_inputs:
            # A single learned input gain per projection, shared across tokens.
            self.gain = nn.Parameter(self.weight.new_ones(()))

    def forward(self, x):
        if hasattr(self, "gain"):
            z = self.rotate(x)
            quantized, step = layers.round_scalar(z, self.bits, layers.INPUT_FRACTIONS)
            inside = z.float().abs() < step * (1 << (self.bits - 1))
            x = layers.ClippedIdentity.apply(z, quantized.detach().to(z.dtype), inside) * self.gain
        w = self.rotate(self.weight)
        if hasattr(self, "step"):
            weight = LearnedStep.apply(w, self.step, self.bits)
        else:
            quantized, _ = layers.round_scalar(w, self.bits, layers.WEIGHT_FRACTIONS)
            weight = w + (quantized - w).detach()
        return F.linear(x, weight, self.bias)


def configure(net, variant):
    """Apply the variant after conversion. Return the additional trainable parameters."""
    if variant is None:
        return []
    if variant not in VARIANTS:
        raise ValueError(f"Unknown fine-tuning variant {variant!r}")
    scales = []
    for name, layer in body(net):
        if variant in ("learned", "surrogate", "exact"):
            if variant == "exact":
                layer = ExactScales(layer, layer.G)
                net.set_submodule(name, layer)
            layer.D = nn.Parameter(layer.D.detach().clone())
            scales.append(layer.D)
        elif variant == "recomputed":
            net.set_submodule(name, Recomputed(layer, layer.G))
        else:
            new = ScalarVariant(
                layer,
                learn=variant != "weights-only",
                quantize_inputs=variant in ("scalar-lsq", "rotated-lsq"),
            )
            net.set_submodule(name, new)
            scales.extend(getattr(new, attr) for attr in ("step", "gain") if hasattr(new, attr))
    return scales
