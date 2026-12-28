"""Figure 3: the sample estimate of E_G[d_{G,I}] for the Gaussian G of Theorem 2.7, the orthogonal block G of Theorem 2.8
and the Hadamard block G of Corollary 2.10: S draws of G, S of x for each, with W = I, n = m = 128 and S = 100. The solid
line is the lower bound of Theorem 2.9 for G with entries +-1, without its O(1/n) term."""

import numpy as np

if __package__:
    from .common import S, errors, gaussian, hadamard_blocks, m, n, orthogonal_blocks, plot
else:
    from common import S, errors, gaussian, hadamard_blocks, m, n, orthogonal_blocks, plot


def curve(draw, sizes, W):
    return [np.concatenate([errors(draw(N), W) for _ in range(S)]) for N in sizes]


def main():
    np.random.seed(0)
    sizes = n * 2 ** np.arange(8)
    W = np.eye(n)
    gaussian_errors = curve(gaussian, sizes, W)
    # The original script sampled Rademacher matrices and inputs here but did
    # not plot them. Advance the same random stream before the next two series.
    for N in sizes:
        for _ in range(S):
            np.random.randn(N + S, n)
    orthogonal_errors = curve(orthogonal_blocks, sizes, W)
    hadamard_errors = curve(hadamard_blocks, sizes, W)
    points = [
        (gaussian_errors, "co", "Gaussian"),
        (orthogonal_errors, "gD", "Orthogonal block"),
        (hadamard_errors, "r^", "Hadamard block"),
    ]
    c = 1 - 4 / np.pi**2
    plot(
        sizes,
        [
            (m / sizes, "k:", r"$m/N$"),
            (c * m / sizes, "k--", r"$(1-\tfrac{4}{\pi^2})\,m/N$"),
            (0.026 + 0.363 * n / sizes, "k-", r"$0.026 + 0.363\,n/N$"),
        ],
        points,
        r"$\overline{d}_{\boldsymbol G, \boldsymbol I}$",
        "fig02",
        ylim=(2.0**-9, 1.4),
    )


if __name__ == "__main__":
    main()
