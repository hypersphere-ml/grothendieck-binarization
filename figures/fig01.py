"""Figure 2: the sample estimate (2.8) of E_G[d_G] for the Rademacher G of Corollary 2.3 and the Hadamard block G of
Corollary 2.4: S draws of G, S of W for each, S of x for each W, with n = m = 128 and S = 100."""

import numpy as np

if __package__:
    from .common import S, errors, hadamard_blocks, m, n, plot, rademacher, unit_rows
else:
    from common import S, errors, hadamard_blocks, m, n, plot, rademacher, unit_rows


def pooled_errors(draw, N):
    out = []
    for _ in range(S):
        G = draw(N)
        for _ in range(S):
            out.append(errors(G, unit_rows(np.random.randn(m, n))))
    return np.concatenate(out)


def main():
    np.random.seed(0)
    sizes = n * 2 ** np.arange(7)
    # Both series share one random stream. Keep this order for the published draws.
    rad = [pooled_errors(rademacher, N) for N in sizes]
    had = [pooled_errors(hadamard_blocks, N) for N in sizes]
    c = 1 - 4 / np.pi**2
    plot(
        sizes,
        [(m / sizes, "k-", r"$m/N$"), (c * m / sizes, "k--", r"$(1-\tfrac{4}{\pi^2})\,m/N$")],
        [(rad, "bs", "Rademacher"), (had, "r^", "Hadamard block")],
        r"$\overline{d}_{\boldsymbol{G}}$",
        "fig01",
    )


if __name__ == "__main__":
    main()
