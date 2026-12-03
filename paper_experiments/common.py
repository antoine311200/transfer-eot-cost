"""Shared tools for the paper experiments: discrete EOT/projection solvers, metrics, figure style.

Everything here is numpy only, so that the exact (grid) experiment and the ground truths of the
generative experiments do not depend on torch.
"""
from __future__ import annotations

import os
import sys
from typing import Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Figure style: reuse the repository palette when available
# ---------------------------------------------------------------------------

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "src")):  # paper_theme.py, and dualwcfm when it is not pip-installed
    if _p not in sys.path:
        sys.path.append(_p)

try:  # repository palette (paper_theme.py at the repository root)
    import paper_theme as theme  # type: ignore
except Exception:  # pragma: no cover - fallback palette
    theme = None

PALETTE = {
    "truth": "#282C38",      # exact / ground truth (dark, dashed)
    "ours": "#CD4164",       # tilting flow (pink)
    "ours2": "#744CC0",      # second variant of the tilting flow (purple)
    "base1": "#3468DE",      # baseline 1 (blue)
    "base2": "#00A898",      # baseline 2 (teal)
    "base3": "#606C7C",      # baseline 3 (slate)
    "light": "#D0D8E8",
}


def setup_style() -> None:
    import logging

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logging.getLogger("fontTools").setLevel(logging.ERROR)  # font subsetting warnings in pdf output
    if theme is not None:
        theme.setup_style(serif=True)
    plt.rcParams.update({
        "axes.grid": True,
        "grid.alpha": 0.35,
        "legend.frameon": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def density_cmap():
    if theme is not None:
        return theme.CMAP_DENSITY
    import matplotlib.pyplot as plt
    return plt.get_cmap("Blues")


def save_data(out_dir: str, name: str, **arrays) -> str:
    """Save the raw data of a study (numpy arrays and scalars) to <out_dir>/data/<name>.npz."""
    d = os.path.join(out_dir, "data")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{name}.npz")
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})
    return path


def load_data(out_dir: str, name: str) -> dict:
    """Load the data saved by save_data; scalars come back as Python numbers."""
    with np.load(os.path.join(out_dir, "data", f"{name}.npz")) as z:
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def save_fig(fig, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, f"{name}.pdf")
    fig.savefig(pdf)
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=200)
    return pdf


# ---------------------------------------------------------------------------
# Discrete projections (Newton's method on the convex dual)
# ---------------------------------------------------------------------------

def _logsumexp_rows(L: np.ndarray) -> np.ndarray:
    m = L.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(L - m).sum(axis=1, keepdims=True)))[:, 0]


def project(log_ref: np.ndarray, mu: np.ndarray, nu: np.ndarray, tol: float = 1e-13,
            max_iter: int = 200, init: Tuple[np.ndarray, np.ndarray] | None = None
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """KL projection of the positive matrix exp(log_ref) onto the couplings of (mu, nu).

    Returns (P, phi, psi) with P = exp(log_ref + phi[:, None] + psi[None, :]) having marginals
    (mu, nu). Newton's method on F(phi, psi) = sum exp(log_ref + phi + psi) - <phi, mu> - <psi, nu>,
    whose Hessian [[diag(P 1), P], [P^T, diag(P^T 1)]] is the matrix of the tilting system; the
    gauge direction (1, -1) is removed by a rank-one correction. Converges quadratically, also for
    sharp plans where Sinkhorn's iterations are slow.
    """
    n, m = log_ref.shape
    phi = np.zeros(n) if init is None else init[0].copy()
    psi = np.zeros(m) if init is None else init[1].copy()
    v = np.concatenate([np.ones(n), -np.ones(m)]) / np.sqrt(n + m)

    def objective(ph, ps):
        L = log_ref + ph[:, None] + ps[None, :]
        mx = L.max()
        return np.exp(mx) * np.exp(L - mx).sum() - ph @ mu - ps @ nu

    # a few Sinkhorn sweeps give a good starting point
    if init is None:
        for _ in range(20):
            phi = np.log(mu) - _logsumexp_rows(log_ref + psi[None, :])
            psi = np.log(nu) - _logsumexp_rows((log_ref + phi[:, None]).T)
    for _ in range(max_iter):
        P = np.exp(log_ref + phi[:, None] + psi[None, :])
        p, q = P.sum(1), P.sum(0)
        grad = np.concatenate([p - mu, q - nu])
        if np.abs(grad).max() < tol:
            break
        H = np.block([[np.diag(p), P], [P.T, np.diag(q)]]) + np.outer(v, v)
        step = -np.linalg.solve(H, grad)
        f0 = objective(phi, psi)
        slope = grad @ step
        s = 1.0
        while True:
            ph, ps = phi + s * step[:n], psi + s * step[n:]
            if objective(ph, ps) <= f0 + 1e-4 * s * slope or s < 1e-10:
                break
            s *= 0.5
        phi, psi = ph, ps
    P = np.exp(log_ref + phi[:, None] + psi[None, :])
    return P, phi, psi


def eot_plan(cost: np.ndarray, eps: float, mu: np.ndarray, nu: np.ndarray, **kw) -> np.ndarray:
    """Discrete EOT plan of a cost between weights mu and nu (projection of exp(-c/eps) mu x nu)."""
    log_ref = -cost / eps + np.log(mu)[:, None] + np.log(nu)[None, :]
    return project(log_ref, mu, nu, **kw)[0]


def solve_rates(P: np.ndarray, f: np.ndarray, g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Minimiser of the quadratic energy E_P[(a + b)^2] - 2<a, f> - 2<b, g> (normal equations).

    f and g are the time derivatives of the marginal weights, d/dt mu_t and d/dt nu_t (each summing
    to zero). When P has marginals (mu_t, nu_t) this is the tilting system a + T b = zeta,
    b + S a = eta with zeta = f / mu_t and eta = g / nu_t.
    """
    n, m = P.shape
    p, q = P.sum(1), P.sum(0)
    v = np.concatenate([np.ones(n), -np.ones(m)]) / np.sqrt(n + m)
    H = np.block([[np.diag(p), P], [P.T, np.diag(q)]]) + np.outer(v, v)
    sol = np.linalg.solve(H, np.concatenate([f, g]))
    return sol[:n], sol[n:]


# ---------------------------------------------------------------------------
# Divergences between discrete couplings
# ---------------------------------------------------------------------------

def tv(P: np.ndarray, Q: np.ndarray) -> float:
    return 0.5 * float(np.abs(P - Q).sum())


def hilbert(P: np.ndarray, Q: np.ndarray) -> float:
    """Hilbert's projective metric d_H(P, Q) = osc log(P / Q) for positive arrays."""
    r = np.log(P) - np.log(Q)
    return float(r.max() - r.min())


def chi(P: np.ndarray, Q: np.ndarray) -> float:
    """chi(P | Q) = sqrt(chi^2(P | Q))."""
    return float(np.sqrt(((P / Q - 1.0) ** 2 * Q).sum()))


def renyi2(P: np.ndarray, Q: np.ndarray) -> float:
    """Renyi divergence of order 2, D_2(P | Q) = log E_Q[(dP/dQ)^2]."""
    return float(np.log((P ** 2 / Q).sum()))


def kl(p: np.ndarray, q: np.ndarray) -> float:
    return float((p * (np.log(p) - np.log(q))).sum())


def cross_difference(log_k: np.ndarray) -> float:
    """kappa = esssup over (x, x', y, y') of log k(x,y) k(x',y') / (k(x,y') k(x',y))."""
    # max over pairs of rows of osc_y (log k(x, .) - log k(x', .))
    best = 0.0
    for i in range(log_k.shape[0]):
        d = log_k[i][None, :] - log_k
        best = max(best, float((d.max(axis=1) - d.min(axis=1)).max()))
    return best


def blur(P: np.ndarray, h: float) -> np.ndarray:
    """Separable Gaussian smoothing of a discrete coupling (std h in grid cells), mass preserving."""
    if h <= 0:
        return P
    n, m = P.shape

    def kernel(k):
        idx = np.arange(k)
        K = np.exp(-0.5 * ((idx[:, None] - idx[None, :]) / h) ** 2)
        return K / K.sum(axis=0, keepdims=True)  # column-stochastic: preserves total mass

    return kernel(n) @ P @ kernel(m).T


# ---------------------------------------------------------------------------
# Empirical metrics between point clouds (for the generative experiments)
# ---------------------------------------------------------------------------

def energy_distance(X: np.ndarray, Y: np.ndarray, max_n: int = 4000, seed: int = 0) -> float:
    """Energy distance between two point clouds (V-statistic), subsampled to max_n points."""
    rng = np.random.default_rng(seed)
    if len(X) > max_n:
        X = X[rng.choice(len(X), max_n, replace=False)]
    if len(Y) > max_n:
        Y = Y[rng.choice(len(Y), max_n, replace=False)]

    def mean_dist(A, B):
        tot = 0.0
        for i in range(0, len(A), 1000):
            d = np.sqrt(((A[i:i + 1000, None, :] - B[None, :, :]) ** 2).sum(-1))
            tot += d.sum()
        return tot / (len(A) * len(B))

    return float(2 * mean_dist(X, Y) - mean_dist(X, X) - mean_dist(Y, Y))


def sinkhorn_potentials(C: np.ndarray, eps: float, a: np.ndarray, b: np.ndarray, n_iter: int = 5000,
                        tol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-domain Sinkhorn for empirical measures (large n, where Newton is too costly).

    Returns (f, g, P) with P_ij = exp((f_i + g_j - C_ij) / eps) having marginals (a, b).
    The conditional law of the plan given any point x (also outside the support of a) is
    pi(y_j | x) propto b_j exp((g_j - c(x, y_j)) / eps), see `conditional_weights`.
    """
    f = np.zeros(len(a))
    g = np.zeros(len(b))
    la, lb = np.log(a), np.log(b)
    for _ in range(n_iter):
        f_new = eps * la - eps * _logsumexp_rows((g[None, :] - C) / eps)
        g = eps * lb - eps * _logsumexp_rows(((f_new[:, None] - C) / eps).T)
        if np.abs(f_new - f).max() < tol * max(1.0, np.abs(f).max()):
            f = f_new
            break
        f = f_new
    return f, g, np.exp((f[:, None] + g[None, :] - C) / eps)


def sinkhorn_log(C: np.ndarray, eps: float, a: np.ndarray, b: np.ndarray, **kw) -> np.ndarray:
    return sinkhorn_potentials(C, eps, a, b, **kw)[2]


def conditional_weights(C_x: np.ndarray, g: np.ndarray, eps: float) -> np.ndarray:
    """Weights of pi(. | x) on the target atoms, from the costs C_x[k, j] = c(x_k, y_j) of new points.

    Uses the target potential g of `sinkhorn_potentials`, which already contains log b_j.
    """
    L = (g[None, :] - C_x) / eps
    L = L - L.max(axis=1, keepdims=True)
    W = np.exp(L)
    return W / W.sum(axis=1, keepdims=True)


def knn_conditional_mean(X: np.ndarray, Y: np.ndarray, queries: np.ndarray, k: int = 50) -> np.ndarray:
    """E[Y | X = x] estimated from coupling samples (X, Y) by averaging the k nearest neighbours in X."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k).fit(X)
    idx = nn.kneighbors(queries, return_distance=False)
    return Y[idx].mean(axis=1)


def knn_conditional_samples(X: np.ndarray, Y: np.ndarray, x: np.ndarray, k: int = 400) -> np.ndarray:
    """Samples of Y | X = x approximated by the Y's of the k nearest neighbours of x in X."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k).fit(X)
    return Y[nn.kneighbors(np.atleast_2d(x), return_distance=False)[0]]


def gaussian_w2_sq(m1: np.ndarray, S1: np.ndarray, m2: np.ndarray, S2: np.ndarray) -> float:
    """Squared Bures-Wasserstein distance between N(m1, S1) and N(m2, S2)."""
    from scipy.linalg import sqrtm

    r = sqrtm(S1)
    cross = np.real(sqrtm(r @ S2 @ r))
    return float(((m1 - m2) ** 2).sum() + np.trace(S1 + S2 - 2 * cross))


def sample_pairs(P: np.ndarray, X: np.ndarray, Y: np.ndarray, n: int, rng) -> Tuple[np.ndarray, np.ndarray]:
    """Draw n pairs (X_i, Y_j) from a discrete plan P on the supports X, Y."""
    flat = P.ravel() / P.sum()
    idx = rng.choice(flat.size, size=n, p=flat)
    i, j = np.unravel_index(idx, P.shape)
    return X[i], Y[j]


def barycentric_map(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Conditional mean x_i -> E_P[Y | X = x_i] of a discrete plan."""
    return (P @ Y) / P.sum(1, keepdims=True)
