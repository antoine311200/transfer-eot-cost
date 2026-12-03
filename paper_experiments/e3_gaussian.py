"""E3 - Gaussian plans in dimension d, with a closed-form exact transfer.

A non-degenerate joint Gaussian pi_0 on R^d x R^d is the EOT plan of the bilinear cost
c(x, y) = -eps <x, M y> between its marginals, with M = -K / eps where K is the cross block of its
precision matrix. Tilts exp(phi(x) + psi(y)) with quadratic phi, psi keep K, so the exact transfer
to new Gaussian marginals N(m_1, A_1), N(n_1, B_1) is the unique joint Gaussian with these marginals
and precision cross block K. It is computed by Gaussian iterative proportional fitting on the
precision blocks:

    P <- A_1^{-1} + K Q^{-1} K^T,      Q <- B_1^{-1} + K^T P^{-1} K.

The new marginals model a volatility regime change: every coordinate is rescaled by a random factor
in [1/3, 3] and the means move. Under such a change the correlations of the exact transfer differ from
those of the reference, so "keep the correlations" (the usual practice for scenario generation) is
biased, while the tilting flow should recover the exact transfer.

Methods: tilting flow, notilt and particles (repository trainer), and three closed-form baselines:
same correlation (whitened cross-correlation of pi_0 kept) and EOT with a quadratic cost whose eps is
fitted on pi_0.

Data (one file per dimension and method, so that methods can run in parallel):
    <out>/data/e3_d<d>_problem.npz          problem, exact transfer, closed-form baselines
    <out>/data/e3_d<d>_<method>.npz         final moments, 5000 pairs, errors along the path

Figures:
    fig_e3_correlations   cross-correlation blocks corr(x_i, y_j): reference, exact, baselines, ours
    fig_e3_path           errors to the exact plan pi_t along the flow, and latent-cost error
    fig_e3_dimension      final errors as the dimension grows

Usage:
    python -m paper_experiments.e3_gaussian --dims 2 5 10 32 --budget quick --out figures/e3
    python -m paper_experiments.e3_gaussian --dims 10 --methods tilting --budget full
    python -m paper_experiments.e3_gaussian --out figures/e3 --plot-only
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import sqrtm
from scipy.optimize import minimize_scalar
from scipy.stats import ortho_group

from paper_experiments.common import gaussian_w2_sq, load_data, save_data, save_fig, setup_style
from paper_experiments.generative import STYLE, iteration_times, parse_overrides, rows_to_arrays, run_method

TRAINER_METHODS = ("tilting", "notilt", "particles")
CLOSED_FORM = ("copula", "quadratic")


# ---------------------------------------------------------------------------
# Gaussian algebra
# ---------------------------------------------------------------------------

def _sym(S):
    return 0.5 * (S + S.T)


def _sqrtm(S):
    return _sym(np.real(sqrtm(_sym(S))))


def gaussian_transfer(K: np.ndarray, A: np.ndarray, B: np.ndarray, tol: float = 1e-12, max_iter: int = 100_000):
    """Joint covariance with marginal covariances (A, B) and precision cross block K (Gaussian IPF)."""
    d = A.shape[0]
    Ai, Bi = np.linalg.inv(A), np.linalg.inv(B)
    Q = Bi.copy()
    for _ in range(max_iter):
        P = Ai + K @ np.linalg.solve(Q, K.T)
        Q_new = Bi + K.T @ np.linalg.solve(P, K)
        if np.abs(Q_new - Q).max() < tol * np.abs(Q).max():
            Q = Q_new
            break
        Q = Q_new
    P = Ai + K @ np.linalg.solve(Q, K.T)
    Lam = np.block([[P, K], [K.T, Q]])
    S = _sym(np.linalg.inv(Lam))
    assert np.abs(S[:d, :d] - A).max() < 1e-6 * np.abs(A).max(), "Gaussian IPF did not converge"
    return S


def w2_geodesic(A0, A1, t):
    """Covariance at time t of the W2 geodesic between N(0, A0) and N(0, A1)."""
    r = _sqrtm(A0)
    ri = np.linalg.inv(r)
    T = ri @ _sqrtm(r @ A1 @ r) @ ri
    L = (1 - t) * np.eye(len(A0)) + t * T
    return _sym(L @ A0 @ L)


def cross_precision(S: np.ndarray, d: int) -> np.ndarray:
    return np.linalg.inv(S)[:d, d:]


def correlation(S: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.diag(S))
    return S / s[:, None] / s[None, :]


def _random_cov(d, rng, lo=0.5, hi=2.0):
    O = ortho_group.rvs(d, random_state=rng) if d > 1 else np.ones((1, 1))
    return _sym(O @ np.diag(rng.uniform(lo, hi, d)) @ O.T)


@dataclass
class GaussianProblem:
    d: int = 5
    rho: float = 0.9            # canonical correlations of the reference plan lie in [rho - 0.3, rho]
    vol: float = 3.0            # regime change: coordinates rescaled by factors in [1 / vol, vol]
    shift: float = 2.0          # norm of the mean displacement of each marginal
    seed: int = 0
    S0: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        d, rng = self.d, np.random.default_rng(self.seed)
        self.A0, self.B0 = _random_cov(d, rng), _random_cov(d, rng)
        O = ortho_group.rvs(d, random_state=rng) if d > 1 else np.ones((1, 1))
        R = O @ np.diag(rng.uniform(self.rho - 0.3, self.rho, d)) @ O.T   # whitened cross-correlation
        self.C0 = _sqrtm(self.A0) @ R @ _sqrtm(self.B0)
        self.m0, self.n0 = np.zeros(d), np.zeros(d)
        self.S0 = np.block([[self.A0, self.C0], [self.C0.T, self.B0]])
        self.K = cross_precision(self.S0, d)
        # volatility regime change: coordinate-wise rescaling by factors in [1 / vol, vol], and a shift
        lv = np.log(self.vol)
        Da = np.diag(np.exp(rng.uniform(-lv, lv, d)))
        Db = np.diag(np.exp(rng.uniform(-lv, lv, d)))
        self.A1, self.B1 = _sym(Da @ self.A0 @ Da), _sym(Db @ self.B0 @ Db)
        u = rng.normal(size=d)
        v = rng.normal(size=d)
        self.m1 = self.shift * u / np.linalg.norm(u)
        self.n1 = self.shift * v / np.linalg.norm(v)
        if self.vol == 1.0:     # identity test: no change of covariance
            self.A1, self.B1 = self.A0.copy(), self.B0.copy()
        self.S1 = gaussian_transfer(self.K, self.A1, self.B1)

    # exact plan along the marginal path followed by the trainer (W2 geodesics, through the bridges)
    def path(self, t: float):
        A = w2_geodesic(self.A0, self.A1, t)
        B = w2_geodesic(self.B0, self.B1, t)
        m = np.concatenate([(1 - t) * self.m0 + t * self.m1, (1 - t) * self.n0 + t * self.n1])
        return m, gaussian_transfer(self.K, A, B)

    def mean1(self):
        return np.concatenate([self.m1, self.n1])

    # samplers (numpy) for the trainer
    def reference_pairs(self, rng):
        L = np.linalg.cholesky(self.S0)

        def sample(n):
            z = rng.normal(size=(n, 2 * self.d)) @ L.T
            return z[:, :self.d], z[:, self.d:]
        return sample

    def new_marginal(self, which, rng):
        m, S = (self.m1, self.A1) if which == "x" else (self.n1, self.B1)
        L = np.linalg.cholesky(S)
        return lambda n: m + rng.normal(size=(n, self.d)) @ L.T

    # closed-form baselines
    def baselines(self) -> dict:
        d = self.d
        R0 = np.linalg.inv(_sqrtm(self.A0)) @ self.C0 @ np.linalg.inv(_sqrtm(self.B0))
        C = _sqrtm(self.A1) @ R0 @ _sqrtm(self.B1)
        copula = np.block([[self.A1, C], [C.T, self.B1]])

        # quadratic cost |x - y|^2 / eps has precision cross block -2 I / eps; fit eps on pi_0
        def fit(log_eps):
            S = gaussian_transfer(-2.0 / np.exp(log_eps) * np.eye(d), self.A0, self.B0)
            return gaussian_w2_sq(self.m0 * 0, S, self.m0 * 0, self.S0)
        res = minimize_scalar(fit, bounds=(np.log(1e-2), np.log(1e3)), method="bounded")
        eps_q = float(np.exp(res.x))
        quad = gaussian_transfer(-2.0 / eps_q * np.eye(d), self.A1, self.B1)
        return dict(copula=copula, quadratic=quad, eps_quadratic=eps_q)


def moment_errors(prob: GaussianProblem, m: np.ndarray, S: np.ndarray, m_ref: np.ndarray, S_ref: np.ndarray):
    d = prob.d
    w2 = np.sqrt(max(gaussian_w2_sq(m, S, m_ref, S_ref), 0.0))
    K_hat = cross_precision(S, d)

    def cond(T, a, b):   # covariance of the block a given the block b
        return T[a, a] - T[a, b] @ np.linalg.solve(T[b, b], T[b, a])
    X, Y = slice(0, d), slice(d, 2 * d)
    return dict(w2=w2, w2_rel=w2 / np.sqrt(np.trace(S_ref)),
                corr_err=np.linalg.norm(correlation(S)[:d, d:] - correlation(S_ref)[:d, d:]) / d,
                latent_err=np.linalg.norm(K_hat - prob.K) / np.linalg.norm(prob.K),
                # diagnostics: which part of the plan is off
                mean_err_x=np.linalg.norm(m[X] - m_ref[X]) / np.sqrt(np.trace(S_ref[X, X])),
                mean_err_y=np.linalg.norm(m[Y] - m_ref[Y]) / np.sqrt(np.trace(S_ref[Y, Y])),
                var_ratio_x=np.trace(S[X, X]) / np.trace(S_ref[X, X]),
                var_ratio_y=np.trace(S[Y, Y]) / np.trace(S_ref[Y, Y]),
                cond_var_ratio_y=np.trace(cond(S, Y, X)) / np.trace(cond(S_ref, Y, X)),
                cond_var_ratio_x=np.trace(cond(S, X, Y)) / np.trace(cond(S_ref, X, Y)))


# ---------------------------------------------------------------------------
# compute
# ---------------------------------------------------------------------------

def projected_w2_rel(S: np.ndarray, d: int, mean1: np.ndarray, S1: np.ndarray) -> float:
    """Coupling error: relative W2 error of the KL projection of N(., S) onto Pi(mu_1, nu_1).

    The projection is a separable tilt, so it keeps the cross block of the precision matrix and only
    corrects the marginals: this error measures the coupling (latent cost) alone. It must be read together
    with the marginal error (marginal_w2_rel): every separable tilt of pi_0, including pi_0 itself, projects
    exactly onto pi_1 (tilting relation) and has a coupling error of 0.
    """
    try:
        P = gaussian_transfer(cross_precision(S, d), S1[:d, :d], S1[d:, d:])
    except (AssertionError, np.linalg.LinAlgError):
        return float("nan")
    return float(np.sqrt(max(gaussian_w2_sq(mean1, P, mean1, S1), 0.0)) / np.sqrt(np.trace(S1)))


def marginal_w2_rel(mean: np.ndarray, S: np.ndarray, d: int, mean1: np.ndarray, S1: np.ndarray) -> float:
    """Marginal error: sqrt(W2(mu_hat, mu_1)^2 + W2(nu_hat, nu_1)^2) / sqrt(tr S1) for the Gaussian fits."""
    X, Y = slice(0, d), slice(d, 2 * d)
    w2 = sum(max(gaussian_w2_sq(mean[b], S[b, b], mean1[b], S1[b, b]), 0.0) for b in (X, Y))
    return float(np.sqrt(w2) / np.sqrt(np.trace(S1)))


def compute_problem(prob: GaussianProblem, out: str):
    base = prob.baselines()
    m1 = prob.mean1()
    errs = {k: moment_errors(prob, m1, base[k], m1, prob.S1) for k in CLOSED_FORM}
    data = dict(d=prob.d, S0=prob.S0, S1=prob.S1, K=prob.K, mean1=m1, A1=prob.A1, B1=prob.B1,
                eps_quadratic=base["eps_quadratic"])
    for k in CLOSED_FORM:
        data[f"{k}_cov"] = base[k]
        for e, v in errs[k].items():
            data[f"{k}_{e}"] = v
    save_data(out, f"e3_d{prob.d}_problem", **data)
    return data


def compute_method(prob: GaussianProblem, method: str, budget: str, out: str, seed: int = 0, verbose=False,
                   overrides=None):
    rng = np.random.default_rng(seed + 1)
    times = iteration_times(budget, overrides)
    path = {round(t, 10): prob.path(t) for t in times}

    def callback(t, x, y):
        z = np.concatenate([x, y], axis=1)
        m, S = path[round(t, 10)]
        return moment_errors(prob, z.mean(0), np.cov(z.T), m, S)

    hidden = max(64, 4 * prob.d)
    res = run_method(method, prob.reference_pairs(rng), prob.new_marginal("x", rng), prob.new_marginal("y", rng),
                     dim=prob.d, budget=budget, source_std=1.0, hidden_size=hidden, callback=callback,
                     n_eval=20_000, seed=seed, verbose=verbose, overrides=overrides)
    z = np.concatenate([res["x"], res["y"]], axis=1)
    mean, cov = z.mean(0), np.cov(z.T)
    final = moment_errors(prob, mean, cov, prob.mean1(), prob.S1)
    final["w2_proj_rel"] = projected_w2_rel(cov, prob.d, prob.mean1(), prob.S1)
    final["w2_marg_rel"] = marginal_w2_rel(mean, cov, prob.d, prob.mean1(), prob.S1)
    path_arrays = rows_to_arrays(res["rows"])
    data = dict(mean=mean, cov=cov, x=res["x"][:5000], y=res["y"][:5000], seconds=res["seconds"], budget=budget,
                **{f"final_{k}": v for k, v in final.items()},
                **{f"path_{k}": v for k, v in path_arrays.items()})
    save_data(out, f"e3_d{prob.d}_{method}", **data)
    print(f"[e3] d={prob.d:3d} {method:10s} W2_rel={final['w2_rel']:.4f}  (marginals {final['w2_marg_rel']:.4f}, "
          f"coupling {final['w2_proj_rel']:.4f})  corr_err={final['corr_err']:.4f}  latent_err={final['latent_err']:.3f}"
          f"  ({res['seconds']:.0f}s)")
    print("      diagnostics: " + "  ".join(f"{k}={final[k]:.3f}" for k in final if k.startswith(("mean_", "var_", "cond_"))))
    return data


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def _available(out):
    files = glob.glob(os.path.join(out, "data", "e3_d*_problem.npz"))
    return sorted(int(re.search(r"e3_d(\d+)_problem", f).group(1)) for f in files)


def _load(out, d):
    res = {"problem": load_data(out, f"e3_d{d}_problem")}
    for m in TRAINER_METHODS:
        if os.path.exists(os.path.join(out, "data", f"e3_d{d}_{m}.npz")):
            res[m] = load_data(out, f"e3_d{d}_{m}")
    return res


def plot_correlations(out, d=None):
    import matplotlib.pyplot as plt

    dims = _available(out)
    if not dims:
        return
    d = d if d in dims else max([k for k in dims if k <= 10] or dims)
    R = _load(out, d)
    P = R["problem"]
    panels = [("reference plan $\\pi_0$", P["S0"], None), ("exact transfer", P["S1"], None),
              (STYLE["copula"]["label"], P["copula_cov"], P["copula_corr_err"])]
    for m in ("tilting", "particles"):
        if m in R:
            panels.append((STYLE[m]["label"], R[m]["cov"], R[m]["final_corr_err"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.15 * len(panels) + 0.6, 2.55))
    for ax, (title, S, err) in zip(np.atleast_1d(axes), panels):
        im = ax.imshow(correlation(S)[:d, d:], cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(title if err is None else f"{title}\nerror $= {err:.3f}$", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    np.atleast_1d(axes)[0].set_ylabel("$x_i$")
    for ax in np.atleast_1d(axes):
        ax.set_xlabel("$y_j$")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label(r"$\mathrm{corr}(x_i, y_j)$")
    save_fig(fig, out, "fig_e3_correlations")
    plt.close(fig)


def plot_path(out, d=None):
    import matplotlib.pyplot as plt

    dims = _available(out)
    if not dims:
        return
    d = d if d in dims else max([k for k in dims if k <= 10] or dims)
    R = _load(out, d)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0))
    for m in TRAINER_METHODS:
        if m not in R:
            continue
        st = STYLE[m]
        axes[0].plot(R[m]["path_t"], R[m]["path_w2_rel"], "o-", ms=2.5, color=st["color"], label=st["label"])
        axes[1].plot(R[m]["path_t"], R[m]["path_latent_err"], "o-", ms=2.5, color=st["color"], label=st["label"])
        if "path_cond_var_ratio_y" in R[m]:
            axes[2].plot(R[m]["path_t"], R[m]["path_cond_var_ratio_y"], "o-", ms=2.5, color=st["color"],
                         label=st["label"] + r", $Y \mid X$")
            axes[2].plot(R[m]["path_t"], R[m]["path_cond_var_ratio_x"], "s--", ms=2.5, lw=1, color=st["color"],
                         alpha=0.7, label=st["label"] + r", $X \mid Y$")
    axes[0].set_ylabel(r"$W_2(\hat\pi_t, \pi_t) / \sqrt{\mathrm{tr}\,\Sigma_t}$")
    axes[0].set_title(f"(a) distance to the exact flow, $d = {d}$")
    axes[1].set_ylabel(r"$\|\hat K_t - K\| / \|K\|$")
    axes[1].set_title("(b) latent cost carried by the coupling")
    axes[2].axhline(1.0, color=STYLE["truth"]["color"], ls="--", lw=1)
    axes[2].set_ylabel("conditional variance / exact")
    axes[2].set_title("(c) spread of the conditionals")
    for ax in axes:
        ax.set_xlabel("$t$")
        ax.set_yscale("log")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6.5)
    fig.tight_layout()
    save_fig(fig, out, "fig_e3_path")
    plt.close(fig)


def plot_dimension(out):
    import matplotlib.pyplot as plt

    dims = _available(out)
    if not dims:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for key, ax, ylab in [("w2_rel", axes[0], r"$W_2(\hat\pi_1, \pi_1) / \sqrt{\mathrm{tr}\,\Sigma_1}$"),
                          ("corr_err", axes[1], r"cross-correlation error")]:
        for m in CLOSED_FORM:
            vals = [load_data(out, f"e3_d{d}_problem")[f"{m}_{key}"] for d in dims]
            ax.plot(dims, vals, "s--", ms=3.5, lw=1, color=STYLE[m]["color"], label=STYLE[m]["label"])
        for m in TRAINER_METHODS:
            ds = [d for d in dims if os.path.exists(os.path.join(out, "data", f"e3_d{d}_{m}.npz"))]
            if ds:
                vals = [load_data(out, f"e3_d{d}_{m}")[f"final_{key}"] for d in ds]
                ax.plot(ds, vals, "o-", ms=4, color=STYLE[m]["color"], label=STYLE[m]["label"])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(dims)
        ax.set_xticklabels([str(d) for d in dims])
        ax.set_xlabel("dimension $d$")
        ax.set_ylabel(ylab)
    axes[0].set_title("(a) error of the transferred plan")
    axes[1].set_title(r"(b) error on $\mathrm{corr}(x_i, y_j)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_fig(fig, out, "fig_e3_dimension")
    plt.close(fig)


def final_errors(out, d, m):
    """(plan, marginal, coupling) relative W2 errors of method m in dimension d (NaN if not run).

    The closed-form baselines have the exact marginals, so their error is a pure coupling error. Errors
    of files written before the decomposition was added are recomputed from the saved moments.
    """
    P = load_data(out, f"e3_d{d}_problem")
    if m in CLOSED_FORM:
        return P[f"{m}_w2_rel"], 0.0, P[f"{m}_w2_rel"]
    if not os.path.exists(os.path.join(out, "data", f"e3_d{d}_{m}.npz")):
        return (float("nan"),) * 3
    D = load_data(out, f"e3_d{d}_{m}")
    marg = D.get("final_w2_marg_rel", marginal_w2_rel(D["mean"], D["cov"], d, P["mean1"], P["S1"]))
    coup = D.get("final_w2_proj_rel", projected_w2_rel(D["cov"], d, P["mean1"], P["S1"]))
    return D["final_w2_rel"], marg, coup


def print_summary(out):
    """Rows of the paper's table: relative W2 error of the plan, of its marginals, and of its coupling."""
    dims = _available(out)
    if not dims:
        return
    rows = [("same correlation", "copula"), ("quadratic cost", "quadratic")] + \
           [(STYLE[m]["label"], m) for m in ("particles", "notilt", "tilting")]
    print(f"[e3] summary (d = {', '.join(map(str, dims))}): W2 of the plan | of the marginals | of the coupling")
    for label, m in rows:
        errs = [final_errors(out, d, m) for d in dims]
        cells = [f"${e[i]:.3f}$" for i in range(3) for e in errs]
        print(f"    {label:24s} & " + " & ".join(cells) + r" \\")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures/e3")
    ap.add_argument("--dims", type=int, nargs="*", default=[2, 5, 10, 32])
    ap.add_argument("--methods", nargs="*", default=list(TRAINER_METHODS), choices=TRAINER_METHODS)
    ap.add_argument("--budget", default="quick", choices=["smoke", "quick", "full"])
    ap.add_argument("--rho", type=float, default=0.9)
    ap.add_argument("--vol", type=float, default=3.0)
    ap.add_argument("--shift", type=float, default=2.0,
                    help="mean displacement; --vol 1 --shift 0 gives the identity transfer (pi_t = pi_0 for all t)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override trainer settings, e.g. --set iterations=10 cfm_epochs=1000 advance_steps=100")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_style()
    overrides = parse_overrides(args.set)
    if not args.plot_only:
        for d in args.dims:
            prob = GaussianProblem(d=d, rho=args.rho, vol=args.vol, shift=args.shift, seed=args.seed)
            P = compute_problem(prob, args.out)
            print(f"[e3] d={d:3d} closed form: " + "  ".join(f"{k} W2_rel={P[k + '_w2_rel']:.4f}" for k in CLOSED_FORM))
            for m in args.methods:
                compute_method(prob, m, args.budget, args.out, seed=args.seed, verbose=args.verbose,
                               overrides=overrides)
                # figures are refreshed after every run, so partial results can be inspected
                plot_correlations(args.out)
                plot_path(args.out)
                plot_dimension(args.out)
    plot_correlations(args.out)
    plot_path(args.out)
    plot_dimension(args.out)
    print_summary(args.out)
    print(f"[e3] figures in {args.out}")


if __name__ == "__main__":
    main()
