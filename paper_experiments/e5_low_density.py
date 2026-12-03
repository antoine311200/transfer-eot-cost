"""E5 - Transfer into low-density regions: the tilting flow against one-shot reweighting.

Section "Why one-shot reweighting fails" of the paper: the effective sample size fraction of the one-shot
importance weights dpi_1/dpi_0 is exp(-D_2(pi_1 | pi_0)), exponentially small when the new marginals move
to regions where pi_0 has few samples, whereas each step of the tilting flow costs O(delta^2)
(Remark "continuation cost"). On Gaussian plans (E3) everything is in closed form: the exact transfer,
D_2(pi_1 | pi_0), and the exact one-shot weights.

The regime change of E3 is scaled by s in [0, 1]: coordinates are rescaled by factors in [vol^-s, vol^s]
and the means move by s * shift (the random draws are shared, so s = 1 is exactly E3). For each s:

  oracle one-shot   pairs of pi_0 reweighted by the EXACT density ratio dpi_1/dpi_0 (self-normalised):
                    the best any one-shot reweighting can do with n samples; n = 20k (quick budget) and
                    200k (full budget), over several seeds;
  one step          the learned scheme with N = 1 (rates at t = 0 and a single tilt of size 1);
  tilting flow      the learned scheme with N steps (budget, or --set iterations=N);
  closed form       same correlation and quadratic cost, as in E3.

D_2(pi_1 | pi_0) is infinite as soon as the variance grows by more than a factor 2 in some direction:
the one-shot weights then have infinite variance, whatever n.

Data:
    <out>/data/e5_d<d>_s<s>.npz              D_2, worst step of the flow, oracle one-shot, closed form
    <out>/s<s>/<method>/data/e3_d<d>_tilting.npz   learned runs (files of e3_gaussian)
Figure:
    fig_e5_low_density_d<d>   errors and effective sample sizes against s

Usage:
    python -m paper_experiments.e5_low_density --dim 2 --scales 0.25 0.5 0.75 1 --budget quick --out figures/e5
    python -m paper_experiments.e5_low_density --dim 2 --methods onestep --out figures/e5        # one method
    python -m paper_experiments.e5_low_density --dim 2 --out figures/e5 --plot-only
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from paper_experiments.common import gaussian_w2_sq, load_data, save_data, save_fig, setup_style
from paper_experiments.e3_gaussian import (
    CLOSED_FORM, GaussianProblem, compute_method, moment_errors, projected_w2_rel,
)
from paper_experiments.generative import STYLE, iteration_times, parse_overrides

LEARNED = {"tilting": dict(), "onestep": dict(iterations=1)}
LOCAL_STYLE = {
    "tilting": STYLE["tilting"],
    "onestep": dict(label="one step ($N = 1$)", color="#744CC0"),
    "oracle": dict(label="one-shot, exact weights", color="#3468DE"),
}


# ---------------------------------------------------------------------------
# Gaussian algebra
# ---------------------------------------------------------------------------

def gaussian_logpdf(z: np.ndarray, m: np.ndarray, S: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(S)
    u = np.linalg.solve(L, (z - m).T)
    return -0.5 * (u ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * len(m) * np.log(2 * np.pi)


def renyi2(m1, S1, m0, S0) -> float:
    """D_2(N(m1, S1) | N(m0, S0)) = log E_0[(p1 / p0)^2]; infinite unless 2 S1^-1 - S0^-1 > 0."""
    S1i, S0i = np.linalg.inv(S1), np.linalg.inv(S0)
    A = 2 * S1i - S0i
    if np.linalg.eigvalsh(A).min() <= 0:
        return float("inf")
    b = 2 * S1i @ m1 - S0i @ m0
    c = -m1 @ S1i @ m1 + 0.5 * m0 @ S0i @ m0
    n = len(m1)
    ld = lambda M: np.linalg.slogdet(M)[1]
    return float(c + 0.5 * b @ np.linalg.solve(A, b) + 0.5 * n * np.log(2 * np.pi) - 0.5 * ld(A)
                 - ld(2 * np.pi * S1) + 0.5 * ld(2 * np.pi * S0))


def _errors(prob: GaussianProblem, mean: np.ndarray, cov: np.ndarray) -> dict:
    m1, S1 = prob.mean1(), prob.S1
    try:
        e = moment_errors(prob, mean, cov, m1, S1)
    except np.linalg.LinAlgError:        # degenerate weights: the weighted covariance is singular
        w2 = np.sqrt(max(gaussian_w2_sq(mean, cov, m1, S1), 0.0)) / np.sqrt(np.trace(S1))
        e = dict(w2_rel=w2, latent_err=float("nan"), corr_err=float("nan"))
    e["w2_proj_rel"] = projected_w2_rel(cov, prob.d, m1, S1)
    return e


def oracle_oneshot(prob: GaussianProblem, n: int, rng) -> dict:
    """Self-normalised reweighting of n pairs of pi_0 by the exact density ratio dpi_1 / dpi_0."""
    z = rng.multivariate_normal(np.zeros(2 * prob.d), prob.S0, size=n)
    lw = gaussian_logpdf(z, prob.mean1(), prob.S1) - gaussian_logpdf(z, np.zeros(2 * prob.d), prob.S0)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    mean = w @ z
    zc = z - mean
    cov = (w[:, None] * zc).T @ zc
    e = _errors(prob, mean, cov)
    e["ess"] = 1.0 / (w ** 2).sum() / n
    return e


# ---------------------------------------------------------------------------
# compute
# ---------------------------------------------------------------------------

def _problem(args, s: float) -> GaussianProblem:
    return GaussianProblem(d=args.dim, rho=args.rho, vol=args.vol ** s, shift=args.shift * s, seed=args.seed)


def _thousands(n) -> str:
    return f"{int(n):,}".replace(",", r"\,")


def _tag(s: float) -> str:
    return f"s{s:.2f}"


def compute_scale(prob: GaussianProblem, s: float, budget: str, overrides: dict, n_oracle, seeds: int, out: str):
    m0 = np.zeros(2 * prob.d)
    D2 = renyi2(prob.mean1(), prob.S1, m0, prob.S0)
    times = iteration_times(budget, overrides)
    path = [prob.path(t) for t in times]
    step_D2 = max(renyi2(path[k + 1][0], path[k + 1][1], path[k][0], path[k][1]) for k in range(len(times) - 1))
    data = dict(s=s, d=prob.d, D2=D2, step_D2=step_D2, N=len(times) - 1, n_oracle=np.array(n_oracle))
    rng = np.random.default_rng(prob.seed + 50)
    for key in ("w2_rel", "w2_proj_rel", "latent_err", "ess"):
        data[f"oracle_{key}"] = np.full((len(n_oracle), seeds), np.nan)
    for i, n in enumerate(n_oracle):
        for r in range(seeds):
            e = oracle_oneshot(prob, n, rng)
            for key in ("w2_rel", "w2_proj_rel", "latent_err", "ess"):
                data[f"oracle_{key}"][i, r] = e[key]
    base = prob.baselines()
    for k in CLOSED_FORM:
        e = _errors(prob, prob.mean1(), base[k])
        for key in ("w2_rel", "latent_err"):
            data[f"{k}_{key}"] = e[key]
        data[f"{k}_w2_proj_rel"] = e["w2_rel"]
    save_data(out, f"e5_d{prob.d}_{_tag(s)}", **data)
    med = np.nanmedian(data["oracle_w2_rel"], axis=1)
    print(f"[e5] d={prob.d} s={s:.2f}: D2(pi_1|pi_0)={D2:.3g}  worst step D2={step_D2:.3f} (N={data['N']})  "
          f"oracle one-shot W2 (median over {seeds} seeds) "
          + "  ".join(f"n={n}: {v:.3f}" for n, v in zip(n_oracle, med)))
    return data


def _learned(out: str, s: float, d: int, method: str):
    folder = os.path.join(out, _tag(s), method)
    f = os.path.join(folder, "data", f"e3_d{d}_tilting.npz")
    return load_data(folder, f"e3_d{d}_tilting") if os.path.exists(f) else None


def _scales(out: str, d: int):
    prefix = f"e5_d{d}_s"
    files = [f for f in os.listdir(os.path.join(out, "data")) if f.startswith(prefix)] if os.path.isdir(
        os.path.join(out, "data")) else []
    return sorted(float(f[len(prefix):-4]) for f in files)


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------

def plot_low_density(out: str, d: int):
    import matplotlib.pyplot as plt

    scales = _scales(out, d)
    if not scales:
        return
    rows = [load_data(out, f"e5_d{d}_{_tag(s)}") for s in scales]
    # the error of the plan is the only one that cannot be reduced by not transferring: the coupling error
    # alone is 0 for pi_0 itself, whose projection onto Pi(mu_1, nu_1) is pi_1 (tilting relation)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))
    panels = [("w2_rel", r"(a) relative $W_2$ error of the plan")]
    for ax, (key, title) in zip(axes[:1], panels):
        for i, n in enumerate(rows[0]["n_oracle"]):
            vals = np.array([r[f"oracle_{key}"][i] for r in rows])
            q1, med, q3 = np.nanpercentile(vals, [25, 50, 75], axis=1)
            ls = "-" if i == 0 else "--"
            ax.plot(scales, med, ls, marker="s", ms=3, color=LOCAL_STYLE["oracle"]["color"],
                    label=f"{LOCAL_STYLE['oracle']['label']}, $n = {_thousands(n)}$")
            ax.fill_between(scales, q1, q3, color=LOCAL_STYLE["oracle"]["color"], alpha=0.12, lw=0)
        for m in LEARNED:
            pts = [(s, D[f"final_{key}"]) for s in scales if (D := _learned(out, s, d, m)) is not None
                   and f"final_{key}" in D]
            if pts:
                ax.plot(*zip(*pts), "o-", ms=4, color=LOCAL_STYLE[m]["color"], label=LOCAL_STYLE[m]["label"])
        for c in CLOSED_FORM:
            ax.plot(scales, [r[f"{c}_{key}"] for r in rows], ":", lw=1.2, color=STYLE[c]["color"],
                    label=STYLE[c]["label"])
        ax.set_yscale("log")
        ax.set_xlabel("transfer magnitude $s$")
        ax.set_title(title)
    axes[0].legend(fontsize=6)
    ax = axes[1]
    D2 = np.array([r["D2"] for r in rows])
    floor = 1e-20
    ax.plot(scales, np.clip(np.exp(-D2), floor, 1), "s-", ms=3, color=LOCAL_STYLE["oracle"]["color"],
            label=r"one-shot, $e^{-D_2(\pi_1 | \pi_0)}$")
    ess = np.array([np.nanmedian(r["oracle_ess"][0]) for r in rows])
    ax.plot(scales, ess, "s--", ms=3, color=LOCAL_STYLE["oracle"]["color"], alpha=0.6,
            label=f"one-shot, empirical ($n = {_thousands(rows[0]['n_oracle'][0])}$)")
    ax.plot(scales, [np.exp(-r["step_D2"]) for r in rows], "o-", ms=4, color=STYLE["tilting"]["color"],
            label=f"tilting flow, worst of $N = {int(rows[0]['N'])}$ steps")
    for s, v in zip(scales, D2):
        if not np.isfinite(v):
            ax.annotate(r"$\infty$", (s, floor), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(floor / 3, 2)
    ax.set_xlabel("transfer magnitude $s$")
    ax.set_title("(b) effective sample size fraction")
    ax.legend(fontsize=6)
    fig.tight_layout()
    save_fig(fig, out, f"fig_e5_low_density_d{d}")
    plt.close(fig)


def print_summary(out: str, d: int):
    for s in _scales(out, d):
        r = load_data(out, f"e5_d{d}_{_tag(s)}")
        cells = [f"D2={r['D2']:.3g}", f"oracle(n={int(r['n_oracle'][0])}) W2={np.nanmedian(r['oracle_w2_rel'][0]):.3f}"]
        for m in LEARNED:
            D = _learned(out, s, d, m)
            if D is not None:
                cells.append(f"{m} W2={D['final_w2_rel']:.3f}")
        cells.append(f"quadratic W2={r['quadratic_w2_rel']:.3f}")
        print(f"[e5] d={d} s={s:.2f}: " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures/e5")
    ap.add_argument("--dim", type=int, default=2)
    ap.add_argument("--scales", type=float, nargs="*", default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--methods", nargs="*", default=list(LEARNED), choices=list(LEARNED))
    ap.add_argument("--budget", default="quick", choices=["smoke", "quick", "full"])
    ap.add_argument("--n-oracle", type=int, nargs="*", default=[20_000, 200_000])
    ap.add_argument("--oracle-seeds", type=int, default=20)
    ap.add_argument("--rho", type=float, default=0.9)
    ap.add_argument("--vol", type=float, default=3.0)
    ap.add_argument("--shift", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_style()
    overrides = parse_overrides(args.set)
    if not args.plot_only:
        for s in args.scales:
            prob = _problem(args, s)
            compute_scale(prob, s, args.budget, overrides, args.n_oracle, args.oracle_seeds, args.out)
            for m in args.methods:
                folder = os.path.join(args.out, _tag(s), m)
                compute_method(prob, "tilting", args.budget, folder, seed=args.seed, verbose=args.verbose,
                               overrides={**overrides, **LEARNED[m]})
                plot_low_density(args.out, args.dim)
    plot_low_density(args.out, args.dim)
    print_summary(args.out, args.dim)
    print(f"[e5] figure in {args.out}")


if __name__ == "__main__":
    main()
