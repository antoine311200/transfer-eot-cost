"""E2 - Transfer of a 2D entropic plan with a hidden, non-quadratic cost (the "swirl" cost).

The reference plan pi_0 is the EOT plan, at temperature eps, of the swirl cost

    c(x, y) = |R(theta(|x|)) x - y|^2,      theta(r) = theta_max exp(-r^2 / (2 s^2)),

(points near the origin prefer partners rotated by up to theta_max) between mu_0 = nu_0 = N(0, I).
The algorithm only receives samples of pi_0 and of the new marginals mu_1 (three blobs) and nu_1
(a ring); it never sees c. The exact transfer is the EOT plan of the same cost between mu_1 and nu_1,
computed by Sinkhorn on samples. A practitioner who has to guess a cost would use the quadratic
one, which pairs each blob with the closest arc of the ring instead of the rotated one.

Methods: tilting flow, notilt and particles (repository trainer), EOT with the quadratic cost
(Sinkhorn, same eps), exact transfer.

Metrics: energy distance in R^4 between the transferred plan and the exact one; error on the
conditional mean x -> E[Y | X = x] (k-nearest-neighbour estimate from each coupling, the exact
one from the Sinkhorn potentials); energy distance to the exact plan pi_t along the flow.

Data:
    <out>/data/e2_problem.npz            atoms, exact plan, quadratic baseline, queries
    <out>/data/e2_<method>.npz           pairs, conditional samples, metrics, errors along the path

Figures:
    fig_e2_couplings      pairings (top) and conditional laws of 3 query points (bottom)
    fig_e2_metrics        energy distance, conditional-mean error, error along the flow

Usage:
    python -m paper_experiments.e2_hidden_cost --budget quick --out figures/e2
    python -m paper_experiments.e2_hidden_cost --methods tilting --budget full --out figures/e2
    python -m paper_experiments.e2_hidden_cost --out figures/e2 --plot-only
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import gaussian_kde

from paper_experiments.common import (
    conditional_weights, energy_distance, knn_conditional_mean, knn_conditional_samples, load_data, save_data,
    save_fig, setup_style, sinkhorn_potentials,
)
from paper_experiments.generative import STYLE, iteration_times, parse_overrides, rows_to_arrays, run_method

TRAINER_METHODS = ("tilting", "notilt", "particles")
QUERIES = np.array([[0.0, 1.6], [-1.39, -0.8], [1.25, -0.55]])   # one point in each blob of mu_1
QUERY_COLORS = ["#CD4164", "#3468DE", "#00A898"]


@dataclass
class SwirlProblem:
    eps: float = 0.3
    theta_max: float = 2.0
    s: float = 1.2
    n_atoms: int = 2000
    jitter: float = 0.04
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    # hidden cost
    def warp(self, x):
        th = self.theta_max * np.exp(-(x ** 2).sum(1) / (2 * self.s ** 2))
        c, s = np.cos(th), np.sin(th)
        return np.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1]], axis=1)

    def cost(self, X, Y):
        return ((self.warp(X)[:, None, :] - Y[None, :, :]) ** 2).sum(-1)

    @staticmethod
    def quadratic(X, Y):
        return ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)

    # marginals
    def mu0(self, n, rng=None):
        return (rng or self.rng).normal(size=(n, 2))

    nu0 = mu0

    def mu1(self, n, rng=None):
        rng = rng or self.rng
        ang = np.deg2rad([90.0, 210.0, 330.0])[rng.integers(0, 3, n)]
        r = 1.6
        return np.stack([r * np.cos(ang), r * np.sin(ang)], 1) + 0.42 * rng.normal(size=(n, 2))

    def nu1(self, n, rng=None):
        rng = rng or self.rng
        a = rng.uniform(0, 2 * np.pi, n)
        r = 2.0 + 0.15 * rng.normal(size=n)
        return np.stack([r * np.cos(a), r * np.sin(a)], 1)

    # discrete EOT plans on samples
    def plan(self, X, Y, cost="hidden"):
        C = self.cost(X, Y) if cost == "hidden" else self.quadratic(X, Y)
        a = np.full(len(X), 1 / len(X))
        b = np.full(len(Y), 1 / len(Y))
        return sinkhorn_potentials(C, self.eps, a, b)

    def sample_plan(self, P, X, Y, n, rng):
        flat = P.ravel() / P.sum()
        i, j = np.unravel_index(rng.choice(flat.size, size=n, p=flat), P.shape)
        return (X[i] + self.jitter * rng.normal(size=(n, 2)), Y[j] + self.jitter * rng.normal(size=(n, 2)))


def _sqdist(X, Y):
    return ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)


# ---------------------------------------------------------------------------
# compute
# ---------------------------------------------------------------------------

def compute_problem(prob: SwirlProblem, out: str, n_pairs: int = 20_000, n_queries: int = 1000, n_cond: int = 1500):
    rng = np.random.default_rng(prob.seed + 10)
    X0, Y0 = prob.mu0(prob.n_atoms, rng), prob.nu0(prob.n_atoms, rng)
    X1, Y1 = prob.mu1(prob.n_atoms, rng), prob.nu1(prob.n_atoms, rng)
    _, _, P0 = prob.plan(X0, Y0)
    _, g1, P1 = prob.plan(X1, Y1)
    _, gq, Pq = prob.plan(X1, Y1, cost="quadratic")
    xq = prob.mu1(n_queries, rng)
    exact_mean = conditional_weights(prob.cost(xq, Y1), g1, prob.eps) @ Y1
    data = dict(X0=X0, Y0=Y0, X1=X1, Y1=Y1, P0=P0, P1=P1, eps=prob.eps, queries=QUERIES, xq=xq,
                exact_mean=exact_mean)
    truth_x, truth_y = prob.sample_plan(P1, X1, Y1, n_pairs, rng)
    data["ref_x"], data["ref_y"] = prob.sample_plan(P0, X0, Y0, n_pairs, rng)
    for name, P, g, C in (("truth", P1, g1, prob.cost), ("quadratic", Pq, gq, prob.quadratic)):
        x, y = (truth_x, truth_y) if name == "truth" else prob.sample_plan(P, X1, Y1, n_pairs, rng)
        W = conditional_weights(C(QUERIES, Y1), g, prob.eps)
        cond = np.stack([Y1[rng.choice(len(Y1), n_cond, p=w)] + prob.jitter * rng.normal(size=(n_cond, 2))
                         for w in W])
        data.update(_metrics(name, x, y, cond, truth_x, truth_y, xq, exact_mean, rng))
    # floor: a second independent sample of the exact plan
    x2, y2 = prob.sample_plan(P1, X1, Y1, n_pairs, rng)
    data["floor_energy"] = energy_distance(np.c_[x2, y2], np.c_[truth_x, truth_y], seed=1)
    data["floor_cond_mean_rmse"] = data["truth_cond_mean_rmse"]
    save_data(out, "e2_problem", **data)
    print(f"[e2] exact plan vs itself: energy {data['floor_energy']:.4f}; quadratic cost: energy "
          f"{data['quadratic_energy']:.4f}, conditional mean RMSE {data['quadratic_cond_mean_rmse']:.3f}")
    return data


def _metrics(name, x, y, cond, truth_x, truth_y, xq, exact_mean, rng):
    est = knn_conditional_mean(x, y, xq, k=50)
    return {f"{name}_x": x, f"{name}_y": y, f"{name}_cond": cond,
            f"{name}_energy": energy_distance(np.c_[x, y], np.c_[truth_x, truth_y], seed=1),
            f"{name}_cond_mean_rmse": float(np.sqrt(((est - exact_mean) ** 2).sum(1).mean()))}


def compute_path(prob: SwirlProblem, budget: str, out: str, n_path: int = 1200, n_samples: int = 3000,
                 overrides=None):
    """Samples of the exact plans pi_t at the iteration times of the budget (cached in data/)."""
    times = iteration_times(budget, overrides)
    name = f"e2_path_n{len(times) - 1}"
    if os.path.exists(os.path.join(out, "data", f"{name}.npz")):
        return load_data(out, name)
    P = load_data(out, "e2_problem")
    rng = np.random.default_rng(prob.seed + 30)
    sub = rng.choice(len(P["X0"]), n_path, replace=False)
    # the marginals of pi_t follow the displacement interpolations (the path of the learned OT bridges)
    X0, X1 = P["X0"][sub], P["X1"][sub][linear_sum_assignment(_sqdist(P["X0"][sub], P["X1"][sub]))[1]]
    Y0, Y1 = P["Y0"][sub], P["Y1"][sub][linear_sum_assignment(_sqdist(P["Y0"][sub], P["Y1"][sub]))[1]]
    samples = []
    for t in times:
        Xt, Yt = (1 - t) * X0 + t * X1, (1 - t) * Y0 + t * Y1
        _, _, Pt = prob.plan(Xt, Yt)
        samples.append(np.c_[prob.sample_plan(Pt, Xt, Yt, n_samples, rng)])
    data = dict(times=times, samples=np.stack(samples))
    save_data(out, name, **data)
    return data


def compute_method(prob: SwirlProblem, method: str, budget: str, out: str, seed: int = 0, verbose=False,
                   overrides=None):
    P = load_data(out, "e2_problem")
    rng = np.random.default_rng(seed + 20)
    path_data = compute_path(prob, budget, out, overrides=overrides)
    path = {round(t, 10): S for t, S in zip(path_data["times"], path_data["samples"])}

    def callback(t, x, y):
        return {"energy": energy_distance(np.c_[x, y][:3000], path[round(t, 10)], seed=2)}

    def reference_pairs(n):   # fresh samples of the discrete plan pi_0, slightly jittered
        return prob.sample_plan(P["P0"], P["X0"], P["Y0"], n, rng)

    res = run_method(method, reference_pairs, lambda n: prob.mu1(n, rng), lambda n: prob.nu1(n, rng), dim=2,
                     budget=budget, source_std=0.5, callback=callback, n_eval=3000, seed=seed, verbose=verbose,
                     overrides=overrides)
    x, y = res["x"], res["y"]
    cond = np.stack([knn_conditional_samples(x, y, q, k=min(400, len(x) // 20)) for q in QUERIES])
    data = _metrics(method, x[:20_000], y[:20_000], cond, P["truth_x"], P["truth_y"], P["xq"], P["exact_mean"], rng)
    data = {k.replace(f"{method}_", "", 1): v for k, v in data.items()}
    data.update(seconds=res["seconds"], budget=budget,
                **{f"path_{k}": v for k, v in rows_to_arrays(res["rows"]).items()})
    save_data(out, f"e2_{method}", **data)
    print(f"[e2] {method:10s} energy {data['energy']:.4f}  conditional mean RMSE {data['cond_mean_rmse']:.3f}  "
          f"({res['seconds']:.0f}s)")
    return data


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def _get(out, name):
    """Return dict(x, y, cond, energy, cond_mean_rmse, path_*) for a method, or None if missing."""
    P = load_data(out, "e2_problem")
    if name in ("truth", "quadratic"):
        return {k[len(name) + 1:]: v for k, v in P.items() if k.startswith(name + "_")}
    if name == "reference":
        return dict(x=P["ref_x"], y=P["ref_y"], cond=None)
    f = os.path.join(out, "data", f"e2_{name}.npz")
    return load_data(out, f"e2_{name}") if os.path.exists(f) else None


def plot_couplings(out, gallery=("tilting", "notilt", "quadratic")):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    P = load_data(out, "e2_problem")
    cols = [("reference", r"reference plan $\pi_0$")]
    cols += [("truth", STYLE["truth"]["label"])]
    cols += [(m, STYLE[m]["label"]) for m in gallery if _get(out, m) is not None]
    n = len(cols)
    fig, axes = plt.subplots(2, n, figsize=(2.05 * n, 4.35), sharex=True, sharey=True)
    grid = np.linspace(-3.2, 3.2, 140)
    G = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    cmap = plt.get_cmap("twilight_shifted")
    for c, (name, title) in enumerate(cols):
        D = _get(out, name)
        x, y = D["x"], D["y"]
        ax = axes[0, c]
        if name == "reference":
            # x -> E[Y | X = x] on a polar grid: the swirl hidden in pi_0
            r, a = np.meshgrid([0.5, 1.0, 1.5, 2.0, 2.5], np.linspace(0, 2 * np.pi, 16, endpoint=False))
            xs = np.c_[(r * np.cos(a)).ravel(), (r * np.sin(a)).ravel()]
            ys = knn_conditional_mean(x, y, xs, k=150)
        else:
            idx = np.random.default_rng(3).choice(len(x), 220, replace=False)
            xs, ys = x[idx], y[idx]
        ang = (np.arctan2(xs[:, 1], xs[:, 0]) + np.pi) / (2 * np.pi)
        ax.add_collection(LineCollection(np.stack([xs, ys], 1), colors=cmap(ang), lw=0.55, alpha=0.6))
        ax.scatter(xs[:, 0], xs[:, 1], s=3, c=cmap(ang), lw=0)
        ax.scatter(ys[:, 0], ys[:, 1], s=5, facecolors="none", edgecolors=cmap(ang), lw=0.5)
        title_full = title
        if name not in ("reference", "truth"):
            title_full += f"\nenergy dist. $= {D['energy']:.3f}$"
        ax.set_title(title_full, fontsize=8.5)
        ax = axes[1, c]
        ynu = P["Y0"] if name == "reference" else P["Y1"]
        ax.scatter(ynu[:1500, 0], ynu[:1500, 1], s=1, c="#C8CEDA", lw=0)
        cond = D["cond"]
        if name == "reference":
            cond = [knn_conditional_samples(x, y, q, k=400) for q in P["queries"]]
            ax.text(0.5, 0.03, r"$\mu_0 = \nu_0 = N(0, I)$", transform=ax.transAxes, ha="center", fontsize=7.5)
        for q, col, cs in zip(P["queries"], QUERY_COLORS, cond):
            dens = gaussian_kde(cs.T, bw_method=0.25)(G.T).reshape(len(grid), len(grid))
            ax.contourf(grid, grid, dens, levels=np.array([0.15, 0.4, 0.7, 1.01]) * dens.max(),
                        colors=[col], alpha=0.25)
            ax.contour(grid, grid, dens, levels=[0.15 * dens.max()], colors=[col], linewidths=0.8)
            ax.plot(*q, marker="*", ms=9, color=col, mec="white", mew=0.6)
        for a in axes[:, c]:
            a.set_aspect("equal")
            a.set_xlim(-3.2, 3.2)
            a.set_ylim(-3.2, 3.2)
            a.set_xticks([-2, 0, 2])
            a.set_yticks([-2, 0, 2])
            a.grid(False)
    axes[0, 0].set_ylabel("pairs $x \\to y$")
    axes[1, 0].set_ylabel(r"law of $Y \mid X = x_\star$")
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    save_fig(fig, out, "fig_e2_couplings")
    plt.close(fig)


def plot_metrics(out):
    import matplotlib.pyplot as plt

    P = load_data(out, "e2_problem")
    names = ["quadratic"] + [m for m in TRAINER_METHODS if _get(out, m) is not None]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    for ax, key, title, floor in [(axes[0], "energy", "(a) energy distance to the exact plan", P["floor_energy"]),
                                  (axes[1], "cond_mean_rmse", r"(b) error on $\mathbb{E}[Y \mid X = x]$",
                                   P["floor_cond_mean_rmse"])]:
        vals = [_get(out, m)[key] for m in names]
        for i, (m, v) in enumerate(zip(names, vals)):
            ax.plot([i, i], [floor * 0.5, v], color=STYLE[m]["color"], lw=1.2, alpha=0.5)
            ax.plot(i, v, "o", ms=8, color=STYLE[m]["color"])
        ax.axhline(floor, color=STYLE["truth"]["color"], ls="--", lw=1, label="exact plan, resampled")
        ax.set_yscale("log")
        ax.set_ylim(floor * 0.5, max(vals) * 2.5)
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([STYLE[m]["label"].replace(" ", "\n", 1) for m in names], fontsize=7)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=6.5, loc="upper right")
    ax = axes[2]
    for m in TRAINER_METHODS:
        D = _get(out, m)
        if D is not None and "path_energy" in D:
            ax.plot(D["path_t"], D["path_energy"], "o-", ms=2.5, color=STYLE[m]["color"], label=STYLE[m]["label"])
    ax.axhline(P["floor_energy"], color=STYLE["truth"]["color"], ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"energy distance to $\pi_t$")
    ax.set_title(r"(c) error along the flow")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "fig_e2_metrics")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures/e2")
    ap.add_argument("--methods", nargs="*", default=list(TRAINER_METHODS), choices=TRAINER_METHODS)
    ap.add_argument("--budget", default="quick", choices=["smoke", "quick", "full"])
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gallery", nargs="*", default=["tilting", "notilt", "quadratic"],
                    help="columns of fig_e2_couplings after the reference and the exact plan")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override trainer settings, e.g. --set iterations=10 cfm_epochs=1000 advance_steps=100")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_style()
    overrides = parse_overrides(args.set)
    prob = SwirlProblem(eps=args.eps, seed=args.seed)
    if not args.plot_only:
        f = os.path.join(args.out, "data", "e2_problem.npz")
        old = load_data(args.out, "e2_problem") if os.path.exists(f) else None
        if old is None or abs(old["eps"] - prob.eps) > 1e-12:
            compute_problem(prob, args.out)   # new problem: results of other methods in this folder are stale
        for m in args.methods:
            compute_method(prob, m, args.budget, args.out, seed=args.seed, verbose=args.verbose, overrides=overrides)
            plot_couplings(args.out, args.gallery)
            plot_metrics(args.out)
    plot_couplings(args.out, args.gallery)
    plot_metrics(args.out)
    print(f"[e2] figures in {args.out}")


if __name__ == "__main__":
    main()
