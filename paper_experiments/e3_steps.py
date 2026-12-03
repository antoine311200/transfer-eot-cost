"""E3 - number of steps N of the learned tilting flow (Gaussian plans, closed-form truth).

Theorems "Robustness to sampler errors" (c) and "Errors accumulate additively" of the paper: with a
per-step sampler error eta, the final error behaves like
C delta + eta / delta and is minimal at delta ~ sqrt(eta). On the grid (E1, fig_e1_convergence (c)) the
error is U-shaped in N; this script measures the same curve for the learned scheme, where eta is the
error of the learned rates and of the conditional sampler at each step.

Each N is run in its own folder <out>/N<N>/ (the files of e3_gaussian are named by method only), and
the figure fig_e3_steps is drawn in <out>/ from all the folders found there.

Usage:
    python -m paper_experiments.e3_steps --dim 5 --steps 2 5 10 20 40 --budget quick --out figures/e3_steps
    python -m paper_experiments.e3_steps --dim 5 --steps 20 --set standardize=true --out figures/e3_steps_std
    python -m paper_experiments.e3_steps --out figures/e3_steps --plot-only
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np

from paper_experiments.common import load_data, save_fig, setup_style
from paper_experiments.e3_gaussian import (
    CLOSED_FORM, TRAINER_METHODS, GaussianProblem, compute_method, compute_problem, final_errors,
)
from paper_experiments.generative import STYLE, parse_overrides

# relative W2 error of the plan, decomposed into its marginals and its coupling (see e3_gaussian.final_errors)
METRICS = [("w2_rel", r"(a) $W_2$ error of the plan"), ("w2_marg_rel", r"(b) $W_2$ error of the marginals"),
           ("w2_proj_rel", r"(c) $W_2$ error of the coupling")]


def _runs(out, d):
    """{N: {method: data}} for the folders <out>/N<N>/ that contain results in dimension d."""
    res = {}
    for folder in glob.glob(os.path.join(out, "N*")):
        match = re.fullmatch(r"N(\d+)", os.path.basename(folder))
        if not match:
            continue
        for m in TRAINER_METHODS:
            f = os.path.join(folder, "data", f"e3_d{d}_{m}.npz")
            if os.path.exists(f):
                D = load_data(folder, f"e3_d{d}_{m}")
                _, D["final_w2_marg_rel"], D["final_w2_proj_rel"] = final_errors(folder, d, m)
                res.setdefault(int(match.group(1)), {})[m] = D
    return dict(sorted(res.items()))


def plot_steps(out, d):
    import matplotlib.pyplot as plt

    runs = _runs(out, d)
    if not runs:
        return
    P = load_data(os.path.join(out, f"N{next(iter(runs))}"), f"e3_d{d}_problem")
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9))
    for (key, title), ax in zip(METRICS, axes):
        for m in TRAINER_METHODS:
            Ns = [N for N in runs if m in runs[N]]
            if Ns:
                ax.plot(Ns, [runs[N][m][f"final_{key}"] for N in Ns], "o-", ms=4, color=STYLE[m]["color"],
                        label=STYLE[m]["label"])
        for c in CLOSED_FORM:
            if key != "w2_marg_rel":     # the closed-form baselines have the exact marginals
                ax.axhline(P[f"{c}_w2_rel"], ls="--", lw=1, color=STYLE[c]["color"], label=STYLE[c]["label"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(list(runs))
        ax.set_xticklabels([str(N) for N in runs])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("number of steps $N$")
        ax.set_title(title)
    axes[0].legend(fontsize=6.5)
    fig.suptitle(f"Gaussian plans, $d = {d}$: final error against the number of steps", fontsize=9)
    fig.tight_layout()
    save_fig(fig, out, f"fig_e3_steps_d{d}")
    plt.close(fig)


def print_summary(out, d):
    runs = _runs(out, d)
    for N, by_method in runs.items():
        for m, D in by_method.items():
            print(f"[e3_steps] d={d} N={N:3d} {m:9s} W2={D['final_w2_rel']:.3f} (marginals {D['final_w2_marg_rel']:.3f}, "
                  f"coupling {D['final_w2_proj_rel']:.3f})  latent={D['final_latent_err']:.3f}  var_x={D['final_var_ratio_x']:.2f}  "
                  f"var_y={D['final_var_ratio_y']:.2f}  ({D['seconds']:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures/e3_steps")
    ap.add_argument("--dim", type=int, default=5)
    ap.add_argument("--steps", type=int, nargs="*", default=[2, 5, 10, 20, 40])
    ap.add_argument("--methods", nargs="*", default=["tilting"], choices=TRAINER_METHODS)
    ap.add_argument("--budget", default="quick", choices=["smoke", "quick", "full"])
    ap.add_argument("--rho", type=float, default=0.9)
    ap.add_argument("--vol", type=float, default=3.0)
    ap.add_argument("--shift", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_style()
    if not args.plot_only:
        prob = GaussianProblem(d=args.dim, rho=args.rho, vol=args.vol, shift=args.shift, seed=args.seed)
        for N in args.steps:
            folder = os.path.join(args.out, f"N{N}")
            compute_problem(prob, folder)
            overrides = {**parse_overrides(args.set), "iterations": N}
            for m in args.methods:
                compute_method(prob, m, args.budget, folder, seed=args.seed, verbose=args.verbose, overrides=overrides)
                plot_steps(args.out, args.dim)
    plot_steps(args.out, args.dim)
    print_summary(args.out, args.dim)
    print(f"[e3_steps] figure in {args.out}")


if __name__ == "__main__":
    main()
