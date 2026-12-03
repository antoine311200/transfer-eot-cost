"""Diagnostic: how much does one refit of the conditional flow lose, and does the loss compound?

This isolates the step of the trainer that regenerates the coupling: a conditional flow (same MLP,
same noise source, same CFM loss as dualwcfm) is fitted on pairs (x, y) of a Gaussian plan pi_0, then
y is regenerated from x. No duals, no bridges, no marginal change: the exact answer is pi_0 itself.

    single fit   fresh model, `steps` Adam steps, Euler integration with `ode_steps` steps
    refit loop   warm-started model, `rounds` times: fit on the current pairs, regenerate y | x

Printed and saved: the ratio of the conditional variance Var(Y | X) of the regenerated pairs to the
exact one (1 = exact, < 1 = conditionals too narrow), and the latent-cost error |K_hat - K| / |K|.

Usage:
    python -m paper_experiments.diag_cfm_refit --out figures/diag
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np

from paper_experiments import common  # noqa: F401  (adds src/ to the path)
from paper_experiments.common import save_data
from paper_experiments.e3_gaussian import GaussianProblem, moment_errors


def make_model(d, hidden, layers):
    from dualwcfm.mlp import MLP, torch_wrapper
    return torch_wrapper(MLP(dim=2 * d, out_dim=2 * d, w=hidden, n_layers=layers, time_varying=True))


def fit(model, x, y, steps, source_std, lr=1e-3, batch=1024, sigma=0.0, rng=None):
    import torch
    from dualwcfm.flow_matching import ConditionalFlowMatching

    fm = ConditionalFlowMatching(source_std=source_std)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X = torch.as_tensor(x, dtype=torch.float32)
    Y = torch.as_tensor(y, dtype=torch.float32)
    model.train()
    for _ in range(steps):
        i = torch.randint(0, len(X), (batch,))
        x0, x1 = X[i], Y[i]
        z = fm.source(x0)
        s = fm.random_time(batch, "cpu")
        xs = fm.interpolate(z, x1, s, sigma)
        loss = ((model(s, xs, x0) - fm.vector_field(xs, s, z, x1, extend=True, noisy=True)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def generate(model, x, source_std, ode_steps):
    import torch
    from dualwcfm.flow_matching import ConditionalFlowMatching

    fm = ConditionalFlowMatching(source_std=source_std)
    model.eval()
    X = torch.as_tensor(x, dtype=torch.float32)
    return fm.evolve(X, model, num_steps=ode_steps, extend=True)[:, : x.shape[1]].double().numpy()


def stats(prob, x, y, scale):
    z = np.concatenate([x, y], 1) * scale
    e = moment_errors(prob, z.mean(0), np.cov(z.T), np.zeros(2 * prob.d), prob.S0)
    return e["cond_var_ratio_y"], e["latent_err"], e["var_ratio_y"]


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures/diag")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    prob = GaussianProblem(d=args.d, vol=1.0, shift=0.0)
    rng = np.random.default_rng(args.seed)
    x, y = prob.reference_pairs(rng)(args.n)
    scale = float(np.abs(np.c_[x, y]).max())            # same normalisation as the trainer
    x, y = x / scale, y / scale

    rows = []
    print("single fit: steps, ode_steps, source_std (original units), hidden -> Var(Y|X) ratio, latent err")
    for steps, ode, sstd, hidden in itertools.product([300, 3000], [20, 100], [0.25, 1.0], [64]):
        t0 = time.time()
        torch.manual_seed(args.seed)
        m = fit(make_model(args.d, hidden, 2), x, y, steps, sstd / scale)
        yg = generate(m, x, sstd / scale, ode)
        cv, le, vy = stats(prob, x, yg, scale)
        rows.append(("single", steps, ode, sstd, hidden, 0, cv, le, vy))
        print(f"  {steps:5d} {ode:4d} {sstd:5.2f} {hidden:4d} -> {cv:.3f}  {le:.3f}   ({time.time() - t0:.0f}s)")

    print(f"refit loop ({args.rounds} rounds, warm start, 300 steps per round):")
    for ode, sstd in itertools.product([20, 100], [0.25, 1.0]):
        torch.manual_seed(args.seed)
        m = fit(make_model(args.d, 64, 2), x, y, 3000, sstd / scale)     # pretraining, as in the trainer
        yc = y.copy()
        line = []
        for r in range(1, args.rounds + 1):
            m = fit(m, x, yc, 300, sstd / scale, lr=5e-4)
            yc = generate(m, x, sstd / scale, ode)
            cv, le, vy = stats(prob, x, yc, scale)
            rows.append(("loop", 300, ode, sstd, 64, r, cv, le, vy))
            line.append(f"{cv:.2f}")
        print(f"  ode {ode:4d}, source_std {sstd:4.2f}: Var(Y|X) ratio per round " + " ".join(line))

    arr = np.array([r[1:] for r in rows], dtype=float)
    save_data(args.out, "diag_cfm_refit", kind=np.array([r[0] for r in rows]), table=arr,
              columns=np.array(["steps", "ode_steps", "source_std", "hidden", "round", "cond_var_ratio_y",
                                "latent_err", "var_ratio_y"]))
    plot(args.out)


def plot(out):
    import matplotlib.pyplot as plt
    from paper_experiments.common import load_data, save_fig, setup_style

    setup_style()
    z = load_data(out, "diag_cfm_refit")
    loop = z["table"][z["kind"] == "loop"]
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    for ode, col in ((20, "#CD4164"), (100, "#00A898")):
        for s, ls in ((0.25, "-"), (1.0, "--")):
            sel = loop[(loop[:, 1] == ode) & (loop[:, 2] == s)]
            ax.plot(np.r_[0, sel[:, 4]], np.r_[1, sel[:, 5]], "o" + ls, ms=3, color=col,
                    label=f"{ode} Euler steps, source std {s:g}")
    ax.axhline(1, color="#282C38", ls=":", lw=1)
    ax.set_xlabel("refit round")
    ax.set_ylabel(r"$\mathrm{Var}(Y \mid X)$ / exact")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "fig_diag_refit")
    plt.close(fig)


if __name__ == "__main__":
    main()
