"""E1 - Exact tilting flow on a grid.

Everything in this experiment is computed exactly on a grid of [0, 1] x [0, 1], so that the
statements of the paper can be checked without any learning error:

* the reference plan pi_0 is the EOT plan of a hidden non-quadratic cost c(x, y) = (y - g(x))^2
  between two reference marginals; the algorithm only ever sees pi_0, never c;
* the target plan pi_1 = EOT plan of the same cost between new marginals equals the KL projection
  of pi_0 (tilting relation / cost elimination), which is checked numerically;
* the tilting flow pi_t is the projection of pi_0 onto the couplings of a geometric marginal path,
  and the rates (a_t, b_t) solve the tilting system;
* the explicit Euler scheme is run with exact rates (idealized scheme), with rates recomputed from
  the current iterate (implemented scheme), and with a systematic sampler error at every step.

Studies (each saves its raw data to <out>/data/e1_<study>.npz and a figure to <out>/):

  overview     heatmaps of pi_0, the target pi_1, the Euler output, and the EOT plan of a guessed
               quadratic cost                                              -> fig_e1_overview
  path         snapshots of the exact flow and of the Euler iterates      -> fig_e1_path
  convergence  first-order convergence in total variation, Hilbert's metric and chi, uniformly
               along the path, and the error floor created by sampler errors
                                                                          -> fig_e1_convergence
  oneshot      effective sample size of one-shot reweighting vs one Euler step, as the
               marginals move away                                        -> fig_e1_oneshot
  stability    Lipschitz stability of the transfer map in Hilbert's metric vs the bound
               1 / (1 - tanh(kappa / 4))                                  -> fig_e1_stability

Usage:
    python -m paper_experiments.e1_grid --out figures/e1                  # compute + plot (~3 min)
    python -m paper_experiments.e1_grid --out figures/e1 --plot-only      # re-plot from saved data
    python -m paper_experiments.e1_grid --studies convergence oneshot --n 120
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from paper_experiments.common import (
    PALETTE, blur, chi, cross_difference, density_cmap, eot_plan, hilbert, kl, load_data, project,
    renyi2, save_data, save_fig, setup_style, solve_rates, tv,
)


# ---------------------------------------------------------------------------
# Problem
# ---------------------------------------------------------------------------

def _bumps(x: np.ndarray, centers, widths, weights, floor: float) -> np.ndarray:
    d = sum(w * np.exp(-0.5 * ((x - c) / s) ** 2) for c, s, w in zip(centers, widths, weights))
    d = d / d.sum() + floor / len(x)
    return d / d.sum()


@dataclass
class GridProblem:
    n: int = 150
    eps: float = 0.02
    amp: float = 0.32           # amplitude of the hidden warp g(x) = 0.5 + amp sin(2 pi x)
    floor: float = 0.05         # uniform floor: keeps log-densities bounded (Assumption on paths)
    x: np.ndarray = field(init=False)

    def __post_init__(self):
        self.x = (np.arange(self.n) + 0.5) / self.n
        x = self.x
        self.mu0 = _bumps(x, [0.3, 0.7], [0.12, 0.12], [1, 1], self.floor)
        self.nu0 = _bumps(x, [0.5], [0.2], [1], self.floor)
        self.mu1 = _bumps(x, [0.22, 0.72], [0.07, 0.1], [0.65, 0.35], self.floor)
        self.nu1 = _bumps(x, [0.2, 0.8], [0.07, 0.07], [1, 1], self.floor)

    # hidden cost, never given to the transfer algorithm
    def g(self, x):
        return 0.5 + self.amp * np.sin(2 * np.pi * x)

    def cost(self) -> np.ndarray:
        return (self.x[None, :] - self.g(self.x)[:, None]) ** 2

    def quadratic_cost(self) -> np.ndarray:
        return (self.x[None, :] - self.x[:, None]) ** 2

    def reference_plan(self, eps: float | None = None) -> np.ndarray:
        return eot_plan(self.cost(), self.eps if eps is None else eps, self.mu0, self.nu0)


@dataclass
class GeometricPath:
    """mu_t proportional to mu0^(1-t) mu1^t, same for nu; d/dt mu_t = mu_t (lr - E_{mu_t}[lr])."""
    mu0: np.ndarray
    mu1: np.ndarray
    nu0: np.ndarray
    nu1: np.ndarray

    def __post_init__(self):
        self.lr_mu = np.log(self.mu1) - np.log(self.mu0)
        self.lr_nu = np.log(self.nu1) - np.log(self.nu0)

    @staticmethod
    def _at(p0, lr, t):
        w = p0 * np.exp(t * lr)
        return w / w.sum()

    def marginals(self, t: float):
        return self._at(self.mu0, self.lr_mu, t), self._at(self.nu0, self.lr_nu, t)

    def velocities(self, t: float):
        mu, nu = self.marginals(t)
        return mu * (self.lr_mu - mu @ self.lr_mu), nu * (self.lr_nu - nu @ self.lr_nu)


def exact_flow(pi0: np.ndarray, path: GeometricPath, times: np.ndarray) -> List[np.ndarray]:
    """pi_t = KL projection of pi_0 onto Pi(mu_t, nu_t), warm-started along the times."""
    out, init = [], None
    log0 = np.log(pi0)
    for t in times:
        mu, nu = path.marginals(t)
        P, phi, psi = project(log0, mu, nu, init=init)
        init = (phi, psi)
        out.append(P)
    return out


def euler(pi0: np.ndarray, path: GeometricPath, N: int, scheme: str = "implemented",
          exact: Dict[float, np.ndarray] | None = None, sampler_blur: float = 0.0,
          keep: bool = False):
    """Explicit Euler scheme pi_{k+1} propto exp(delta F_k) pi_k.

    scheme = "idealized": F_k = exact rates of pi_{t_k} (needs `exact`).
    scheme = "implemented": F_k minimizes the energy with the current iterate in place of pi_{t_k}.
    sampler_blur > 0: the iterate is smoothed after each step (systematic sampler error).
    """
    delta = 1.0 / N
    P = pi0.copy()
    iterates = [P.copy()] if keep else None
    for k in range(N):
        t = k * delta
        f, g = path.velocities(t)
        ref = exact[round(t, 10)] if scheme == "idealized" else P
        a, b = solve_rates(ref, f, g)
        P = P * np.exp(delta * (a[:, None] + b[None, :]))
        P = P / P.sum()
        if sampler_blur > 0:
            P = blur(P, sampler_blur)
        if keep:
            iterates.append(P.copy())
    return (P, iterates) if keep else P


def _heat(ax, P, n, vmax, cmap):
    ax.imshow(np.sqrt(P.T * n ** 2), origin="lower", extent=[0, 1, 0, 1], cmap=cmap,
              vmin=0, vmax=vmax, aspect="auto", interpolation="bilinear")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.grid(False)


# ---------------------------------------------------------------------------
# overview
# ---------------------------------------------------------------------------

def compute_overview(prob: GridProblem, N: int = 20) -> dict:
    pi0 = prob.reference_plan()
    path = GeometricPath(prob.mu0, prob.mu1, prob.nu0, prob.nu1)
    truth = eot_plan(prob.cost(), prob.eps, prob.mu1, prob.nu1)
    proj = project(np.log(pi0), prob.mu1, prob.nu1)[0]
    guess = eot_plan(prob.quadratic_cost(), prob.eps, prob.mu1, prob.nu1)
    ours = euler(pi0, path, N, "implemented")
    kappa = cross_difference(np.log(pi0) - np.log(prob.mu0)[:, None] - np.log(prob.nu0)[None, :])
    return dict(x=prob.x, mu0=prob.mu0, nu0=prob.nu0, mu1=prob.mu1, nu1=prob.nu1, pi0=pi0, truth=truth,
                projection=proj, guess=guess, ours=ours, N=N, kappa=kappa, eps=prob.eps,
                cost_elimination_tv=tv(proj, truth), cost_elimination_dH=hilbert(proj, truth),
                tv_ours=tv(ours, truth), dH_ours=hilbert(ours, truth), tv_guess=tv(guess, truth),
                tv_reference=tv(pi0, truth))


def plot_overview(d: dict, out: str):
    import matplotlib.pyplot as plt

    n = len(d["x"])
    panels = [
        (d["pi0"], d["mu0"], d["nu0"], r"reference plan $\pi_0$", None, PALETTE["base1"]),
        (d["truth"], d["mu1"], d["nu1"], r"target $\pi_1$ (hidden cost)", None, PALETTE["ours2"]),
        (d["ours"], d["ours"].sum(1), d["ours"].sum(0), rf"tilting flow, $N={d['N']}$ steps",
         d["tv_ours"], PALETTE["ours2"]),
        (d["guess"], d["mu1"], d["nu1"], "EOT with a guessed quadratic cost", d["tv_guess"], PALETTE["ours2"]),
    ]
    fig = plt.figure(figsize=(10.2, 2.95))
    outer = fig.add_gridspec(1, 4, wspace=0.28)
    vmax = max(np.sqrt(p[0] * n ** 2).max() for p in panels)
    for k, (P, mu, nu, title, err, col) in enumerate(panels):
        inner = outer[k].subgridspec(2, 2, width_ratios=[5, 1], height_ratios=[1, 5], wspace=0.04, hspace=0.04)
        ax = fig.add_subplot(inner[1, 0])
        axt = fig.add_subplot(inner[0, 0], sharex=ax)
        axr = fig.add_subplot(inner[1, 1], sharey=ax)
        _heat(ax, P, n, vmax, density_cmap())
        ax.set_xlabel("$x$")
        if k == 0:
            ax.set_ylabel("$y$")
        else:
            ax.tick_params(labelleft=False)
        axt.fill_between(d["x"], mu * n, color=col, alpha=0.25, lw=0)
        axt.plot(d["x"], mu * n, color=col, lw=1)
        axr.fill_betweenx(d["x"], nu * n, color=col, alpha=0.25, lw=0)
        axr.plot(nu * n, d["x"], color=col, lw=1)
        for a in (axt, axr):
            a.axis("off")
        label = title if err is None else f"{title}\n" + rf"$\mathrm{{TV}}$ to target $= {err:.3f}$"
        axt.set_title(label, fontsize=9, pad=3)
    save_fig(fig, out, "fig_e1_overview")
    plt.close(fig)


# ---------------------------------------------------------------------------
# path
# ---------------------------------------------------------------------------

def compute_path(prob: GridProblem, N: int = 10, ks=(0, 3, 5, 7, 10)) -> dict:
    pi0 = prob.reference_plan()
    path = GeometricPath(prob.mu0, prob.mu1, prob.nu0, prob.nu1)
    times = np.array([k / N for k in ks])
    exact = exact_flow(pi0, path, times)
    _, its = euler(pi0, path, N, "implemented", keep=True)
    return dict(x=prob.x, N=N, ks=np.array(ks), times=times, exact=np.stack(exact),
                euler=np.stack([its[k] for k in ks]))


def plot_path(d: dict, out: str):
    import matplotlib.pyplot as plt

    n = len(d["x"])
    ks, times = d["ks"], d["times"]
    fig, axes = plt.subplots(2, len(ks), figsize=(10.2, 4.1), sharex=True, sharey=True)
    vmax = np.sqrt(d["exact"] * n ** 2).max()
    for c, (k, t) in enumerate(zip(ks, times)):
        for r, P in enumerate([d["exact"][c], d["euler"][c]]):
            ax = axes[r, c]
            _heat(ax, P, n, vmax, density_cmap())
            if r == 0:
                ax.set_title(f"$t = {t:.1f}$")
            if r == 1 and k > 0:
                ax.text(0.03, 0.04, rf"$\mathrm{{TV}} = {tv(P, d['exact'][c]):.3f}$", transform=ax.transAxes,
                        fontsize=7, color=PALETTE["truth"],
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
        axes[1, c].set_xlabel("$x$")
    axes[0, 0].set_ylabel("exact flow\n$y$")
    axes[1, 0].set_ylabel(f"Euler, $N={d['N']}$\n$y$")
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save_fig(fig, out, "fig_e1_path")
    plt.close(fig)


# ---------------------------------------------------------------------------
# convergence
# ---------------------------------------------------------------------------

def compute_convergence(prob: GridProblem, Ns=(5, 10, 20, 40, 80, 160, 320), along_Ns=(5, 10, 20, 40),
                        blurs=(0.3, 0.6, 1.2)) -> dict:
    pi0 = prob.reference_plan()
    path = GeometricPath(prob.mu0, prob.mu1, prob.nu0, prob.nu1)
    Nmax = max(Ns)
    assert all(Nmax % N == 0 for N in Ns + along_Ns)
    times = np.arange(Nmax + 1) / Nmax
    flow = exact_flow(pi0, path, times)
    exact = {round(t, 10): P for t, P in zip(times, flow)}
    target = flow[-1]
    out = dict(Ns=np.array(Ns), along_Ns=np.array(along_Ns), blurs=np.array(blurs))
    for s in ("idealized", "implemented"):
        errs = np.zeros((len(Ns), 3))
        for i, N in enumerate(Ns):
            P = euler(pi0, path, N, s, exact=exact)
            errs[i] = (tv(P, target), hilbert(P, target), chi(P, target))
        out[f"err_{s}"] = errs                  # columns: TV, d_H, chi
    for N in along_Ns:
        _, its = euler(pi0, path, N, "implemented", keep=True)
        out[f"along_dH_{N}"] = np.array([hilbert(P, exact[round(k / N, 10)]) for k, P in enumerate(its)])
        out[f"along_tv_{N}"] = np.array([tv(P, exact[round(k / N, 10)]) for k, P in enumerate(its)])
    out["floor_tv"] = np.array([[tv(euler(pi0, path, N, "implemented", sampler_blur=h), target) for N in Ns]
                                for h in blurs])
    return out


def plot_convergence(d: dict, out: str):
    import matplotlib.pyplot as plt

    Ns = d["Ns"]
    delta = 1.0 / Ns
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0))
    ax = axes[0]
    styles = [(0, PALETTE["base1"], r"$\mathrm{TV}$"), (1, PALETTE["ours"], r"$d_H$"),
              (2, PALETTE["base2"], r"$\chi$")]
    from matplotlib.lines import Line2D
    for j, col, lab in styles:
        ax.loglog(delta, d["err_implemented"][:, j], "o-", color=col, ms=3.5)
        ax.loglog(delta, d["err_idealized"][:, j], "s--", color=col, ms=3, lw=1, alpha=0.7)
    ref = d["err_implemented"][2, 2] * delta / delta[2] * 2.5
    ax.loglog(delta, ref, ":", color=PALETTE["truth"], lw=1.2)
    handles = [Line2D([], [], color=col, lw=2, label=lab) for _, col, lab in styles]
    handles += [Line2D([], [], color=PALETTE["base3"], marker="o", ms=3.5, label="rates from iterate"),
                Line2D([], [], color=PALETTE["base3"], marker="s", ms=3, ls="--", lw=1, label="exact rates"),
                Line2D([], [], color=PALETTE["truth"], ls=":", lw=1.2, label="slope 1")]
    ax.legend(handles=handles, fontsize=6.5, ncol=2, loc="upper left", columnspacing=0.8, handlelength=1.8)
    ax.set_ylim(top=ax.get_ylim()[1] * 30)
    ax.set_xlabel(r"step size $\delta = 1/N$")
    ax.set_ylabel(r"error at $t = 1$")
    ax.set_title("(a) first-order convergence")

    ax = axes[1]
    cols = [PALETTE["base1"], PALETTE["base2"], PALETTE["ours2"], PALETTE["ours"]]
    for col, N in zip(cols, d["along_Ns"]):
        e = d[f"along_tv_{N}"]
        ax.plot(np.arange(N + 1) / N, N * e, "o-", color=col, ms=2.5, label=f"$N={N}$")
    ax.set_xlabel("$t_k$")
    ax.set_ylabel(r"$N \cdot \mathrm{TV}(\tilde\pi_k, \pi_{t_k})$")
    ax.set_title("(b) error along the path, rescaled by $N$")
    ax.legend(fontsize=7)

    ax = axes[2]
    ax.loglog(Ns, d["err_implemented"][:, 0], "o-", color=PALETTE["truth"], ms=3, label="exact sampler")
    shades = [PALETTE["base1"], PALETTE["ours2"], PALETTE["ours"]]
    for col, h, e in zip(shades, d["blurs"], d["floor_tv"]):
        ax.loglog(Ns, e, "o-", color=col, ms=3, label=f"sampler bias $h={h:g}$")
        j = int(np.argmin(e))
        ax.plot(Ns[j], e[j], "*", color=col, ms=10, mec="white", mew=0.6, zorder=5)
    ax.set_xlabel("number of steps $N$")
    ax.set_ylabel(r"$\mathrm{TV}(\tilde\pi_N, \pi_1)$")
    ax.set_title(r"(c) sampler errors: optimal $N$ ($\star$)")
    ax.legend(fontsize=7)
    fig.tight_layout(w_pad=1.2)
    save_fig(fig, out, "fig_e1_convergence")
    plt.close(fig)


# ---------------------------------------------------------------------------
# one-shot reweighting
# ---------------------------------------------------------------------------

def compute_oneshot(prob: GridProblem, svals=None, Ns=(10, 40), n_samples: int = 100_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    svals = np.linspace(0.0, 2.0, 21) if svals is None else np.asarray(svals)
    pi0 = prob.reference_plan()
    log0 = np.log(pi0)
    lr_mu = np.log(prob.mu1) - np.log(prob.mu0)
    lr_nu = np.log(prob.nu1) - np.log(prob.nu0)
    flat0 = pi0.ravel() / pi0.sum()
    draws = rng.choice(flat0.size, size=n_samples, p=flat0)
    D2, ess_emp, kl_marg = [], [], []
    step = {N: [] for N in Ns}
    for s in svals:
        mu_s = prob.mu0 * np.exp(s * lr_mu); mu_s /= mu_s.sum()
        nu_s = prob.nu0 * np.exp(s * lr_nu); nu_s /= nu_s.sum()
        path = GeometricPath(prob.mu0, mu_s, prob.nu0, nu_s)
        target = project(log0, mu_s, nu_s)[0]
        w = (target.ravel() / flat0)[draws]
        D2.append(renyi2(target, pi0))
        ess_emp.append(w.sum() ** 2 / (w ** 2).sum() / n_samples)
        kl_marg.append(max(kl(mu_s, prob.mu0), kl(nu_s, prob.nu0)))
        for N in Ns:
            flow = exact_flow(pi0, path, np.arange(N + 1) / N)
            step[N].append(min(np.exp(-renyi2(flow[k + 1], flow[k])) for k in range(N)))
    out = dict(s=svals, D2=np.array(D2), ess_empirical=np.array(ess_emp), kl_marg=np.array(kl_marg),
               Ns=np.array(Ns), n_samples=n_samples)
    for N in Ns:
        out[f"step_ess_{N}"] = np.array(step[N])
    return out


def plot_oneshot(d: dict, out: str):
    import matplotlib.pyplot as plt

    S = d["s"]
    n = d["n_samples"]
    ess = np.exp(-d["D2"])
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    # region where the one-shot estimator has fewer than 100 effective samples out of n
    bad = ess * n < 100
    if bad.any():
        s0 = S[np.argmax(bad)]
        ax.axvspan(s0, S[-1], color=PALETTE["light"], alpha=0.45, lw=0, zorder=0)
        ax.text(s0 + 0.03, 2.5e-4, f"fewer than 100 effective\nsamples out of $10^{{{int(np.log10(n))}}}$",
                fontsize=7, color=PALETTE["base3"], va="bottom")
    ax.semilogy(S, ess, "-", color=PALETTE["base1"], lw=1.8,
                label=r"one-shot reweighting, $e^{-D_2(\pi_1|\pi_0)}$")
    ax.semilogy(S, d["ess_empirical"], "o", color=PALETTE["base1"], ms=3.5, mfc="white",
                label=rf"one-shot, empirical estimate ($10^{{{int(np.log10(n))}}}$ samples)")
    ax.semilogy(S, np.exp(-d["kl_marg"]), ":", color=PALETTE["base3"], lw=1.2,
                label=r"upper bound $e^{-\max(\mathrm{KL}(\mu_1|\mu_0), \mathrm{KL}(\nu_1|\nu_0))}$")
    for col, N in zip([PALETTE["ours2"], PALETTE["ours"]], d["Ns"]):
        ax.semilogy(S, d[f"step_ess_{N}"], "-", color=col, lw=1.8, label=rf"tilting flow, worst step, $N={N}$")
    ax.axvline(1.0, color=PALETTE["base3"], lw=0.8, ls="--", zorder=0)
    ax.set_xlabel(r"transfer magnitude $s$, with $\mu_1^{(s)} \propto \mu_0^{1-s}\mu_1^{s}$")
    ax.set_ylabel("effective sample size fraction")
    ax.set_ylim(1e-4, 1.6)
    ax.set_xlim(S[0], S[-1])
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, columnspacing=1.0)
    fig.tight_layout()
    save_fig(fig, out, "fig_e1_oneshot")
    plt.close(fig)


# ---------------------------------------------------------------------------
# stability
# ---------------------------------------------------------------------------

def _smooth_field(x: np.ndarray, rng, n_modes: int = 4) -> np.ndarray:
    f = sum(rng.normal() / (k + 1) * np.cos(np.pi * (k + 1) * x + rng.uniform(0, 2 * np.pi))
            for k in range(n_modes))
    return f / (f.max() - f.min())


def compute_stability(prob: GridProblem, eps_list=(0.4, 0.2, 0.1), n_pert: int = 60, eps_sweep=None,
                      n_pert_sweep: int = 25, seed: int = 1) -> dict:
    """Perturb the target marginals and compare the transferred plans (rows of `points`:
    d_H(mu,mu') + d_H(nu,nu'), d_H(pi, pi'), TV(mu,mu') + TV(nu,nu'), TV(pi, pi'))."""
    rng = np.random.default_rng(seed)
    eps_sweep = np.geomspace(2.0, 0.07, 14) if eps_sweep is None else np.asarray(eps_sweep)
    mu, nu = prob.mu1, prob.nu1

    def run(eps, n):
        pi0 = prob.reference_plan(eps)
        kappa = cross_difference(np.log(pi0) - np.log(prob.mu0)[:, None] - np.log(prob.nu0)[None, :])
        log0 = np.log(pi0)
        base = project(log0, mu, nu)[0]
        pts = []
        for _ in range(n):
            r = 10 ** rng.uniform(-3, 0)
            mu2 = mu * np.exp(r * _smooth_field(prob.x, rng)); mu2 /= mu2.sum()
            nu2 = nu * np.exp(r * _smooth_field(prob.x, rng)); nu2 /= nu2.sum()
            P2 = project(log0, mu2, nu2)[0]
            pts.append((hilbert(mu, mu2) + hilbert(nu, nu2), hilbert(base, P2),
                        tv(mu, mu2) + tv(nu, nu2), tv(base, P2)))
        return kappa, np.array(pts)

    out = dict(eps_list=np.array(eps_list), eps_sweep=eps_sweep)
    kap = []
    for i, eps in enumerate(eps_list):
        k, pts = run(eps, n_pert)
        kap.append(k)
        out[f"points_{i}"] = pts
    out["kappa_list"] = np.array(kap)
    sweep = []
    for eps in eps_sweep:
        k, pts = run(eps, n_pert_sweep)
        sweep.append((k, (pts[:, 1] / pts[:, 0]).max(), (pts[:, 3] / pts[:, 2]).max()))
    out["sweep"] = np.array(sweep)              # columns: kappa, Lipschitz d_H, Lipschitz TV
    return out


def plot_stability(d: dict, out: str):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))
    ax = axes[0]
    cols = [PALETTE["base2"], PALETTE["base1"], PALETTE["ours"]]
    xs = np.geomspace(1e-3, 3, 50)
    for i, (col, eps, kappa) in enumerate(zip(cols, d["eps_list"], d["kappa_list"])):
        pts = d[f"points_{i}"]
        tau = np.tanh(kappa / 4)
        ax.loglog(pts[:, 0], pts[:, 1], "o", color=col, ms=3, alpha=0.8,
                  label=rf"$\kappa = {kappa:.1f}$ ($\varepsilon = {eps:g}$)")
        ax.loglog(xs, xs / (1 - tau), "-", color=col, lw=1, alpha=0.9)
    ax.loglog(xs, xs / 2, ":", color=PALETTE["truth"], lw=1, label=r"lower bound, slope $\frac{1}{2}$")
    ax.set_xlabel(r"$d_H(\mu, \mu') + d_H(\nu, \nu')$")
    ax.set_ylabel(r"$d_H(\pi^c_{\mu,\nu}, \pi^c_{\mu',\nu'})$")
    ax.set_title(r"(a) lines: bound $\frac{1}{1-\tau}$, $\tau = \tanh(\kappa/4)$")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_ylim(5e-4, 3e2)

    ax = axes[1]
    sw = d["sweep"]
    K = sw[:, 0]
    ax.semilogy(K, 1 / (1 - np.tanh(K / 4)), "-", color=PALETTE["truth"], lw=1.5,
                label=r"bound $1/(1 - \tanh(\kappa/4))$")
    ax.semilogy(K, sw[:, 1], "o-", color=PALETTE["ours"], ms=3.5, label=r"observed, $d_H$")
    ax.semilogy(K, sw[:, 2], "s-", color=PALETTE["base1"], ms=3, label=r"observed, $\mathrm{TV}$")
    ax.set_xlabel(r"cross-difference $\kappa$ of the reference plan")
    ax.set_ylabel("Lipschitz constant of the transfer map")
    ax.set_title("(b) worst observed ratio vs the bound")
    ax.legend(fontsize=7)
    fig.tight_layout(w_pad=1.5)
    save_fig(fig, out, "fig_e1_stability")
    plt.close(fig)


STUDIES = {
    "overview": (compute_overview, plot_overview),
    "path": (compute_path, plot_path),
    "convergence": (compute_convergence, plot_convergence),
    "oneshot": (compute_oneshot, plot_oneshot),
    "stability": (compute_stability, plot_stability),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures/e1")
    ap.add_argument("--n", type=int, default=150, help="grid size")
    ap.add_argument("--eps", type=float, default=0.02, help="entropic regularization of the reference plan")
    ap.add_argument("--studies", nargs="*", default=list(STUDIES))
    ap.add_argument("--plot-only", action="store_true", help="re-plot from <out>/data without recomputing")
    args = ap.parse_args()

    setup_style()
    prob = GridProblem(n=args.n, eps=args.eps)
    summary = {}
    for name in args.studies:
        compute, plot = STUDIES[name]
        t0 = time.time()
        if args.plot_only:
            d = load_data(args.out, f"e1_{name}")
        else:
            d = compute(prob)
            save_data(args.out, f"e1_{name}", **d)
        plot(d, args.out)
        print(f"[e1] {name:12s} done in {time.time() - t0:6.1f}s")
        if name == "overview":
            summary = {k: float(d[k]) for k in ("cost_elimination_tv", "cost_elimination_dH", "tv_ours",
                                                 "dH_ours", "tv_guess", "tv_reference", "kappa")}
            print(f"[e1] cost elimination: TV(projection of pi_0, EOT plan of the hidden cost) = "
                  f"{summary['cost_elimination_tv']:.2e}")
            print(f"[e1] TV to target: tilting flow {summary['tv_ours']:.4f}, quadratic guess "
                  f"{summary['tv_guess']:.4f}, reference plan {summary['tv_reference']:.4f}")
    if summary:
        with open(os.path.join(args.out, "e1_summary.json"), "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
