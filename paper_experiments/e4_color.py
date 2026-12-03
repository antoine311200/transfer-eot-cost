"""E4 - Colour transfer with a hidden colour-grading cost.

Colours are points of [0, 1]^3. The reference plan pi_0 couples the palette of image A with the
palette of image B through the EOT plan, at temperature eps, of the hidden cost

    c(x, y) = |M x - y|^2,      M = rotation by `hue` degrees about the grey axis (a hue shift),

i.e. a colourist who prefers to send each colour to a hue-shifted one. The algorithm sees only pairs
of colours drawn from pi_0 and the palettes of a new pair of images (C, D). The exact transfer is
the EOT plan of the same cost between the palettes of C and D (Sinkhorn on palette samples), and each
method recolours C by its conditional mean x -> E[Y | X = x].

Methods: tilting flow, notilt, particles (repository trainer); classical colour transfer (EOT with
the quadratic cost, same eps); the reference map x -> E_{pi_0}[Y | X = x] reused on C.
Metric: mean CIE76 colour difference (Delta E in Lab) to the exact recolouring.

Data:
    <out>/data/e4_problem.npz            images, palettes, exact and baseline recolourings
    <out>/data/e4_<method>.npz           recolouring of C, 20000 colour pairs, Delta E

Figure:
    fig_e4_color      reference pair, new pair, and recolourings of C

Usage:
    python -m paper_experiments.e4_color --budget quick --out figures/e4
    python -m paper_experiments.e4_color --out figures/e4 --plot-only
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np

from paper_experiments.common import (
    conditional_weights, knn_conditional_mean, load_data, save_data, save_fig, setup_style, sinkhorn_potentials,
)
from paper_experiments.generative import STYLE, parse_overrides, run_method

TRAINER_METHODS = ("tilting", "notilt", "particles")


def hue_rotation(deg: float) -> np.ndarray:
    """Rotation of R^3 by `deg` degrees about the grey axis (1, 1, 1)."""
    a = np.deg2rad(deg)
    u = np.ones(3) / np.sqrt(3)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def load_image(name: str, width: int) -> np.ndarray:
    import skimage.data
    from skimage.transform import resize

    im = getattr(skimage.data, name)()[..., :3] / 255.0
    h = int(round(im.shape[0] * width / im.shape[1]))
    return np.clip(resize(im, (h, width), anti_aliasing=True), 0, 1)


def delta_e(I1: np.ndarray, I2: np.ndarray) -> float:
    from skimage.color import rgb2lab

    return float(np.sqrt(((rgb2lab(np.clip(I1, 0, 1)) - rgb2lab(np.clip(I2, 0, 1))) ** 2).sum(-1)).mean())


@dataclass
class ColorProblem:
    A: str = "chelsea"
    B: str = "immunohistochemistry"
    C: str = "coffee"
    D: str = "astronaut"
    hue: float = -120.0
    eps: float = 0.01
    n_atoms: int = 2000
    width: int = 160
    jitter: float = 0.004
    seed: int = 0

    def __post_init__(self):
        self.M = hue_rotation(self.hue)

    def cost(self, X, Y):
        return (((X @ self.M.T)[:, None, :] - Y[None, :, :]) ** 2).sum(-1)

    @staticmethod
    def quadratic(X, Y):
        return ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)


def _palette(img, n, rng):
    P = img.reshape(-1, 3)
    return P[rng.choice(len(P), n, replace=len(P) < n)]


def _recolor_exact(img, Y, g, cost, eps, chunk=4000):
    X = img.reshape(-1, 3)
    out = np.concatenate([conditional_weights(cost(X[i:i + chunk], Y), g, eps) @ Y for i in range(0, len(X), chunk)])
    return out.reshape(img.shape)


def compute_problem(prob: ColorProblem, out: str, n_pairs: int = 200_000):
    rng = np.random.default_rng(prob.seed)
    imgs = {k: load_image(getattr(prob, k), prob.width) for k in "ABCD"}
    XA, YB = _palette(imgs["A"], prob.n_atoms, rng), _palette(imgs["B"], prob.n_atoms, rng)
    XC, YD = _palette(imgs["C"], prob.n_atoms, rng), _palette(imgs["D"], prob.n_atoms, rng)
    a = np.full(prob.n_atoms, 1 / prob.n_atoms)
    _, g0, P0 = sinkhorn_potentials(prob.cost(XA, YB), prob.eps, a, a)
    _, g1, _ = sinkhorn_potentials(prob.cost(XC, YD), prob.eps, a, a)
    _, gq, _ = sinkhorn_potentials(prob.quadratic(XC, YD), prob.eps, a, a)
    exact = _recolor_exact(imgs["C"], YD, g1, prob.cost, prob.eps)
    quad = _recolor_exact(imgs["C"], YD, gq, prob.quadratic, prob.eps)
    # pairs of pi_0, and the reference map reused on C (estimated from the pairs, as the methods are)
    flat = P0.ravel() / P0.sum()
    i, j = np.unravel_index(rng.choice(flat.size, size=n_pairs, p=flat), P0.shape)
    ref_x = XA[i] + prob.jitter * rng.normal(size=(n_pairs, 3))
    ref_y = YB[j] + prob.jitter * rng.normal(size=(n_pairs, 3))
    old = knn_conditional_mean(ref_x, ref_y, imgs["C"].reshape(-1, 3), k=30).reshape(imgs["C"].shape)
    data = dict(**{f"img_{k}": v for k, v in imgs.items()}, XC=XC, YD=YD, ref_x=ref_x, ref_y=ref_y,
                exact=exact, quadratic=quad, old_map=old, hue=prob.hue, eps=prob.eps,
                quadratic_dE=delta_e(quad, exact), old_map_dE=delta_e(old, exact))
    save_data(out, "e4_problem", **data)
    print(f"[e4] Delta E to the exact recolouring: quadratic cost {data['quadratic_dE']:.2f}, "
          f"reference map reused {data['old_map_dE']:.2f}")
    return data


def compute_method(prob: ColorProblem, method: str, budget: str, out: str, seed: int = 0, verbose=False,
                   overrides=None):
    P = load_data(out, "e4_problem")
    rng = np.random.default_rng(seed + 40)
    ref_x, ref_y = P["ref_x"], P["ref_y"]
    C, D = P["img_C"].reshape(-1, 3), P["img_D"].reshape(-1, 3)

    def reference_pairs(n):
        k = rng.integers(0, len(ref_x), n)
        return ref_x[k], ref_y[k]

    def pixels(img):
        return lambda n: img[rng.integers(0, len(img), n)] + prob.jitter * rng.normal(size=(n, 3))

    res = run_method(method, reference_pairs, pixels(C), pixels(D), dim=3, budget=budget, source_std=0.05,
                     scale_factor=1.0, seed=seed, verbose=verbose, overrides=overrides)
    x, y = res["x"], res["y"]
    recolored = knn_conditional_mean(x, y, C, k=30).reshape(P["img_C"].shape)
    dE = delta_e(recolored, P["exact"])
    data = dict(recolored=recolored, x=x[:20_000], y=y[:20_000], dE=dE, seconds=res["seconds"], budget=budget)
    save_data(out, f"e4_{method}", **data)
    print(f"[e4] {method:10s} Delta E to the exact recolouring {dE:.2f}  ({res['seconds']:.0f}s)")
    return data


def plot_color(out, gallery=("tilting",)):
    import matplotlib.pyplot as plt

    P = load_data(out, "e4_problem")
    top = [(P["img_A"], "reference: image A"), (P["img_B"], "reference: image B"),
           (P["img_C"], "new source C"), (P["img_D"], "new target palette D")]
    bottom = [(P["exact"], STYLE["truth"]["label"], None)]
    for m in gallery:
        f = os.path.join(out, "data", f"e4_{m}.npz")
        if os.path.exists(f):
            D = load_data(out, f"e4_{m}")
            bottom.append((D["recolored"], STYLE[m]["label"], D["dE"]))
    bottom += [(P["quadratic"], STYLE["quadratic"]["label"], P["quadratic_dE"]),
               (P["old_map"], STYLE["old_map"]["label"], P["old_map_dE"])]
    n = max(len(top), len(bottom))
    fig, axes = plt.subplots(2, n, figsize=(2.1 * n, 3.6))
    for r, row in enumerate([top, bottom]):
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(row):
                continue
            img, title = row[c][0], row[c][1]
            ax.imshow(np.clip(img, 0, 1), interpolation="lanczos")
            if r == 1 and row[c][2] is not None:
                title += "\n" + rf"$\Delta E = {row[c][2]:.1f}$"
            ax.set_title(title, fontsize=8.5)
    fig.tight_layout(h_pad=1.2)
    save_fig(fig, out, "fig_e4_color")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures/e4")
    ap.add_argument("--methods", nargs="*", default=list(TRAINER_METHODS), choices=TRAINER_METHODS)
    ap.add_argument("--budget", default="quick", choices=["smoke", "quick", "full"])
    ap.add_argument("--hue", type=float, default=-120.0)
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gallery", nargs="*", default=["tilting"], help="trainer methods shown in the figure")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override trainer settings, e.g. --set iterations=10 cfm_epochs=1000 advance_steps=100")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_style()
    overrides = parse_overrides(args.set)
    prob = ColorProblem(hue=args.hue, eps=args.eps, seed=args.seed)
    if not args.plot_only:
        f = os.path.join(args.out, "data", "e4_problem.npz")
        old = load_data(args.out, "e4_problem") if os.path.exists(f) else None
        if old is None or abs(old["hue"] - prob.hue) > 1e-12 or abs(old["eps"] - prob.eps) > 1e-12:
            compute_problem(prob, args.out)   # new problem: results of other methods in this folder are stale
        for m in args.methods:
            compute_method(prob, m, args.budget, args.out, seed=args.seed, verbose=args.verbose, overrides=overrides)
            plot_color(args.out, args.gallery)
    plot_color(args.out, args.gallery)
    print(f"[e4] figures in {args.out}")


if __name__ == "__main__":
    main()
