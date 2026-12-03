"""Thin wrapper around the repository trainer (dualwcfm) for the generative experiments E2-E4.

A run takes a reference coupling pi_0 (a function returning n pairs), two new marginals (functions
returning n samples), and returns the final coupling dataset together with statistics recorded
after every outer iteration t_k = k / iterations of the tilting flow.

Methods (all use the corrected pipeline of the last merge: noise source, relative gradient
penalty, marginals sampled through the learned bridges):

    tilting     the tilting flow (weighted CFM)                       = variant "fixed"
    notilt      same pipeline, flow re-trained without the weights   = variant "fixed_notilt"
    particles   pairs transported along the marginal bridges only    = variant "particles"

Budgets: "smoke" (seconds, only checks that the code runs), "quick" (minutes on a GPU, about
5-15 minutes per run on a laptop CPU in dimension 2-3), "full" (the paper).

advance_steps is the number of ODE steps used to regenerate the coupling from the conditional flow
at every outer iteration. With 20 Euler steps (the value of exp_gaussian_eot.py) each regeneration
narrows the conditional laws by 5-10%, and the loss compounds over the iterations (the plan loses its
entropy). The budgets below use 50 steps of Heun's method (100 network evaluations), which removes this
error (see diag_cfm_refit.py and the identity test in the README); pass ode_solver="euler" in
`overrides` for the repository's integrator.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from paper_experiments import common  # noqa: F401  (puts src/ on the path when dualwcfm is not installed)

BUDGETS: Dict[str, dict] = {
    "smoke": dict(dataset_size=2_000, marginal_epochs=40, pretrain_epochs=40, dual_epochs=5, cfm_epochs=5,
                  advance_steps=10, iterations=3, batch_size=256),
    "quick": dict(dataset_size=20_000, marginal_epochs=1_500, pretrain_epochs=3_000, dual_epochs=150,
                  cfm_epochs=300, advance_steps=50, iterations=20, batch_size=1024),
    "full": dict(dataset_size=200_000, marginal_epochs=4_000, pretrain_epochs=8_000, dual_epochs=150,
                 cfm_epochs=600, advance_steps=50, iterations=50, batch_size=4096),
}

# Same settings as the variants "fixed", "fixed_notilt" and "particles" of
# dualwcfm.experiments.exp_gaussian_eot (copied here because importing dualwcfm.experiments
# pulls in torchvision through the image experiments).
_BASE_METHOD = dict(sigma=0.01, sigma2=0.01, loss="weighted", l2_reg=0.0, lip_reg=1e-2, mean_reg=0.0,
                    use_noisy_field=False, lr_cosine_decay=False, lr_min_factor=0.5,
                    lip_reg_relative=True, use_bridge_marginals=True)
DEFAULT_SOLVER = "heun"

METHODS = {
    "tilting": dict(particle_ratio=0.0),
    "notilt": dict(particle_ratio=0.0, disable_tilt=True),
    "particles": dict(particle_ratio=1.0),
}

# colours and labels shared by the figures of E2-E4
STYLE = {
    "truth": dict(label="exact transfer", color="#282C38"),
    "tilting": dict(label="tilting flow", color="#CD4164"),
    "notilt": dict(label="no tilt (ablation)", color="#744CC0"),
    "particles": dict(label="particles along bridges", color="#00A898"),
    "quadratic": dict(label="EOT, quadratic cost", color="#3468DE"),
    "copula": dict(label="same correlation", color="#D98C1F"),
    "old_map": dict(label="reference map reused", color="#606C7C"),
    "independent": dict(label="independent", color="#A0A8B8"),
}


def iteration_times(budget: str, overrides: Optional[dict] = None) -> np.ndarray:
    """Times t_k = k / iterations at which the recorder is called (k = 0 after pretraining)."""
    n = (overrides or {}).get("iterations", BUDGETS[budget]["iterations"])
    return np.arange(n + 1) / n


def parse_overrides(items: Optional[List[str]]) -> dict:
    """["iterations=10", "lip_reg=1e-3", "use_bridge_marginals=false"] -> dict with parsed values."""
    out = {}
    for item in items or []:
        key, value = item.split("=", 1)
        low = value.lower()
        if low in ("true", "false"):
            out[key] = low == "true"
        else:
            try:
                out[key] = int(value)
            except ValueError:
                try:
                    out[key] = float(value)
                except ValueError:
                    out[key] = value
    return out


class _Recorder:
    """Implements the visualiser hooks called by Trainer / methods; records user statistics."""

    def __init__(self, callback: Optional[Callable], n_eval: int):
        self.callback = callback
        self.n_eval = n_eval
        self.rows: List[Dict[str, float]] = []

    def _record(self, iteration: int, trainer) -> None:
        t = (iteration + 1) / trainer.config.iterations if iteration >= 0 else 0.0
        row = {"iteration": iteration + 1, "t": t}
        if self.callback is not None:
            x, y = trainer.current_coupling.coupling_sample(min(self.n_eval, trainer.current_coupling.size))
            s = trainer.scale
            row.update(self.callback(t, x.cpu().double().numpy() * s, y.cpu().double().numpy() * s))
        self.rows.append(row)

    def analyse(self, iteration, trainer):
        self._record(iteration, trainer)
        return {"W1_mu": 0.0, "W2_mu": 0.0, "W1_nu": 0.0, "W2_nu": 0.0}

    def at_flow_pretrain_end(self, trainer, ctx):
        self._record(-1, trainer)

    def at_flow_matching_start(self, iteration, trainer, ctx):
        return {}

    def transport_cost(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        if name.startswith("at_") or name in ("display", "during_pretrain"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)


def make_flow_matching(solver: str = "euler"):
    """ConditionalFlowMatching of the repository, optionally with Heun's method for the coupling flow.

    Heun's method (explicit trapezoid, 2 evaluations per step) is used only where the trainer integrates
    the conditional coupling flow (evolve with extend=True); the bridges keep the repository's Euler steps.
    """
    import torch
    from dualwcfm.flow_matching import ConditionalFlowMatching

    if solver == "euler":
        return ConditionalFlowMatching()
    if solver != "heun":
        raise ValueError(f"unknown ode_solver {solver!r}")

    class HeunFlowMatching(ConditionalFlowMatching):
        def evolve(self, x_init, model, num_steps=100, sigma=0.0, extend=True, start_index=0, start_time=0.0,
                   verbose=False, condition=None, noise_source=True):
            if not extend or condition is not None or start_index or x_init.dim() != 2:
                return super().evolve(x_init, model, num_steps, sigma, extend, start_index, start_time, verbose,
                                      condition, noise_source)
            d, n, dt = x_init.shape[1], x_init.shape[0], 1.0 / num_steps
            with torch.no_grad():
                z = self.source(x_init) if noise_source else x_init
                for i in range(num_steps):
                    t0 = torch.full((n, 1), start_time + i * dt, device=x_init.device)
                    v1 = model(t0, torch.cat([z, x_init], 1))[:, :d]
                    v2 = model(t0 + dt, torch.cat([z + dt * v1, x_init], 1))[:, :d]
                    z = z + 0.5 * dt * (v1 + v2)
            return torch.cat([z, x_init], 1)

    return HeunFlowMatching()


def run_method(
    method: str,
    reference_pairs: Callable[[int], tuple],
    new_source: Callable[[int], np.ndarray],
    new_target: Callable[[int], np.ndarray],
    dim: int,
    budget: str = "quick",
    source_std: float = 1.0,
    scale_factor: float = -1.0,
    hidden_size: int = 64,
    num_layers: int = 2,
    learning_rate: float = 1e-3,
    callback: Optional[Callable[[float, np.ndarray, np.ndarray], dict]] = None,
    n_eval: int = 5_000,
    seed: int = 0,
    verbose: bool = False,
    overrides: Optional[dict] = None,
) -> dict:
    """Run one method of the repository and return {"x", "y", "rows", "seconds", "trainer"}.

    reference_pairs(n) -> (x, y) numpy arrays of shape (n, dim): samples of pi_0.
    new_source(n), new_target(n) -> numpy arrays of shape (n, dim): samples of mu_1 and nu_1.
    callback(t, x, y) -> dict of statistics of the current coupling (original coordinates).
    source_std is in original coordinates (it is divided by the normalisation scale).
    overrides: fields of TrainingConfig, MixtureConfig or FeedForwardConfig to change, for instance
    {"iterations": 10, "cfm_epochs": 1000, "advance_steps": 100, "hidden_size": 128, "lip_reg": 1e-3},
    and two settings of this wrapper:
      "ode_solver": "heun" (default) or "euler" for the regeneration of the coupling;
      "standardize": True to train in coordinates where every coordinate of X (resp. Y) is centred and
          scaled by its mean and standard deviation over the reference and new marginals (instead of the
          single global scale of the trainer). A product of affine maps sends separable tilts to separable
          tilts, so the exact transfer is unchanged; source_std is converted to the new units by the
          geometric mean of the standard deviations. Note that the learned bridges are then the OT bridges
          of the standardized marginals, so intermediate times differ from the displacement interpolation
          in the original coordinates (the endpoints do not).
    """
    import torch

    from dualwcfm.config import FeedForwardConfig, TrainingConfig
    from dualwcfm.distributions.coupling import FunctionalCouplingDistribution, MarginalDistribution
    from dualwcfm.methods.mixture import MixtureConfig, MixtureMethod
    from dualwcfm.mlp import torch_wrapper
    from dualwcfm.strategy import BidirectionalStrategy
    from dualwcfm.trainer import Trainer

    logging.getLogger("dualwcfm").setLevel(logging.INFO if verbose else logging.WARNING)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def as_t(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32)

    overrides = dict(overrides or {})
    solver = overrides.pop("ode_solver", DEFAULT_SOLVER)
    affine = None
    if overrides.pop("standardize", False):
        affine = _standardization(reference_pairs, new_source, new_target)
        (mx, sx), (my, sy) = affine
        source_std = source_std / float(np.exp(np.log(np.concatenate([sx, sy])).mean()))
        reference_pairs = _affine_pairs(reference_pairs, affine)
        new_source = _affine_marginal(new_source, mx, sx)
        new_target = _affine_marginal(new_target, my, sy)
        if callback is not None:
            user_callback = callback

            def callback(t, x, y):
                return user_callback(t, x * sx + mx, y * sy + my)

    reference = FunctionalCouplingDistribution(lambda n: tuple(as_t(a) for a in reference_pairs(n)))
    src = MarginalDistribution(lambda n: as_t(new_source(n)))
    tgt = MarginalDistribution(lambda n: as_t(new_target(n)))

    import dataclasses

    method_kw = dict(**_BASE_METHOD, **METHODS[method], source_std=source_std)
    train_kw = dict(device=device, scale_factor=scale_factor, save_final_models=False, **BUDGETS[budget])
    model_kw = dict(dimension=dim, hidden_size=hidden_size, num_layers=num_layers,
                    flow_learning_rate=learning_rate, nu_learning_rate=learning_rate,
                    mu_learning_rate=learning_rate, dual_learning_rate=learning_rate, dual_l2_reg=0.0)
    for key, value in overrides.items():
        for cls, kw in ((TrainingConfig, train_kw), (MixtureConfig, method_kw), (FeedForwardConfig, model_kw)):
            if key in {f.name for f in dataclasses.fields(cls)}:
                kw[key] = value
                break
        else:
            raise ValueError(f"unknown setting {key!r}")
    method_cfg = MixtureConfig(**method_kw)
    train_cfg = TrainingConfig(**train_kw)
    model_cfg = FeedForwardConfig(**model_kw)
    recorder = _Recorder(callback, n_eval)
    trainer = Trainer(
        initial_coupling=reference,
        new_source=src,
        new_target=tgt,
        flow_matching=make_flow_matching(solver),
        strategy=BidirectionalStrategy(torch_wrapper, model_cfg),
        visualizer=recorder,
        config=train_cfg,
        method=MixtureMethod(method_cfg),
        device=device,
    )
    trainer.paper_affine = affine
    t0 = time.time()
    trainer.train(retrain=True, save=None)
    x, y = trainer.current_coupling.dataset
    s = trainer.scale
    x, y = x.cpu().double().numpy() * s, y.cpu().double().numpy() * s
    if affine is not None:
        (mx, sx), (my, sy) = affine
        x, y = x * sx + mx, y * sy + my
    return dict(x=x, y=y, rows=recorder.rows, seconds=time.time() - t0, trainer=trainer)


def _standardization(reference_pairs, new_source, new_target, n: int = 20_000):
    """Per-coordinate (mean, std) of X and of Y, pooled over the reference and the new marginals."""
    rx, ry = reference_pairs(n)
    X = np.concatenate([np.asarray(rx), np.asarray(new_source(n))])
    Y = np.concatenate([np.asarray(ry), np.asarray(new_target(n))])
    return (X.mean(0), X.std(0) + 1e-12), (Y.mean(0), Y.std(0) + 1e-12)


def _affine_pairs(reference_pairs, affine):
    (mx, sx), (my, sy) = affine

    def sample(n):
        x, y = reference_pairs(n)
        return (np.asarray(x) - mx) / sx, (np.asarray(y) - my) / sy

    return sample


def _affine_marginal(sampler, m, s):
    return lambda n: (np.asarray(sampler(n)) - m) / s


def conditional_samples(trainer, x: np.ndarray, n_per: int, steps: Optional[int] = None) -> np.ndarray:
    """Samples of the learned conditional law Y | X = x from the forward coupling flow.

    Returns an array of shape (len(x), n_per, dim) in original coordinates.
    """
    import torch

    s = trainer.scale
    device = trainer.device
    model = trainer.strategy.get_flow(0, device)[0]
    model.eval()
    x = np.atleast_2d(x)
    affine = getattr(trainer, "paper_affine", None)
    if affine is not None:
        x = (x - affine[0][0]) / affine[0][1]
    xin = torch.as_tensor(np.repeat(x, n_per, axis=0) / s, dtype=torch.float32, device=device)
    steps = steps or max(trainer.config.advance_steps, 50)
    out = trainer.flow_matching.evolve(xin, model, num_steps=steps, extend=True)[:, : x.shape[1]]
    y = out.cpu().double().numpy().reshape(len(x), n_per, x.shape[1]) * s
    return y * affine[1][1] + affine[1][0] if affine is not None else y


def rows_to_arrays(rows: List[Dict[str, float]]) -> Dict[str, np.ndarray]:
    """List of per-iteration dicts -> dict of arrays (missing values are NaN)."""
    keys = sorted({k for r in rows for k in r})
    return {k: np.array([r.get(k, math.nan) for r in rows], dtype=float) for k in keys}
