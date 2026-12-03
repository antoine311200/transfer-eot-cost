# Experiments of the paper

Four experiments, from exact to learned. Each script computes its results, saves the raw data to
`<out>/data/*.npz`, then draws its figures (`.pdf` and `.png`) in `<out>/`. With `--plot-only`, a script
redraws every figure from the saved data without computing anything, so figures can be restyled
without rerunning a single model.

| | Script | What it shows | Needs |
|---|---|---|---|
| E1 | `e1_grid.py` | exact tilting flow on a grid: cost elimination, first-order convergence, sampler-error trade-off, one-shot reweighting vs the flow, stability bound | numpy, CPU, 3 min |
| E2 | `e2_hidden_cost.py` | 2D transfer with a hidden "swirl" cost: pairings, conditional laws, error along the flow | trainer, GPU advised |
| E3 | `e3_gaussian.py` | Gaussian plans in dimension 2 to 32 with a closed-form exact transfer, "same correlation" baseline | trainer, GPU advised |
| E4 | `e4_color.py` | colour transfer with a hidden hue-shift cost | trainer, GPU advised |

All commands are run from the repository root. The scripts add `src/` to the path, so `dualwcfm` does
not need to be installed. Extra dependencies: `pip install POT tqdm scikit-image scikit-learn scipy`.
E2–E4 import only `dualwcfm.{config, trainer, strategy, methods, distributions, flow_matching, mlp}`
(not `dualwcfm.experiments`, which pulls in torchvision).

## E1: exact flow on a grid (CPU)

```bash
python -m paper_experiments.e1_grid --out figures/e1                 # all five studies, about 3 min
python -m paper_experiments.e1_grid --out figures/e1 --plot-only     # redraw from figures/e1/data
python -m paper_experiments.e1_grid --out figures/e1 --studies convergence --n 200 --eps 0.01
```

Figures: `fig_e1_overview`, `fig_e1_path`, `fig_e1_convergence`, `fig_e1_oneshot`, `fig_e1_stability`.
`figures/e1/e1_summary.json` holds the headline numbers (cost elimination to machine precision, TV of the
flow, of the quadratic-cost guess and of the reference plan to the target).

## E2–E4: the learned tilting flow (repository trainer)

Every trainer run uses the corrected pipeline of the last merge (noise source, relative gradient
penalty, marginals through the learned bridges). Three methods share it:

| `--methods` | Trainer variant | Meaning |
|---|---|---|
| `tilting` | `fixed` | the tilting flow |
| `notilt` | `fixed_notilt` | same loop, flow re-trained without the weights (ablation) |
| `particles` | `particles` | pairs moved along the marginal bridges only |

Budgets (`--budget`), defined in `generative.py`:

| Budget | Dataset | Outer iterations | Steps per iteration (dual / CFM) | ODE steps to regenerate | Use |
|---|---|---|---|---|---|
| `smoke` | 2k | 3 | 5 / 5 | 10 Heun | checks that the code runs (results are meaningless) |
| `quick` | 20k | 20 | 150 / 300 | 50 Heun | first look; about 5 min per run on 2 CPU cores in 2D |
| `full` | 200k | 50 | 150 / 600 | 50 Heun | the paper |

The ODE solver used to regenerate the coupling (`advance_steps`, `ode_solver`) matters more than the
training budget. With 20 Euler steps (the value in `exp_gaussian_eot.py`) every regeneration narrows the
conditional laws by 5–10%, and over 10–20 iterations the plan loses most of its entropy (the latent cost
`K` blows up), with or without the tilt. Training the flow 5 times longer does not change this; a finer
or better integrator does. On the Gaussian transfer in d = 2 (quick budget, 20 iterations), the relative
W2 error to the exact plan is 0.48 with 20 Euler steps, 0.16 with 100, 0.12 with 300, and 0.11 with
50 Heun steps (the same cost as 100 Euler steps; 150 Heun steps give the same 0.11). The scripts therefore
use 50 Heun steps by default; `--set ode_solver=euler advance_steps=20` reproduces the repository setting.

Methods are saved in separate files, so they can run in parallel (one process per method or GPU),
into the same `--out` folder. The problem and the exact transfer are computed once, by the first process,
and reused. Figures are redrawn after every run, so partial results can be inspected.

```bash
# E2: hidden swirl cost in 2D
python -m paper_experiments.e2_hidden_cost --budget full --out figures/e2                       # 3 methods in turn
python -m paper_experiments.e2_hidden_cost --budget full --methods tilting --out figures/e2     # or one per GPU
python -m paper_experiments.e2_hidden_cost --out figures/e2 --plot-only --gallery tilting particles quadratic

# E3: Gaussian plans, closed-form truth
python -m paper_experiments.e3_gaussian --budget full --dims 2 5 10 32 --out figures/e3
python -m paper_experiments.e3_gaussian --budget full --dims 32 --methods tilting --out figures/e3
python -m paper_experiments.e3_gaussian --out figures/e3 --plot-only

# E4: colour transfer
python -m paper_experiments.e4_color --budget full --out figures/e4
python -m paper_experiments.e4_color --out figures/e4 --plot-only --gallery tilting particles
```

Figures:

- E2: `fig_e2_couplings` (pairings and conditional laws of three query points), `fig_e2_metrics` (energy
  distance to the exact plan, error on `E[Y | X = x]`, energy distance to the exact `pi_t` along the flow).
- E3: `fig_e3_correlations` (cross-correlation blocks `corr(x_i, y_j)`), `fig_e3_path` (W2 to the exact
  `pi_t` and latent-cost error `|K_t - K| / |K|` along the flow), `fig_e3_dimension` (final errors vs `d`).
- E4: `fig_e4_color` (reference pair, new pair, recolourings with their Delta E to the exact recolouring).

## Data files

`load_data(out, name)` in `common.py` returns a dict of arrays (scalars as Python numbers):

```python
from paper_experiments.common import load_data
d = load_data("figures/e3", "e3_d10_tilting")
d["path_t"], d["path_w2_rel"], d["path_latent_err"]   # errors after each outer iteration
d["cov"], d["mean"], d["x"], d["y"]                   # final moments and 5000 pairs
```

| File | Content |
|---|---|
| `e1_<study>.npz` | everything plotted by the study (plans, errors per N, ESS curves, perturbation clouds) |
| `e2_problem.npz` | palettes of atoms, exact plans, reference pairs, exact and quadratic pairs, conditional samples, metrics |
| `e2_path_n<N>.npz` | samples of the exact `pi_t` at the `N + 1` iteration times (cache shared by the methods) |
| `e2_<method>.npz` | final pairs, conditional samples at the three queries, metrics, `path_*` along the flow |
| `e3_d<d>_problem.npz` | `S0`, `S1` (exact transfer), `K`, closed-form baselines and their errors |
| `e3_d<d>_<method>.npz` | final mean and covariance, 5000 pairs, `final_*` errors, `path_*` along the flow |
| `e4_problem.npz` | the four images, palettes, reference pairs, exact / quadratic / reused-map recolourings |
| `e4_<method>.npz` | recoloured image, 20000 colour pairs, Delta E |

## Overriding trainer settings

Every field of `TrainingConfig`, `MixtureConfig` and `FeedForwardConfig` can be changed from the command
line with `--set`, on top of the budget:

```bash
python -m paper_experiments.e3_gaussian --dims 2 --budget quick --set iterations=10 cfm_epochs=1500 advance_steps=100
python -m paper_experiments.e2_hidden_cost --budget full --set hidden_size=128 lip_reg=1e-3 --out figures/e2_wide
```

`ode_solver` is `heun` (default: Heun's method, two network evaluations per step) or `euler` (the
repository's integrator). It only changes how the coupling flow is integrated when the coupling is
regenerated; the repository code is not modified (the solver is a subclass of `ConditionalFlowMatching`
in `generative.py`).

Use a different `--out` folder for each setting, since files are named by method only.

## Diagnostic: the identity transfer

With `--vol 1 --shift 0`, E3 asks the trainer to transfer a Gaussian plan to its own marginals, so the
exact flow is constant (`pi_t = pi_0`). Any drift is then caused by the loop itself (refitting the
flows and regenerating the coupling at every iteration), not by the tilt:

```bash
python -m paper_experiments.e3_gaussian --dims 2 --vol 1 --shift 0 --methods notilt --set iterations=10 --out figures/e3_identity
```

`fig_e3_path` (c) shows the conditional variances of the coupling relative to the exact ones after each
iteration; a value below 1 means the generated conditionals are too narrow (the plan loses entropy and the
latent cost in (b) grows). Measured in d = 2 with 10 iterations, Var(Y | X) / exact after the last one:
0.35 with `advance_steps=20`, 0.31 with `advance_steps=20 cfm_epochs=1500`, 0.89 with `advance_steps=100`.

`diag_cfm_refit.py` isolates the regeneration step (no duals, no bridges): it fits the conditional flow
on pairs of a Gaussian plan, regenerates `y | x`, and repeats.

```bash
python -m paper_experiments.diag_cfm_refit --out figures/diag     # about 2 min on CPU
```

## Tuning the learned runs

The convergence theorem with sampler errors (E1, `fig_e1_convergence` (c)) applies directly to the
trainer: every outer iteration refits the conditional flow and the duals, and their error `eta` enters
once per iteration, so the final error behaves like `delta + eta / delta`. More iterations help only
while the per-iteration fit error is small; when the path error in `fig_e2_metrics` (c) or
`fig_e3_path` grows linearly from `t = 0`, increase the CFM and dual epochs per iteration (or the network
width) before increasing `iterations`.

## Errors of the Gaussian plans: plan = marginals + coupling

`e3_gaussian` reports the relative W2 error of the plan and its two parts: the error on the marginals,
and the error on the coupling, i.e. the W2 error of the KL projection of the plan onto the exact new
marginals (a separable tilt, which keeps the cross block `K` of the precision matrix). Read them together:
`pi_0` itself has no coupling error (its projection is exactly `pi_1`), only a large marginal error. The
closed-form baselines are given the exact marginals, so their error is a coupling error only. The table of
the paper is printed at the end of every run and with `--plot-only`.

## Number of steps (`e3_steps.py`) and low-density transfer (`e5_low_density.py`)

```bash
# final error against N (each N in <out>/N<N>/): the learned counterpart of fig_e1_convergence (c)
python -m paper_experiments.e3_steps --dim 5 --steps 5 10 20 40 --budget quick --out figures/e3_steps

# the E3 regime change scaled by s: tilting flow, one step (N = 1), and one-shot reweighting with the
# EXACT weights dpi_1/dpi_0 (closed form for Gaussians), against D_2(pi_1 | pi_0)
python -m paper_experiments.e5_low_density --dim 2 --scales 0.25 0.5 0.75 1 --budget quick --out figures/e5
```

Quick budget, d = 2: the one-shot reweighting with exact weights has a relative W2 error of 0.03, 0.19,
0.61 and 1.36 for s = 0.25, 0.5, 0.75, 1 (D_2 = 2.3, 9.5, 21.6, 36.9; n = 20000 pairs), the tilting
flow 0.03, 0.06, 0.08, 0.11 (one step, N = 1: 0.07, 0.17, 0.29, 0.56). In d = 5 the exact one-shot weights
have infinite variance from s = 0.25 on; their error is 0.07, 0.31, 0.72 for s = 0.25, 0.5, 1, against 0.06,
0.07, 0.25 for the tilting flow.

## Sampler settings

`--set standardize=true` trains in per-coordinate standardized units (X and Y separately; a product of
affine maps sends tilts to tilts, so the exact transfer is unchanged). Quick budget, E3 d = 5, N = 20:

| setting | plan | marginals | coupling |
|---|---|---|---|
| default | 0.254 | 0.251 | 0.022 |
| `source_std=0.25` | 0.306 | 0.298 | 0.050 |
| `standardize=true` | 0.212 | 0.203 | 0.072 |
| `hidden_size=128` | 0.327 | 0.321 | 0.029 |
| `iterations=2` | 0.680 | 0.673 | 0.018 |
| `iterations=5` | 0.464 | 0.451 | 0.020 |
| `iterations=10` | 0.446 | 0.438 | 0.027 |
| `iterations=40` | 0.146 | 0.128 | 0.080 |

With a fixed budget per step, the marginal error decreases with N and the coupling error (accumulated
re-training errors) increases: the two terms of the robustness theorem. At the quick budget the optimum is
at N >= 40, so the full-budget sweep (stage 2 of run_gpu.sh) uses N = 10, 20, 50, 100.

The marginal generated by the conditional model at the last step carries most of the error (its variance
lags behind the path: too small when the marginal expands, too large when it contracts), with or without
the tilt.

## Full budget on a GPU: `run_gpu.sh`

```bash
pip install torch numpy scipy matplotlib scikit-learn scikit-image POT tqdm   # CUDA build of torch
bash paper_experiments/run_gpu.sh 0        # smoke test (about 2 minutes)
bash paper_experiments/run_gpu.sh          # stages 1, 2, 3, 5, then 4 (figures and tables)
bash paper_experiments/run_gpu.sh 1 4      # only the main experiments, if time is short
MAXJ=4 OUT=figures/gpu2 SAMPLER="standardize=true" bash paper_experiments/run_gpu.sh 1 4
```

Stages: 1 main experiments (E2, E3 for d = 2, 5, 10, 32, E4), 2 number of steps (E3, d = 5, N = 10, 20,
50, 100), 3 low-density sweep (E5, d = 2 and 5), 5 sampler ablation (E3, d = 5), 4 figures and tables.
Several processes share the GPU (`MAXJ`, default 3). Progress: `figures/gpu/logs/_status.txt`.
