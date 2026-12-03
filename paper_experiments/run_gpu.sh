#!/usr/bin/env bash
# Full-budget runs of the paper on one GPU. Run from anywhere; paths are relative to the repository root.
#
#   bash paper_experiments/run_gpu.sh 0          # smoke test (2 min): checks CUDA and the whole pipeline
#   bash paper_experiments/run_gpu.sh            # stages 1 to 5
#   bash paper_experiments/run_gpu.sh 2 4        # only some stages
#
# Stages (outputs under $OUT, default figures/gpu):
#   0  smoke test of every script                                  -> $OUT/smoke (results meaningless)
#   1  main experiments: E2, E3 (d = 2, 5, 10, 32), E4             -> $OUT/e2, $OUT/e3, $OUT/e4
#   2  number of steps N of the learned scheme (E3, d = 5)         -> $OUT/e3_steps
#   3  low-density sweep with the oracle one-shot (E5, d = 2, 5)   -> $OUT/e5
#   5  conditional sampler ablation (E3, d = 5): standardization, width 128, both -> $OUT/e3_sampler
#   4  redraw every figure from the saved data and print the tables (runs last)
#
# Stages are ordered by priority for the paper: if time is short, run "1 4" first, then "2 3 5 4".
#
# The networks are small, so several processes share the GPU: MAXJ at a time (default 3; lower it if the
# GPU runs out of memory, raise it if nvidia-smi shows a low utilisation).
# Progress: $OUT/logs/_status.txt (one line per job, with its exit code); logs: $OUT/logs/<job>.log.
# Every figure is redrawn after each run, so partial results can be inspected while the rest runs.
#
# Environment variables: PY (python executable, default python), MAXJ, OUT, SAMPLER (trainer settings
# added to every learned run, see below).
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
MAXJ=${MAXJ:-3}
OUT=${OUT:-figures/gpu}
# Settings of the conditional sampler chosen from the CPU runs (README, "Settings of the paper run").
# On the CPU (quick budget, d = 5) standardize=true lowered the plan error (0.254 -> 0.212) but raised the
# coupling error (0.022 -> 0.072) and source_std=0.25 was worse: the default keeps the paper settings and
# stage 5 measures the alternatives at the full budget.
SAMPLER=${SAMPLER:-""}
STAGES=${*:-1 2 3 5 4}

mkdir -p "$OUT/logs"
STATUS="$OUT/logs/_status.txt"
export MPLBACKEND=Agg

"$PY" -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok, \
torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)" \
  || { echo "CUDA is not available to torch: install a CUDA build of torch (see README)"; exit 1; }

job() {   # job <name> <python module and arguments...>: runs in the background, MAXJ at a time
  local name=$1; shift
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do sleep 5; done
  ( s=$(date +%s); echo "$(date +%T) START $name" >> "$STATUS"
    "$PY" -m "$@" > "$OUT/logs/$name.log" 2>&1; rc=$?
    echo "$(date +%T) END   $name rc=$rc $(( $(date +%s) - s ))s" >> "$STATUS" ) &
  sleep 2
}
wait_file() { while [ ! -f "$1" ]; do sleep 10; done; sleep 10; }
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
set_args() { [ -n "$SAMPLER" ] && echo "--set $SAMPLER $*" || { [ $# -gt 0 ] && echo "--set $*"; }; }

if has_stage 0; then
  S="$OUT/smoke"
  "$PY" -m paper_experiments.e3_gaussian --budget smoke --dims 2 --methods tilting $(set_args) --out "$S/e3" || exit 1
  "$PY" -m paper_experiments.e3_steps --budget smoke --dim 2 --steps 2 3 $(set_args) --out "$S/e3_steps" || exit 1
  "$PY" -m paper_experiments.e5_low_density --budget smoke --dim 2 --scales 0.5 --oracle-seeds 2 \
      --n-oracle 2000 $(set_args) --out "$S/e5" || exit 1
  echo "smoke test passed ($S)"
fi

if has_stage 1; then
  # E2 and E4: the first method computes the exact plans, the others reuse them
  job e2_tilting paper_experiments.e2_hidden_cost --budget full --methods tilting $(set_args) --out "$OUT/e2"
  job e4_tilting paper_experiments.e4_color --budget full --methods tilting $(set_args) --out "$OUT/e4"
  # E3: one process per dimension (the exact transfer is computed per dimension)
  job e3_d32 paper_experiments.e3_gaussian --budget full --dims 32 $(set_args) --out "$OUT/e3"
  job e3_d10 paper_experiments.e3_gaussian --budget full --dims 10 $(set_args) --out "$OUT/e3"
  job e3_d5  paper_experiments.e3_gaussian --budget full --dims 5 $(set_args) --out "$OUT/e3"
  job e3_d2  paper_experiments.e3_gaussian --budget full --dims 2 $(set_args) --out "$OUT/e3"
  wait_file "$OUT/e2/data/e2_path_n50.npz"
  job e2_notilt    paper_experiments.e2_hidden_cost --budget full --methods notilt $(set_args) --out "$OUT/e2"
  job e2_particles paper_experiments.e2_hidden_cost --budget full --methods particles $(set_args) --out "$OUT/e2"
  wait_file "$OUT/e4/data/e4_problem.npz"
  job e4_notilt    paper_experiments.e4_color --budget full --methods notilt $(set_args) --out "$OUT/e4"
  job e4_particles paper_experiments.e4_color --budget full --methods particles $(set_args) --out "$OUT/e4"
fi

if has_stage 2; then
  # N = 50 is the full budget, i.e. the E3 run of stage 1 (copied in stage 4)
  for N in 100 20 10; do
    job "steps_N$N" paper_experiments.e3_steps --budget full --dim 5 --steps "$N" $(set_args) --out "$OUT/e3_steps"
  done
fi

if has_stage 3; then
  for d in 5 2; do
    # s = 1 is exactly E3: only the one-step method is run, the tilting flow is copied from stage 1
    job "e5_d${d}_s1.0" paper_experiments.e5_low_density --budget full --dim "$d" --scales 1.0 --methods onestep \
        $(set_args) --out "$OUT/e5"
    for s in 0.75 0.5 0.25; do
      job "e5_d${d}_s$s" paper_experiments.e5_low_density --budget full --dim "$d" --scales "$s" $(set_args) \
          --out "$OUT/e5"
    done
  done
fi

if has_stage 5; then
  job sampler_std  paper_experiments.e3_gaussian --budget full --dims 5 --methods tilting \
      $(set_args standardize=true) --out "$OUT/e3_sampler/standardize"
  job sampler_w128 paper_experiments.e3_gaussian --budget full --dims 5 --methods tilting \
      $(set_args hidden_size=128) --out "$OUT/e3_sampler/width128"
  job sampler_both paper_experiments.e3_gaussian --budget full --dims 5 --methods tilting \
      $(set_args standardize=true hidden_size=128) --out "$OUT/e3_sampler/both"
fi

wait

if has_stage 4; then
  if [ -f "$OUT/e3/data/e3_d5_tilting.npz" ] && [ ! -d "$OUT/e3_steps/N50" ] && [ -d "$OUT/e3_steps" ]; then
    mkdir -p "$OUT/e3_steps/N50/data"
    cp "$OUT/e3/data/e3_d5_problem.npz" "$OUT/e3/data/e3_d5_tilting.npz" "$OUT/e3_steps/N50/data/"
  fi
  for d in 2 5; do
    if [ -f "$OUT/e3/data/e3_d${d}_tilting.npz" ] && [ ! -f "$OUT/e5/s1.00/tilting/data/e3_d${d}_tilting.npz" ]; then
      mkdir -p "$OUT/e5/s1.00/tilting/data" && cp "$OUT/e3/data/e3_d${d}_tilting.npz" "$OUT/e5/s1.00/tilting/data/"
    fi
  done
  "$PY" -m paper_experiments.e2_hidden_cost --plot-only --gallery tilting notilt quadratic --out "$OUT/e2"
  "$PY" -m paper_experiments.e3_gaussian --plot-only --out "$OUT/e3"
  "$PY" -m paper_experiments.e4_color --plot-only --gallery tilting particles --out "$OUT/e4"
  [ -d "$OUT/e3_steps" ] && "$PY" -m paper_experiments.e3_steps --plot-only --dim 5 --out "$OUT/e3_steps"
  for d in 2 5; do
    [ -d "$OUT/e5" ] && "$PY" -m paper_experiments.e5_low_density --plot-only --dim "$d" --out "$OUT/e5"
  done
  for v in standardize width128 both; do
    [ -d "$OUT/e3_sampler/$v" ] && echo "== sampler: $v" && "$PY" -m paper_experiments.e3_gaussian --plot-only \
        --out "$OUT/e3_sampler/$v"
  done
fi
echo "done: $STATUS"
