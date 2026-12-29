#!/bin/bash
# Chunked PTMCMC run as in the paper: CHUNK iterations per chain at a time (--resume), convergence summary after every
# chunk, stop at the first "converged: True" (or at MAXIT). Scheduler-independent; call it from a batch job.
#   IN=<validx input npz> OUT=<output dir> [NP=64] [CHUNK=50000] [MAXIT=700000] [MPIRUN="mpirun -np 64"] \
#       bash bayesian/run_ptmcmc_chunked.sh [extra ptmcmc_validx.py options]
# Rerunning with the same OUT continues where the last run stopped.
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
IN=${IN:?set IN}; OUT=${OUT:?set OUT}; NP=${NP:-64}; CHUNK=${CHUNK:-50000}; MAXIT=${MAXIT:-700000}; THIN=10
MPIRUN=${MPIRUN:-"mpirun -np $NP"}
mkdir -p "$OUT/interim"
done_it=0
[[ -f "$OUT/rep0/chain_1.0.txt" ]] && done_it=$(( ($(wc -l < "$OUT/rep0/chain_1.0.txt") - 1) * THIN ))
target=$(( (done_it / CHUNK + 1) * CHUNK ))
echo "ranks $NP | chunk $CHUNK | max $MAXIT | already $done_it | out $OUT | start $(date)"
while (( target <= MAXIT )); do
    ARGS="--input $IN --out-dir $OUT --niter $target --thin $THIN"
    [[ -f "$OUT/rep0/chain_1.0.txt" ]] && ARGS="$ARGS --resume"
    echo "[$(date +%H:%M:%S)] chunk -> $target it/chain"
    $MPIRUN python -u "$REPO/bayesian/ptmcmc_validx.py" $ARGS "$@" >> "$OUT/run.log" 2>&1 || { echo "mpirun failed (see $OUT/run.log)"; exit 1; }
    snap=$(printf "%s/interim/it%04dk" "$OUT" $(( target / 1000 ))); mkdir -p "$snap"; cp "$OUT/summary.txt" "$snap/"
    grep -E "iterations/chain|\[(PASS|FAIL)\]|converged:" "$OUT/summary.txt"
    if grep -q "=> converged: True" "$OUT/summary.txt"; then echo "CONVERGED at $target it/chain"; exit 0; fi
    target=$(( target + CHUNK ))
done
echo "not converged by MAXIT=$MAXIT; rerun with a larger MAXIT to continue"; exit 2
