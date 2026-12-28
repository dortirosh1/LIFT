#!/bin/bash
# Every model of Figure 2, seeds 0-2, then the figure. One GPU; runs one model at a time.
#
#   bash s5/run_paper.sh [results dir]          (default: s5/results)
#   SEEDS=0 bash s5/run_paper.sh out            one seed, e.g. to run the seeds on separate GPUs
#
# Finished models are skipped, so the script can be restarted.
set -euo pipefail
S5=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$S5/results}
SEEDS=${SEEDS:-0 1 2}
PYTHON=${PYTHON:-python}
export PYTHONPATH="$S5/..${PYTHONPATH:+:$PYTHONPATH}"

run() {  # run <name> <examples per length beyond N=16> <train.py arguments>
  local out="$OUT/$1" n=$2
  shift 2
  [ -s "$out.json" ] || "$PYTHON" "$S5/train.py" --out "$out" "$@"
  [ -s "$out.long.json" ] || "$PYTHON" "$S5/eval.py" --model "$out.pt" --n "$n"
}

for s in $SEEDS; do
  run "transformer_s$s"    2000 --model transformer --seed "$s" --steps 5000
  run "transformer-x8_s$s" 2000 --model transformer --seed "$s" --steps 40000 --eval-every 6666
  run "lift-rnn_s$s"        400 --model lift-rnn    --seed "$s" --steps 40000 --eval-every 6666
  # Each LIFT model learns from the teacher of its own seed.
  for teacher in transformer-x8 lift-rnn; do
    run "lift_teacher-${teacher}_s$s" 2000 --model lift --seed "$s" --steps 5000 \
      --own-states-frac 0.1 --teacher "$OUT/${teacher}_s$s.pt"
  done
done

"$PYTHON" "$S5/plot.py" --results "$OUT"
