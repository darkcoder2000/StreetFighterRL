#!/usr/bin/env bash
# One phase of simple population-based training: 4 variants, one per GPU.
# usage: tools/pbt_phase.sh <phase-name> <steps> <envs-per-run> [resume.zip] [extra train.py args...]
# Set UV_NO_SYNC so uv keeps a locally installed torch (e.g. a cu128 build for older drivers).
set -euo pipefail
cd "$(dirname "$0")/.."
phase=$1; steps=$2; nenv=$3; resume=${4:-}; shift $(( $# < 4 ? $# : 4 ))
res=(); [ -n "$resume" ] && res=(--resume "$resume")

# Spans the phase-1/2 winners (batch 1024/ent 0.01 and batch 3072/ent 0.005).
# gamma 0.97 + ent 0.02 came last twice and was dropped.
variants=(
  "--seed 11 --batch-size 1024 --ent-coef 0.01   --gamma 0.95"
  "--seed 12 --batch-size 2048 --ent-coef 0.0075 --gamma 0.95"
  "--seed 13 --batch-size 3072 --ent-coef 0.005  --gamma 0.95"
  "--seed 14 --batch-size 4096 --ent-coef 0.005  --gamma 0.95"
)
names=(a b c d)
for g in 0 1 2 3; do
  name="${phase}${names[$g]}"
  # 24 logical cores: each run gets 3 physical cores + their hyperthread siblings
  cpus="$((3*g))-$((3*g+2)),$((18+3*g))-$((18+3*g+2))"
  UV_NO_SYNC=1 CUDA_VISIBLE_DEVICES=$g PYTHONUNBUFFERED=1 nohup taskset -c "$cpus" uv run train.py \
    --states states/ --color --device cuda --n-envs "$nenv" --n-steps 1024 \
    --total-steps "$steps" --run-name "$name" ${variants[$g]} "${res[@]}" "$@" \
    > "runs/${name}.log" 2>&1 &
  echo "started $name on GPU $g (pid $!)"
done
