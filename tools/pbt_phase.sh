#!/usr/bin/env bash
# One phase of simple population-based training: one variant per CPU set, spread over the GPUs.
# usage: tools/pbt_phase.sh <phase-name> <steps> <envs-per-run> [resume.zip] [extra train.py args...]
# Machine layout (environment, defaults fit a 1-GPU box with 6 physical cores / 12 threads for training):
#   PBT_CPUSETS  semicolon-separated taskset CPU lists, one per variant ("0-2,8-10;3-5,11-13")
#                old 4-GPU, 36-thread box: "0-2,18-20;3-5,21-23;6-8,24-26;9-11,27-29"
#   PBT_VARIANTS which variants to run, by index into the list below ("1 3")
#   PBT_GPUS     number of GPUs; variant k runs on GPU k % PBT_GPUS (default: nvidia-smi count)
# Set UV_NO_SYNC so uv keeps a locally installed torch (e.g. a cu128 build for older drivers).
set -euo pipefail
cd "$(dirname "$0")/.."
phase=$1; steps=$2; nenv=$3; resume=${4:-}; shift $(( $# < 4 ? $# : 4 ))
res=(); [ -n "$resume" ] && res=(--resume "$resume")

# Spans the phase-1/2 winners (batch 1024/ent 0.01 and batch 3072/ent 0.005).
# gamma 0.97 + ent 0.02 came last twice and was dropped.
# Phases 4-8 plateaued at lr 5e-5 (training win-rate flat over 8M steps), so b and d
# now also explore the learning rate. From phase 11 they also reward aggression: the phase 9
# model turtled (47% crouch + sweep) and lost to zoning, so b and d count damage taken half,
# d also had a distance penalty in phases 11-12; it lost both times and was dropped. Variant args come last and override the phase defaults.
# Phase 13 entropy was still 2.5-3.4 nats (max 4.2): the sampled policy was close to random,
# so from phase 14 b and d use a much smaller entropy bonus.
# Phases 44-53 flattened at ~80% deterministic: from phase 54 d tests a longer horizon
# (gamma 0.98, about 3 s at frame-skip 4 instead of 1.3 s) at b's learning rate.
# It jumped to 83.7% (b 78.3%), so from phase 55 b uses gamma 0.98 and d tries 0.99 (about 7 s).
# d (0.99) won phases 56 and 57 (best ladder so far, 20/48 clears), so from phase 58 b uses 0.99
# and d tries 0.995.
# Phases 54-63 plateaued at about 84% det. with ladder clears 13-22/48, so from phase 64 runs are
# 16M steps and d doubles its learning rate (1e-4 -> 3e-5) to test whether the plateau is lr-limited.
# d at lr 1e-4 lost phase 64 (83% vs b 85%), so from phase 65 d goes the other way: lr 3e-5 and
# batch 8192 for lower-noise updates.
# Batch 8192 (16.5 GB) left too little of the 24 GB for the second run: one of the two died with
# CUDA out of memory in every phase from 65 to 69. Batch 6144 still peaked at 24.0 GB, so from the
# restarted phase 69 d is back at 4096 and keeps lr 3e-5.
variants=(
  "--seed 11 --batch-size 1024 --ent-coef 0.01   --gamma 0.95"
  "--seed 12 --n-steps 2048 --batch-size 4096 --n-epochs 3 --ent-coef 0.002  --gamma 0.99 --lr 5e-5 --lr-end 2e-5 --damage-taken-weight 0.5"
  "--seed 13 --batch-size 3072 --ent-coef 0.005  --gamma 0.95"
  "--seed 14 --n-steps 2048 --batch-size 4096 --n-epochs 4 --ent-coef 0.002  --gamma 0.995 --lr 3e-5 --lr-end 1.5e-5 --damage-taken-weight 0.5"
)
names=(a b c d)
IFS=';' read -r -a cpusets <<< "${PBT_CPUSETS:-0-2,8-10;3-5,11-13}"
read -r -a pick <<< "${PBT_VARIANTS:-1 3}"
ngpu=${PBT_GPUS:-$(nvidia-smi -L | wc -l)}
for k in "${!cpusets[@]}"; do
  v=${pick[$k]}; g=$((k % ngpu))
  name="${phase}${names[$v]}"
  UV_NO_SYNC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$g PYTHONUNBUFFERED=1 nohup taskset -c "${cpusets[$k]}" uv run train.py \
    --states states/ --color --device cuda --n-envs "$nenv" --n-steps 1024 \
    --total-steps "$steps" --run-name "$name" "${res[@]}" "$@" ${variants[$v]} \
    > "runs/${name}.log" 2>&1 &
  echo "started $name on GPU $g, cpus ${cpusets[$k]} (pid $!)"
done
