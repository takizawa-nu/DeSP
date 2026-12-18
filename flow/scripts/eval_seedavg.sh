#!/bin/bash
# 種 3 本の構造由来 641 次元を平均した 3,201 次元で評価する。
#   qsub flow/scripts/eval_seedavg.sh
#PBS -q t2-mig
#PBS -l select=1:ngpus=1
#PBS -l walltime=01:00:00
#PBS -N desp_seedavg
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd "${PBS_O_WORKDIR:-/home/a958995/DeSP}"
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
R=flow/results/2026-12-18_flow-baseline
run() { singularity exec "$SIF" "$PY" -I "$@"; }
run scripts/06_build_3201.py --struct-tag s0det,s1det,s2det --out-tag seed012avg --plddt-scale 100 || exit 1
run scripts/03_eval_features.py --features tomita3201_seed012avg --out $R/05_tomita3201_seed012avg
date; echo DONE
