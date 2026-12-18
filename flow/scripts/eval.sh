#!/bin/bash
# Flow で評価を回す。論文の再現 → 段階 A → 段階 B (種 0/1/2)。
#   qsub flow/scripts/eval.sh
#PBS -q t2-mig
#PBS -l select=1:ngpus=1
#PBS -l walltime=04:00:00
#PBS -N desp_eval
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd "${PBS_O_WORKDIR:-/home/a958995/DeSP}"
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
R=flow/results/2026-12-18_flow-baseline
run() { singularity exec "$SIF" "$PY" -I "$@"; }

echo "################ 1. 論文の再現 (同梱 6 指標) ################"
run scripts/01_reproduce_paper.py --out $R/01_paper

echo; echo "################ 2. 段階 A: ESM C 6B 単独 (2,560) ################"
run scripts/03_eval_features.py --features esmc_6b --out $R/02_esmc6b

echo; echo "################ 3. 段階 B: 3,201 次元 (種ごと) ################"
for t in s0det s1det s2det; do
  echo "--- 種 ${t} ---"
  run scripts/06_build_3201.py --struct-tag $t --out-tag $t --plddt-scale 100 || exit 1
  run scripts/03_eval_features.py --features tomita3201_$t --out $R/03_tomita3201_$t || exit 1
done

echo; echo "################ 4. 参考: 6 指標 + 3,201 ################"
run scripts/03_eval_features.py --features paper6 --out $R/04_paper6_only
date; echo DONE
