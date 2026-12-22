#!/bin/bash
# ペア表現を足して、研究単位 leave-one-out で評価する。
#
#   qsub -q t2-mig   flow/scripts/pair_eval.sh
#   qsub -q t2-share flow/scripts/pair_eval.sh    # 空いている方に出してよい
#
# 済んだ条件は飛ばすので、2 つ出しても衝突しない。
#
# 基準線 (flow/results/2026-12-21_target):
#   success   に 3201 次元  0.802 (SD 0.131)
#   monomeric に 3201 次元  0.668 (SD 0.137)
#PBS -l select=1:ngpus=1
#PBS -l walltime=00:40:00
#PBS -N desp_pair_eval
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd /home/a958995/DeSP
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
R=flow/results/2026-12-22_pair
T=tomita3201_s0det
PM=ef2pair_mean_pair_s0det
PB=ef2pair_band_pair_s0det
PS=ef2pae_sum_pair_s0det

run () {
  if [ -f "$R/$1/metrics.json" ]; then echo "[$1] 済み。飛ばす"; return 0; fi
  echo "=== [$1] ${*:2} ==="
  singularity exec "$SIF" "$PY" -I scripts/16_eval_target.py --out "$R/$1" "${@:2}"
  echo
}

date
# P1 まずこれ。pair は single が持っていない情報を持っているか
run 70_pairmean_only      --features "$PM"     --target success
# P0 床は動くか
run 71_3201_pairmean      --features "$T,$PM"  --target success
# P3 仮説の本番。凝集そのものに効くか (基準 0.668)
run 72_mono_3201_pairmean --features "$T,$PM"  --target monomeric
# P2 帯に分けると出るか
run 73_3201_pairband      --features "$T,$PB"  --target success
# P4 ただで取れた PAE / PDE の要約に値打ちはあるか
run 74_3201_paesum        --features "$T,$PS"  --target success
run 75_mono_3201_paesum   --features "$T,$PS"  --target monomeric
run 76_paesum_only        --features "$PS"     --target success
date; echo ALLDONE
