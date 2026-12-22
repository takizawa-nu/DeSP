#!/bin/bash
# 信頼度で残基を 2 群に分けた特徴量と、論文 6 指標の追加を評価する。
#
#   qsub -q t2-mig   flow/scripts/masked_eval.sh
#   qsub -q t2-share flow/scripts/masked_eval.sh
#
# 済んだ条件は飛ばすので、2 つ出しても衝突しない。
#
# 基準線 (flow/results/2026-12-21_target):
#   success   に 3201 次元  0.802 (SD 0.131)
#   monomeric に 3201 次元  0.668 (SD 0.137)
#
# 判定基準は走らせる前に決めてある:
#   (1) 平均が床 (SD 0.13 / sqrt(11) = 約 0.039) を超えること
#   (2) 少数側が 5 件以上ある研究の過半で改善していること
#PBS -l select=1:ngpus=1
#PBS -l walltime=00:40:00
#PBS -N desp_masked
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd /home/a958995/DeSP
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
R=flow/results/2026-12-22_masked
T=tomita3201_s0det

run () {
  if [ -f "$R/$1/metrics.json" ]; then echo "[$1] 済み。飛ばす"; return 0; fi
  echo "=== [$1] ${*:2} ==="
  singularity exec "$SIF" "$PY" -I scripts/16_eval_target.py --out "$R/$1" "${@:2}"
  echo
}

date
# 記録の穴。論文 6 指標は 3,201 次元の中に入っていない
run 80_paper6_added  --features "$T,paper6"            --target success
# 本命。信頼度の順位の中央で残基を 2 群に分け、ESM C を群ごとに平均する
run 81_mask_plddt    --features maskmean_plddt_s0det   --target success
run 82_mask_pae      --features maskmean_pae_s0det     --target success
run 83_mask_pde      --features maskmean_pde_s0det     --target success
# 元の仮説が狙っていた的 (凝集) に対しても見る
run 84_mono_plddt    --features maskmean_plddt_s0det   --target monomeric
date; echo ALLDONE
