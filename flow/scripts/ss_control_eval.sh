#!/bin/bash
# 二次構造の群と「同じ残基数」を無作為に選んだ対照を評価する。
#
#   qsub -q t2-mig -l walltime=03:00:00 flow/scripts/ss_control_eval.sh
#
# 12-24 の本番 (ss_eval.sh) で、群の成績が群の大きさと逆の順になった:
#   ループ   22 残基  0.774
#   ストランド 26 残基  0.727
#   らせん   43 残基  0.718
# 大きさで説明が付くなら、らせん群がいちばん良いはず。そうなっていない。
#
# ただし「残基数が同じでも種類で違う」と言うには、同じ残基数を無作為に選んだ
# ときの成績が要る。設計ごとに本数をちょうど一致させた対照を当てる。
# ループは種が 2 つあるので、ばらつきの幅も見える。
#PBS -l select=1:ngpus=1
#PBS -l walltime=01:00:00
#PBS -N desp_ss_ctrl
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd /home/a958995/DeSP
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
R=flow/results/2026-12-23_ss

run () {
  if [ -f "$R/$1/metrics.json" ]; then echo "[$1] 済み。飛ばす"; return 0; fi
  echo "=== [$1] ${*:2} ==="
  singularity exec "$SIF" "$PY" -I scripts/16_eval_target.py --out "$R/$1" "${@:2}"
  echo
}

date
run 110_rndL0 --features esmc_rndL0_s0det --target success
run 111_rndL1 --features esmc_rndL1_s0det --target success
run 112_rndH0 --features esmc_rndH0_s0det --target success
run 113_rndE0 --features esmc_rndE0_s0det --target success
# 条件 105 (構造 641 + 組成 3 = 644 次元) を読むのに要る基準線。まだ無かった
run 114_struct641_only --features struct641_s0det --target success
# 無作為の種を 8 本に増やす。22 残基では種ごとの開きが 0.057 あり床より大きいので、
# 1 回の引きでは本物のループ群 (0.774) と区別が付かない
run 120_rndL2 --features esmc_rndL2_s0det --target success
run 121_rndL3 --features esmc_rndL3_s0det --target success
run 122_rndL4 --features esmc_rndL4_s0det --target success
run 123_rndL5 --features esmc_rndL5_s0det --target success
run 124_rndL6 --features esmc_rndL6_s0det --target success
run 125_rndL7 --features esmc_rndL7_s0det --target success
# らせんとストランドも種を 4 本にする。1 本では同じ精度で言えない
run 130_rndH1 --features esmc_rndH1_s0det --target success
run 131_rndH2 --features esmc_rndH2_s0det --target success
run 132_rndH3 --features esmc_rndH3_s0det --target success
run 133_rndE1 --features esmc_rndE1_s0det --target success
run 134_rndE2 --features esmc_rndE2_s0det --target success
run 135_rndE3 --features esmc_rndE3_s0det --target success
date; echo ALLDONE
