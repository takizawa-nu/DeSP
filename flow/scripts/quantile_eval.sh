#!/bin/bash
# pLDDT の分位点で残基を群に分けた特徴量を評価する。
#
#   qsub -q t2-mig   flow/scripts/quantile_eval.sh
#   qsub -q t2-share flow/scripts/quantile_eval.sh
#
# 済んだ条件は飛ばすので、2 つ出しても衝突しない。
#
# 狙いは「群を単独で測る」ことにある。2,560 次元なので
# 段階 A (ESM C 残基平均単独 = 0.793) と真正面から比べられる。
# 連結版だけだと、上がらなかったときに情報が無いのか次元が多すぎたのかを
# 切り分けられない。
#
# 基準線:
#   ESM C 残基平均 単独 (2,560)        0.793 (SD 0.100)
#   3,201 次元                         0.802 (SD 0.131)
#   信頼度の中央で 2 群 (5,761)        0.800 (SD 0.122)
#
# 判定基準は走らせる前に決めてある:
#   (1) 平均が床 (SD 0.13 / sqrt(11) = 約 0.039) を超えること
#   (2) 少数側が 5 件以上ある研究の過半で改善していること
#PBS -l select=1:ngpus=1
#PBS -l walltime=00:40:00
#PBS -N desp_quantile
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd /home/a958995/DeSP
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
R=flow/results/2026-12-23_quantile
S=struct641_s0det

run () {
  if [ -f "$R/$1/metrics.json" ]; then echo "[$1] 済み。飛ばす"; return 0; fi
  echo "=== [$1] ${*:2} ==="
  singularity exec "$SIF" "$PY" -I scripts/16_eval_target.py --out "$R/$1" "${@:2}"
  echo
}

date
# 本命。群を 1 本ずつ単独で測る。どれも 2,560 次元で、段階 A と同じ土俵
run 90_lo10_only   --features esmc_p10lo_s0det   --target success
run 91_mid80_only  --features esmc_p10mid_s0det  --target success
run 92_hi10_only   --features esmc_p10hi_s0det   --target success
# 群の大きさを L によらず 10 残基に固定した版。長さの筋を切り分ける
run 93_n10lo_only  --features esmc_n10lo_s0det   --target success
# 連結版。3 群 + 構造 641 で 8,321 次元
run 94_pct3_cat    --features "$S,esmc_p10lo_s0det,esmc_p10mid_s0det,esmc_p10hi_s0det" \
                   --target success
# 固定残基数の連結版。5,761 次元なので信頼度マスク (0.800) と同じ土俵
run 95_n10_cat     --features "$S,esmc_n10lo_s0det,esmc_n10rest_s0det" \
                   --target success
# 元の仮説が狙っていた的 (凝集) に対しても、いちばん見込みのある形で見る
run 96_mono_pct3   --features "$S,esmc_p10lo_s0det,esmc_p10mid_s0det,esmc_p10hi_s0det" \
                   --target monomeric
date; echo ALLDONE
