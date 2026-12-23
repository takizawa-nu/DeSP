#!/bin/bash
# 二次構造の種類 (H / E / L) で残基を 3 群に分けた特徴量を評価する。
#
#   qsub -q t2-share flow/scripts/ss_eval.sh
#
# 済んだ条件は飛ばすので、2 つ出しても衝突しない。
# 12-23 の分位点では t2-mig が 40 分で 2 条件しか終わらず walltime で落ちたので、
# この系統は t2-share (36 コア) に出す。
#
# なぜこの分け方なのか:
#   分位点の測定 (12-23) で、AUROC を決めているのは「どの残基を選ぶか」ではなく
#   「何残基を平均するか」だと分かった (10 残基で約 0.69、79 残基で 0.790、99 で 0.793)。
#   二次構造の 3 群は残基数の中央値が H 43 / E 26 / L 22 で、どれも雑音が効く
#   10 残基の域より大きい。しかも群どうしは離れている (H と E の余弦 0.828、
#   中央割りの 0.944 より小さく、10/90 の裾の 0.797 に近い)。
#   「離れていて、かつ大きい」群が作れたのはこれが初めてになる。
#
# 基準線:
#   ESM C 残基平均 単独 (2,560)        0.793 (SD 0.100)
#   3,201 次元                         0.802 (SD 0.131)
#   信頼度の中央で 2 群 (5,761)        0.800 (SD 0.122)
#   pLDDT 10/90 の 3 群 + 構造 (8,321) 0.776 (SD 0.101)
#
# 判定基準は走らせる前に決めてある:
#   (1) 平均が床 (SD 0.13 / sqrt(11) = 約 0.039) を超えること
#   (2) 少数側が 5 件以上ある研究の過半で改善していること
#PBS -l select=1:ngpus=1
#PBS -l walltime=01:00:00
#PBS -N desp_ss
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd /home/a958995/DeSP
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
R=flow/results/2026-12-24_ss
S=struct641_s0det

run () {
  if [ -f "$R/$1/metrics.json" ]; then echo "[$1] 済み。飛ばす"; return 0; fi
  echo "=== [$1] ${*:2} ==="
  singularity exec "$SIF" "$PY" -I scripts/16_eval_target.py --out "$R/$1" "${@:2}"
  echo
}

date
# 本命。群を 1 本ずつ単独で測る。どれも 2,560 次元で段階 A (0.793) と同じ土俵
run 100_ssH_only  --features esmc_ssH_s0det  --target success
run 101_ssE_only  --features esmc_ssE_s0det  --target success
run 102_ssL_only  --features esmc_ssL_s0det  --target success
# 連結版。3 群 + 構造 641 で 8,321 次元。分位点の 3 群版 (0.776) と同じ土俵
run 103_ss3_cat   --features "$S,esmc_ssH_s0det,esmc_ssE_s0det,esmc_ssL_s0det" \
                  --target success
# 対照。組成 (H/E/L の割合) だけで、ESM C を含まない 3 次元
run 104_ssfrac_only --features ssfrac_s0det --target success
# 組成を構造に足しただけの版 (644 次元)。群平均が要るのか組成で足りるのかを分ける
run 105_ssfrac_cat  --features "$S,ssfrac_s0det" --target success
# 凝集に対しても、いちばん見込みのある形で見る
run 106_ss3_mono  --features "$S,esmc_ssH_s0det,esmc_ssE_s0det,esmc_ssL_s0det" \
                  --target monomeric
date; echo ALLDONE
