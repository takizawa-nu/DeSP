#!/bin/bash
# PLM_Sol の確率 1 次元を、単独で、また 3,201 次元に足して測る。
#
#   qsub -q t2-mig flow/scripts/plmsol_eval.sh
#
# 済んだ条件は飛ばすので、順に出す分には衝突しない (同時に 2 つは出さない)。
# 12-23 は t2-share が 111 件待ちだったので t2-mig に出した。
# 4 コアしかないぶん walltime を 6 時間取ってある。
#
# 何を分けて見るのか:
#   単独 (1 次元) は「PLM_Sol という道具が、デノボ設計の可溶性をそもそも
#   見分けられるのか」を測る。足した版は「手元の 3,201 次元が持っていない
#   材料を PLM_Sol が持っているか」を測る。前者が 0.5 近辺なら後者も動かない。
#
# 基準線:
#   soluble    3,201 次元        0.611 (SD 0.097、7 研究)
#   soluble    ESM C 残基平均     (未測定)
#   success    3,201 次元        0.802 (SD 0.131、11 研究)
#   success    ESM C 残基平均     0.793 (SD 0.100)
#   monomeric  3,201 次元        0.668 (SD 0.137)
#
# 判定基準は走らせる前に決めてある:
#   (1) 平均が床 (SD 0.13 / sqrt(11) = 約 0.039) を超えること
#       soluble は 7 研究なので床は SD/sqrt(7)。SD 0.097 なら約 0.037
#   (2) 少数側が 5 件以上ある研究の過半で改善していること
#PBS -l select=1:ngpus=1
#PBS -l walltime=06:00:00
#PBS -N desp_plmsol_eval
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd "${PBS_O_WORKDIR:-/home/a958995/DeSP}"
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
R=flow/results/2026-12-23_plmsol
S=tomita3201_s0det
P=plmsol_s0det

run () {
  if [ -f "$R/$1/metrics.json" ]; then echo "[$1] 済み。飛ばす"; return 0; fi
  echo "=== [$1] ${*:2} ==="
  singularity exec "$SIF" "$PY" -I scripts/16_eval_target.py --out "$R/$1" "${@:2}"
  echo
}

date
# 道具そのものの力。1 次元だけ
run 200_plmsol_only_sol   --features "$P" --target soluble
run 201_plmsol_only_succ  --features "$P" --target success
run 202_plmsol_only_mono  --features "$P" --target monomeric

# 上乗せ。3,201 次元に 1 列足して 3,202 次元
run 210_cat_sol   --features "$S,$P" --target soluble
run 211_cat_succ  --features "$S,$P" --target success
run 212_cat_mono  --features "$S,$P" --target monomeric

# ESM C の残基平均だけに足した版 (2,561 次元)。構造の材料を抜いた土俵
run 220_esmc_cat_sol  --features "esmc_6b,$P" --target soluble
run 221_esmc_cat_succ --features "esmc_6b,$P" --target success

# 比べる相手。soluble での 3,201 次元を、この走りの中でも取り直しておく
run 230_base_sol --features "$S" --target soluble
# ESM C 残基平均 単独での soluble。220 と比べる相手として要る (これまで未測定だった)
run 231_esmc_base_sol  --features esmc_6b --target soluble
run 232_esmc_base_succ --features esmc_6b --target success

# 汚染を抜いた版。
# PLM_Sol の学習分割 (train + validation) に同一率 90% 以上・被覆 70% 以上で
# 当たった 20 本を、評価からも学習からも外して測り直す。
# 20 本は 20 本とも成功で 20 本とも可溶、当たった相手は 20 件とも A-1 (可溶) だった。
D=$R/contaminated_train90.txt
run 240_plmsol_only_sol_clean  --features "$P"    --target soluble --drop-names "$D"
run 241_plmsol_only_succ_clean --features "$P"    --target success --drop-names "$D"
run 242_cat_sol_clean          --features "$S,$P" --target soluble --drop-names "$D"
run 243_cat_succ_clean         --features "$S,$P" --target success --drop-names "$D"
run 244_base_sol_clean         --features "$S"    --target soluble --drop-names "$D"
run 245_base_succ_clean        --features "$S"    --target success --drop-names "$D"
date; echo ALLDONE2

# 連結が効かない理由を詰めるための追加。
# 3,201 次元と ESM C 残基平均について、設計ごとの出番外の点数を残す。
# これと PLM_Sol の確率を混ぜたときにどうなるかを、別に (plmsol_blend.py で) 測る。
run 250_base_sol_scores  --features "$S"       --target soluble --save-scores
run 251_base_succ_scores --features "$S"       --target success --save-scores
run 252_esmc_sol_scores  --features esmc_6b    --target soluble --save-scores
run 253_esmc_succ_scores --features esmc_6b    --target success --save-scores
date; echo ALLDONE3
