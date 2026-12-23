#!/bin/bash
# 構造由来 641 次元のうち、ESM C 2,560 にどこまで足すのが効くかを切り分ける。
#
#   qsub -q t2-mig flow/scripts/structparts_eval.sh
#
# 済んだ条件は飛ばすので、2 つ出しても衝突しない。
# t2-share は 88 件待ちだったので t2-mig (待ち 0) に出す。次元は 3,201 以下なので
# 12-23 の分位点 (8,321 次元で walltime 超過) のようにはならないはずだが、
# 念のため walltime は 4 時間取る。
#
# なぜこれを測るのか:
#   これまでの最良は ESM C 2,560 に構造 641 を足した 3,201 次元 (0.802)。
#   ただし 641 を 4 ブロック (plddt 1 / mpnn_enc 128 / mpnn_dec 128 / ef2_single 384)
#   に分けたとき、どのブロックが効いているのかを測ったことが一度も無い。
#   「ESMFold2 由来だけ (plddt + single) で足りるのか」「ProteinMPNN 由来は要るのか」
#   が記録の穴として残っている。
#
# 何を比べるか:
#   4 ブロックの部分集合 16 通りすべてを ESM C に足す。列は 3,201 の行列から
#   そのまま切り出しているので (14_slice_blocks.py)、ビット単位で同じ値である。
#   plddt は元の hstack 順で esmc6b の前に来るので、その順序も保つ。
#   XGBoost は列の並びで分割の同点処理が変わりうるため、順序を揃えておく。
#
# 基準線:
#   ESM C 残基平均 単独 (2,560)   0.793 (SD 0.100)
#   3,201 次元                    0.802 (SD 0.131)
#   構造 641 単独                 0.714 (SD 0.134)
#   soluble: ESM C 単独 0.634 / 3,201 次元 0.611  ← 構造を足すと下がる
#
# 判定基準 (走らせる前に決めてある):
#   (1) 平均の差が床を超えること。絶対値の床は SD 0.13/sqrt(11) = 約 0.039、
#       2 手法の比較の床は対応のある差の SE = 0.024 (12-22 の prior-work で訂正済み)
#   (2) 少数側が 5 件以上ある研究の過半で改善していること
#
#   **あらかじめ分かっている限界**: 分け合う差は 0.793 -> 0.802 の +0.009 しかなく、
#   これは比較の床 0.024 の内側である。したがって部分集合どうしの優劣は原理的に
#   判定できない。この測定で言えるのは次の 2 つだけである。
#     (a) どのブロックが +0.009 を担っているかの地図
#     (b) 641 次元を削っても 0.802 が保てるか (保てるなら以後 641 を運ばなくて済む)
#   soluble の方は差が -0.023 あるので、こちらは「どのブロックが害なのか」を
#   床との比較込みで見られる可能性がある。
#
# 検証:
#   条件 315 は 3,201 次元と同じ列を同じ順で並べたものなので、0.802 に一致するはず。
#   条件 300 は 02_esmc6b と同じ入力なので 0.793 に一致するはず。
#   この 2 つが合わなければ、切り出しか組み立てが壊れている。
#PBS -l select=1:ngpus=1
#PBS -l walltime=04:00:00
#PBS -N desp_structparts
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd /home/a958995/DeSP
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
R=flow/results/2026-12-23_structparts
mkdir -p "$R"

E=esmc_6b
P=blk_plddt_s0det
N=blk_enc_s0det
D=blk_dec_s0det
S=blk_single_s0det

run () {
  if [ -f "$R/$1/metrics.json" ]; then echo "[$1] 済み。飛ばす"; return 0; fi
  echo "=== [$1] ${*:2} ==="
  singularity exec "$SIF" "$PY" -I scripts/16_eval_target.py --out "$R/$1" "${@:2}"
  echo
}

date

# --- success: 16 通りの部分集合 ------------------------------------------
# 検証を先に回す。ここが合わなければ残りを見る意味が無い
run 315_p_e_d_s    --features "$P,$E,$N,$D,$S" --target success   # = 3,201。0.802 のはず
run 300_none       --features "$E"             --target success   # = 2,560。0.793 のはず

# 1 ブロックだけ足す
run 301_p          --features "$P,$E"          --target success
run 302_e          --features "$E,$N"          --target success
run 303_d          --features "$E,$D"          --target success
run 304_s          --features "$E,$S"          --target success

# 2 ブロック
run 307_p_s        --features "$P,$E,$S"       --target success   # ESMFold2 由来だけ
run 308_e_d        --features "$E,$N,$D"       --target success   # ProteinMPNN 由来だけ
run 305_p_e        --features "$P,$E,$N"       --target success
run 306_p_d        --features "$P,$E,$D"       --target success
run 309_e_s        --features "$E,$N,$S"       --target success
run 310_d_s        --features "$E,$D,$S"       --target success

# 3 ブロック
run 311_p_e_d      --features "$P,$E,$N,$D"    --target success
run 312_p_e_s      --features "$P,$E,$N,$S"    --target success
run 313_p_d_s      --features "$P,$E,$D,$S"    --target success
run 314_e_d_s      --features "$E,$N,$D,$S"    --target success

# --- soluble: 同じ 16 通り -----------------------------------------------
# 構造を足すと下がる (0.634 -> 0.611) のがどのブロックのせいかを見る
run 335_sol_p_e_d_s --features "$P,$E,$N,$D,$S" --target soluble   # = 3,201。0.611 のはず
run 320_sol_none    --features "$E"             --target soluble   # = 2,560。0.634 のはず
run 321_sol_p       --features "$P,$E"          --target soluble
run 322_sol_e       --features "$E,$N"          --target soluble
run 323_sol_d       --features "$E,$D"          --target soluble
run 324_sol_s       --features "$E,$S"          --target soluble
run 327_sol_p_s     --features "$P,$E,$S"       --target soluble
run 328_sol_e_d     --features "$E,$N,$D"       --target soluble
run 325_sol_p_e     --features "$P,$E,$N"       --target soluble
run 326_sol_p_d     --features "$P,$E,$D"       --target soluble
run 329_sol_e_s     --features "$E,$N,$S"       --target soluble
run 330_sol_d_s     --features "$E,$D,$S"       --target soluble
run 331_sol_p_e_d   --features "$P,$E,$N,$D"    --target soluble
run 332_sol_p_e_s   --features "$P,$E,$N,$S"    --target soluble
run 333_sol_p_d_s   --features "$P,$E,$D,$S"    --target soluble
run 334_sol_e_d_s   --features "$E,$N,$D,$S"    --target soluble

date
echo ALLDONE
