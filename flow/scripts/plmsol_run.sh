#!/bin/bash
# PLM_Sol (Zhang et al., Brief Bioinform 2024) を 614 設計に流す。
#
#   qsub flow/scripts/plmsol_run.sh
#
# なぜ入れるのか:
#   手元の 3,201 次元は soluble を当てる力が弱い (AUROC 0.611、SD 0.097、7 研究)。
#   PLM_Sol は大腸菌の可溶性だけを 78,031 本で学んだ道具なので、
#   手元に無い材料を持っている見込みがある。確率 1 次元を足して測る。
#
# 気をつける点が 2 つある:
#   (1) あてる相手が違う。614 本はデノボ設計で、荷電残基が 40.5% (天然は約 23.6%)。
#       可溶側に振り切れて何も見分けない、という結果になりうる。
#   (2) 漏洩の危険。UESolDS は PDB (2023 年 3 月) の大腸菌発現配列をまとめて
#       Sol として取り込んでいる。手元の pdb=TRUE は 44 本、全部が成功で不溶は 0 本。
#       flow/scripts/plmsol_overlap.py で別に確かめる。
#
# 判定基準は走らせる前に決めてある:
#   (1) 平均が床 (SD 0.13 / sqrt(11) = 約 0.039) を超えること
#   (2) 少数側が 5 件以上ある研究の過半で改善していること
#
# 基準線:
#   soluble  3,201 次元  0.611 (SD 0.097、7 研究)
#   success  3,201 次元  0.802 (SD 0.131、11 研究)
#   success  ESM C 残基平均のみ 0.793
#PBS -q t2-mig
#PBS -l select=1:ngpus=1
#PBS -l walltime=06:00:00
#PBS -N desp_plmsol
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd "${PBS_O_WORKDIR:-/home/a958995/DeSP}"
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
PLMSOL=/home/a958995/ext/plmsol_src/Violet969-PLM_Sol-3589a95
R=flow/results/2026-12-23_plmsol

LIBDIR=$(singularity exec --nv "$SIF" bash -c 'for d in /.singularity.d/libs /usr/lib/aarch64-linux-gnu /usr/local/cuda/compat/lib /usr/lib64; do if [ -e "$d/libcuda.so.1" ]; then echo "$d"; break; fi; done')
run() {
  singularity exec --nv --env HF_HOME=/home/a958995/hf \
    --env TRITON_LIBCUDA_PATH="$LIBDIR" "$SIF" "$PY" -I "$@"
}

nvidia-smi -L; free -g | head -2; date

echo "=== まず 8 本で、形が合うか・重みが読めるかを見る ==="
run scripts/22_plmsol_predict.py --plmsol-dir "$PLMSOL" \
    --out-tag plmsol_probe --limit 8 || exit 1
rm -rf data/features/plmsol_probe
date

echo
echo "=== 本番: 614 設計 ==="
run scripts/22_plmsol_predict.py --plmsol-dir "$PLMSOL" \
    --out-tag plmsol_s0det || exit 1
date

echo
echo "=== 答え合わせ: PLM_Sol 自身の試験集合 4,000 本 ==="
echo "    論文の値 AUC 0.8342 / 正解率 0.7299 / F1 0.7542 / MCC 0.4690"
run scripts/22_plmsol_predict.py --plmsol-dir "$PLMSOL" \
    --fasta "$PLMSOL/embedding_dataset/test_dataset.fasta" \
    --out-json "$R/testset_check.json"
date
echo ALLDONE
