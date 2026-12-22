#!/bin/bash
# ESMFold2 の ConfidenceHead のペア表現 (L, L, 256) を取り出す。
#
#   qsub flow/scripts/extract_pair.sh
#   qsub -v LIMIT=5 flow/scripts/extract_pair.sh      # 動作確認
#
# 設定は data/features/esmfold2_s0det/spec.json と完全に同じにしてある
# (種 0、deterministic、ESM-C fp8、退避なし、triton そのまま)。
# そうすると同じ構造が出るはずなので、新しく計算した single / ptm を
# 保存済みのものと照合すれば、pair が今使っている特徴量と厳密に対応している
# ことを確かめられる。一致すれば ProteinMPNN は回し直さなくてよい。
#
# PDB は書かない (既にある)。出力先は data/features/esmfold2_pair_s0det/。
# 既存の esmfold2_s0det/ には触らない。
#PBS -q t2-mig
#PBS -l select=1:ngpus=1
#PBS -l walltime=2:00:00
#PBS -N desp_pair
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd "${PBS_O_WORKDIR:-/home/a958995/DeSP}"

LIMIT="${LIMIT:-0}"
TAG="${TAG:-pair_s0det}"

SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python

# triton が fp8 の量子化カーネルを焼くとき libcuda.so を探せないので場所を教える
LIBDIR=$(singularity exec --nv "$SIF" bash -c 'for d in /.singularity.d/libs /usr/lib/aarch64-linux-gnu /usr/local/cuda/compat/lib /usr/lib64; do if [ -e "$d/libcuda.so.1" ]; then echo "$d"; break; fi; done')

run() {
  singularity exec --nv \
    --env HF_HOME=/home/a958995/hf \
    --env TRITON_LIBCUDA_PATH="$LIBDIR" \
    --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    "$SIF" "$PY" -I "$@"
}

echo "=== ペア表現 / タグ $TAG / 本数 ${LIMIT:-全部} ==="
nvidia-smi -L
date

LIM_ARG=()
[ "$LIMIT" != "0" ] && LIM_ARG=(--limit "$LIMIT")

run scripts/04_extract_esmfold2.py --device cuda --seed 0 --tag "$TAG" \
    --esmc-precision fp8 --no-offload --deterministic \
    --save-pair --no-pdb "${LIM_ARG[@]}"
date
du -sh "data/features/esmfold2_${TAG}" || true
echo DONE
