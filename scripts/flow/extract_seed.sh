#!/bin/bash
# Flow (不老 II) で構造由来の 641 次元を作り直す。
#
#   qsub -v SEED=0,TAG=flow_s0,LIMIT=10 scripts/flow/extract_seed.sh
#   qsub -v SEED=1,TAG=flow_s1          scripts/flow/extract_seed.sh
#
# SEED  拡散サンプリングの乱数の種 (04 に渡す)
# TAG   出力先の接尾辞。data/features/esmfold2_<TAG> などに書く
# LIMIT 先頭 N 本だけ回す (0 なら 614 本すべて)
# PREC  ESM-C の数値形式 (既定 fp8。冨田さんの既定に合わせる)
# CSV   配列の CSV (既定は論文の SI。動作確認でダミーを使うとき差し替える)
# DET   1 なら決定的なカーネルだけを使う (同じ種なら完全に再現。1.4〜1.7 倍遅い)
#
# 計算ノードは aarch64 で、torch はセンターの NGC コンテナのものを使う。
# 追加パッケージは /home/a958995/envs/dsp-sif の venv に入れてある。
# 詳細は docs/DSP_ENV_FLOW.md を参照。
#PBS -q t2-mig
#PBS -l select=1:ngpus=1
#PBS -l walltime=12:00:00
#PBS -N desp_extract
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd "${PBS_O_WORKDIR:-/home/a958995/DeSP}"

SEED="${SEED:-0}"
TAG="${TAG:-seed${SEED}}"
LIMIT="${LIMIT:-0}"
PREC="${PREC:-fp8}"
CSV="${CSV:-data/raw/garcia_si/PRO-35-e70453-s002.csv}"
DET="${DET:-0}"
DET_ARG=()
[ "$DET" = "1" ] && DET_ARG=(--deterministic)

SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
MPNN_DIR=/home/a958995/ProteinMPNN

# triton が fp8 の量子化カーネルを焼くとき libcuda.so を探せないので場所を教える
LIBDIR=$(singularity exec --nv "$SIF" bash -c 'for d in /.singularity.d/libs /usr/lib/aarch64-linux-gnu /usr/local/cuda/compat/lib /usr/lib64; do if [ -e "$d/libcuda.so.1" ]; then echo "$d"; break; fi; done')

run() {
  singularity exec --nv \
    --env HF_HOME=/home/a958995/hf \
    --env TRITON_LIBCUDA_PATH="$LIBDIR" \
    --env DSP_MPNN_DIR="$MPNN_DIR" \
    --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    "$SIF" "$PY" -I "$@"
}

echo "=== 種 $SEED / タグ $TAG / 本数 ${LIMIT:-全部} / ESM-C $PREC ==="
nvidia-smi -L
date

LIM_ARG=()
[ "$LIMIT" != "0" ] && LIM_ARG=(--limit "$LIMIT")

# VRAM 20.5 GiB あるので ESM-C の CPU 退避は要らない
run scripts/04_extract_esmfold2.py --device cuda --seed "$SEED" --tag "$TAG" \
    --csv "$CSV" --esmc-precision "$PREC" --no-offload \
    "${DET_ARG[@]}" "${LIM_ARG[@]}"
date

# ProteinMPNN は構造だけ入れ替える。デコード順の種は冨田さんと同じ 0 に固定する。
run scripts/05_extract_mpnn.py --device cuda --seed 0 --csv "$CSV" \
    --mpnn-dir "$MPNN_DIR" --struct-tag "$TAG" "${LIM_ARG[@]}"
date
echo DONE
