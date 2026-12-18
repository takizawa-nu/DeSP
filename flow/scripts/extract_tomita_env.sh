#!/bin/bash
# 冨田さんと版を揃えて 614 本を回す。
#   transformers 5.19.0 の HF アダプタ経由 / ESM-C は bf16 / triton の override を外す
# 既定 (s0det) は transformers 4.57.6 のネイティブ経路 / fp8 / triton 有効。
#   qsub flow/scripts/extract_tomita_env.sh
#PBS -q t2-mig
#PBS -l select=1:ngpus=1
#PBS -l walltime=06:00:00
#PBS -N desp_tomitaenv
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd "${PBS_O_WORKDIR:-/home/a958995/DeSP}"
TAG="${TAG:-tf519bf16}"
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
LIB=/home/a958995/libs_tf519
R=flow/results/2026-12-18_flow-baseline
LIBDIR=$(singularity exec --nv "$SIF" bash -c 'for d in /.singularity.d/libs /usr/lib/aarch64-linux-gnu /usr/local/cuda/compat/lib /usr/lib64; do if [ -e "$d/libcuda.so.1" ]; then echo "$d"; break; fi; done')
# -I は外す (PYTHONPATH を効かせるため)。$LIB を渡した時だけ transformers 5.19.0 になる。
run() { local pp="$1"; shift
  singularity exec --nv --env HF_HOME=/home/a958995/hf --env PYTHONPATH="$pp" \
    --env TRITON_LIBCUDA_PATH="$LIBDIR" --env DSP_MPNN_DIR=/home/a958995/ProteinMPNN \
    --env CUBLAS_WORKSPACE_CONFIG=:4096:8 "$SIF" "$PY" "$@"; }
date
echo "=== 1. ESMFold2 (HF アダプタ 5.19.0 + bf16 + triton 無効) 614 本 ==="
run "$LIB" scripts/04_extract_esmfold2.py --device cuda --seed 0 --deterministic \
    --hf-adapter --esmc-precision bf16 --no-triton --tag "$TAG" || exit 1
date
echo "=== 2. ProteinMPNN ==="
run "" scripts/05_extract_mpnn.py --struct-tag "$TAG" --seed 0 \
    --mpnn-dir /home/a958995/ProteinMPNN || exit 1
echo "=== 3. 3,201 次元を組んで評価 ==="
run "" scripts/06_build_3201.py --struct-tag "$TAG" --out-tag "$TAG" --plddt-scale 100 || exit 1
run "" scripts/03_eval_features.py --features tomita3201_"$TAG" --out $R/09_"$TAG" || exit 1
date; echo DONE
