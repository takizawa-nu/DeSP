#!/bin/bash
# ProteinMPNN のデコード順の種だけを変えて、最終 AUROC がどれだけ動くかを見る。
# 構造は種 0 (s0det) で固定し、05 の --seed だけ変える。
#   qsub flow/scripts/eval_mpnnseed.sh
#PBS -q t2-mig
#PBS -l select=1:ngpus=1
#PBS -l walltime=01:00:00
#PBS -N desp_mseed
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd "${PBS_O_WORKDIR:-/home/a958995/DeSP}"
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
LIBDIR=$(singularity exec --nv "$SIF" bash -c 'for d in /.singularity.d/libs /usr/lib/aarch64-linux-gnu /usr/local/cuda/compat/lib /usr/lib64; do if [ -e "$d/libcuda.so.1" ]; then echo "$d"; break; fi; done')
R=flow/results/2026-12-18_flow-baseline
gpu() { singularity exec --nv --env HF_HOME=/home/a958995/hf --env TRITON_LIBCUDA_PATH="$LIBDIR" \
        --env DSP_MPNN_DIR=/home/a958995/ProteinMPNN --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
        "$SIF" "$PY" -I "$@"; }
cpu() { singularity exec "$SIF" "$PY" -I "$@"; }
for ms in 1 2; do
  echo "=== デコード順の種 $ms (構造は s0det で固定) ==="
  gpu scripts/05_extract_mpnn.py --struct-tag s0det --tag s0det_m$ms --seed $ms \
      --mpnn-dir /home/a958995/ProteinMPNN || exit 1
  cpu scripts/06_build_3201.py --struct-tag s0det --mpnn-tag s0det_m$ms \
      --out-tag s0det_m$ms --plddt-scale 100 || exit 1
  cpu scripts/03_eval_features.py --features tomita3201_s0det_m$ms --out $R/06_mpnnseed_m$ms || exit 1
done
date; echo DONE
