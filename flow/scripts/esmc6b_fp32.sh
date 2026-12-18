#!/bin/bash
# ESM C 6B を fp32 で回し、3,201 次元を組み直して評価する。
# bf16 (GPU) との差が段階 B の AUROC にどれだけ効くかを見るため。
#
#   qsub -v DEVICE=cpu,NAME=esmc_6b_cpu32,THREADS=4 flow/scripts/esmc6b_fp32.sh
#   qsub -q t2-share -v DEVICE=cuda,NAME=esmc_6b_gpu32 flow/scripts/esmc6b_fp32.sh
#PBS -q t2-mig
#PBS -l select=1:ngpus=1
#PBS -l walltime=24:00:00
#PBS -N desp_fp32
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd "${PBS_O_WORKDIR:-/home/a958995/DeSP}"
DEVICE="${DEVICE:-cpu}"
NAME="${NAME:-esmc_6b_fp32}"
THREADS="${THREADS:-4}"
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
LIBDIR=$(singularity exec --nv "$SIF" bash -c 'for d in /.singularity.d/libs /usr/lib/aarch64-linux-gnu /usr/local/cuda/compat/lib /usr/lib64; do if [ -e "$d/libcuda.so.1" ]; then echo "$d"; break; fi; done')
run() { singularity exec --nv --env HF_HOME=/home/a958995/hf \
          --env TRITON_LIBCUDA_PATH="$LIBDIR" "$SIF" "$PY" -I "$@"; }
R=flow/results/2026-12-18_flow-baseline
nvidia-smi -L 2>/dev/null | head -2; free -g | head -2; nproc; date

echo "=== ESM C 6B fp32 ($DEVICE) 614 本 ==="
run scripts/02_extract_esmc.py --model esmc_6b --device "$DEVICE" --dtype fp32 \
    --threads "$THREADS" --out-name "$NAME" || exit 1
date

echo "=== 3,201 次元を組み直して評価 (構造は s0det) ==="
run scripts/06_build_3201.py --struct-tag s0det --esmc "$NAME" \
    --out-tag s0det_"$NAME" --plddt-scale 100 || exit 1
run scripts/03_eval_features.py --features tomita3201_s0det_"$NAME" \
    --out $R/07_"$NAME" || exit 1

echo "=== 段階 A (ESM C 単独) も ==="
run scripts/03_eval_features.py --features "$NAME" --out $R/08_"$NAME"_alone
date; echo DONE
