#!/bin/bash
# Flow で ESM C 6B の残基ごと表現を取り出す。
#
#   qsub -v DEVICE=cuda flow/scripts/extract_esmc6b.sh
#
# DEVICE  cuda なら bf16 (esm がキャストする)、cpu なら fp32。
#         fuwa は VRAM 10 GiB では 6B が載らないので cpu/fp32 で回していた。
#         Flow の MIG スライスは 20.5 GiB あるので bf16 なら載る。
#         **精度が違うので値は fuwa と一致しない。** 比較は docs/flow 側に記録する。
#PBS -q t2-mig
#PBS -l select=1:ngpus=1
#PBS -l walltime=06:00:00
#PBS -N desp_esmc6b
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd "${PBS_O_WORKDIR:-/home/a958995/DeSP}"
DEVICE="${DEVICE:-cuda}"
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
LIBDIR=$(singularity exec --nv "$SIF" bash -c 'for d in /.singularity.d/libs /usr/lib/aarch64-linux-gnu /usr/local/cuda/compat/lib /usr/lib64; do if [ -e "$d/libcuda.so.1" ]; then echo "$d"; break; fi; done')
run() {
  singularity exec --nv --env HF_HOME=/home/a958995/hf \
    --env TRITON_LIBCUDA_PATH="$LIBDIR" "$SIF" "$PY" -I "$@"
}
nvidia-smi -L; free -g | head -2; date
echo "=== まず 4 本で載るか確かめる ==="
run scripts/02_extract_esmc.py --model esmc_6b --device "$DEVICE" --limit 4 || exit 1
date
echo "=== 614 本 ==="
run scripts/02_extract_esmc.py --model esmc_6b --device "$DEVICE"
date
echo DONE
