#!/bin/bash
# mpnn_enc が「どの研究か」を名指ししているかを確かめる。
#
#   qsub -q t2-mig flow/scripts/probe_eval.sh
#
# なぜこれを測るのか:
#   12-23 の切り分け (flow/results/2026-12-23_structparts/) で、mpnn_enc の 128 次元が
#   success でも soluble でも害の側にいると分かった (主効果 -0.004 / -0.015、
#   8 回中プラスがそれぞれ 1 回 / 0 回)。仮説は「mpnn_enc は配列を条件づけずに構造だけ
#   から作られるので、研究単位 LOO では どの fold か をほぼ名指ししてしまう」。
#
# 対比のとり方:
#   どのブロックも研究をある程度は名指しする (1 つの論文の設計は同じ fold を共有する)。
#   だから「当てられる」だけでは説明にならない。**害の無い mpnn_dec (同じ 128 次元) より
#   強く当てられる**ことが要る。次元数が揃っているので次元数の効果を打ち消せる。
#
# 判定は走らせる前に決めてある:
#   支持される  = mpnn_enc の eta^2 と ID 正解率が、mpnn_dec と ef2_single の両方を
#                 はっきり上回る
#   支持されない= mpnn_dec と同じか下。そのときは別の説明 (希釈、ESM C との重複など) を
#                 探す必要がある
#   どちらとも言えない = 差が小さい。その場合は「分からなかった」と書く
#PBS -l select=1:ngpus=1
#PBS -l walltime=01:00:00
#PBS -N desp_probe
#PBS -j oe
#PBS -o /home/a958995/work/logs/
set -u
cd /home/a958995/DeSP
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
PY=/home/a958995/envs/dsp-sif/bin/python
R=flow/results/2026-12-23_structparts
date
singularity exec "$SIF" "$PY" -I scripts/23_study_probe.py --out "$R" --seeds 3
date
echo ALLDONE
