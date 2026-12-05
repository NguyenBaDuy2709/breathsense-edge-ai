#!/usr/bin/env bash
# Profile both INT8 models with Silicon Labs MLTK.
# Usage:  bash profiling/profile_models.sh <path/to/integration_package_dir>
# Requires the MLTK 'mltk' command on PATH (see Silicon Labs MLTK docs).
set -euo pipefail
PKG="${1:?usage: profile_models.sh <integration_package_dir>}"
S1="$PKG/stage1_final_mfcc_int8.tflite"
S2="$PKG/stage2_final_logmel_int8.tflite"
OUT="profiling/results"
mkdir -p "$OUT"

for M in "$S1" "$S2"; do
  NAME=$(basename "$M" .tflite)
  echo "== $NAME: no accelerator (simulator, estimates)"
  mltk profile "$M" --estimates | tee "$OUT/${NAME}_cpu_sim.txt"
  echo "== $NAME: MVP accelerator (simulator, estimates)"
  mltk profile "$M" --accelerator MVP --estimates | tee "$OUT/${NAME}_mvp_sim.txt"
  echo "== $NAME: MVP accelerator (physical board)"
  mltk profile "$M" --accelerator MVP --device | tee "$OUT/${NAME}_mvp_device.txt"
done
echo "Results written to $OUT/. Copy the numbers into README.md, unedited."
