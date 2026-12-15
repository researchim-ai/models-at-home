#!/usr/bin/env bash
set -euo pipefail
export MAH_PYTHON="${MAH_PYTHON:-$PWD/.venv/bin/python}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
unset PYTHONPATH MAH_RUNTIME_ROOT
node scripts/smoke-desktop.cjs "${1:-release/linux-unpacked/models-at-home-studio}" --release
