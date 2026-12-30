#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/.."
if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then echo 'Disable PYTHONOPTIMIZE' >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${MUJOCO_LIB_DIR:-}" PYTHONUNBUFFERED=1
if [[ -L .sim-work || -L .sim-work/cache ]]; then exit 2; fi
mkdir -p .sim-work/cache
export XDG_CACHE_HOME="$PWD/.sim-work/cache" TMPDIR="$PWD/.sim-work/cache" TORCH_HOME="$PWD/.sim-work/cache"
export MUJOCO_LOG_FILE="$PWD/.sim-work/cache/mujoco.log"
exec nice -n 15 ionice -c 3 python -B tools/sim.py "$@"
