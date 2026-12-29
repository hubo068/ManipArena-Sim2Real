#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
export PYTHONFAULTHANDLER=1
cd "$(dirname "$0")"
mkdir -p data cache weights reports logs
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD/../v08/src:$PWD/../v07/src:$PWD/../v05/src:$PWD/../v04/src:$PWD/../v03/src:$PWD/../v02/src:$PWD/../src"
if [[ -n "${MUJOCO_LIB_DIR:-}" ]]; then export PYTHONPATH="$PYTHONPATH:$MUJOCO_LIB_DIR"; fi
export MUJOCO_LOG_FILE="$PWD/logs/mujoco.log"
export XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/cache" TORCH_HOME="$PWD/cache"
if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then exit 2; fi
stage=$1
shift
case "$stage" in
  train|evaluate|buttons|loop|report|verify) command=(src/"${stage}09.py");;
  test) command=(-m unittest discover -s tests -p 'test_*.py' -v);;
  *) exit 2;;
esac
nice -n 15 ionice -c 3 python -B "${command[@]}" "$@" 2>&1 | tee "logs/$stage.log"
