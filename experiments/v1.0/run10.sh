#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
if [[ "${1:-auto}" == auto ]]; then
  if (($#)); then shift; fi
  exec bash ../../run.sh sim v1.0 "$@"
fi
mkdir -p data cache weights logs ../../reports/v1.0
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
top="$(cd ../.. && pwd)"
export PYTHONPATH="$PWD/src:$top/v09/src:$top/v08/src:$top/v07/src:$top/v05/src:$top/v04/src:$top/v03/src:$top/v02/src:$top/src"
if [[ -n "${MUJOCO_LIB_DIR:-}" ]]; then export PYTHONPATH="$PYTHONPATH:$MUJOCO_LIB_DIR"; fi
export XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/cache" TORCH_HOME="$PWD/cache"
if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then exit 2; fi
stage=$1
shift
case "$stage" in
  train|freeze|run|verify|report) command=(src/"${stage}10.py");;
  test) command=(-m unittest discover -s tests -p 'test_*.py' -v);;
  *) exit 2;;
esac
nice -n 15 ionice -c 3 python -B "${command[@]}" "$@" 2>&1 | tee "logs/${stage}_${1:-all}_$(date +%s).log"
