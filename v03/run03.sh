#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD/src:$PWD/../src:$PWD/../v02/src"
export PXR_WORK_THREAD_LIMIT=1 ARROW_NUM_THREADS=1
mkdir -p cache data logs reports
export XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/cache"
if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then exit 2; fi
stage=$1
shift
case "$stage" in
  usd) command=(src/usd03.py);;
  test) command=(-m unittest discover -s tests -p 'test_*.py' -v);;
  run) command=(src/study03.py);;
  report) command=(src/report03.py);;
  *) exit 2;;
esac
nice -n 15 ionice -c 3 python -B "${command[@]}" "$@" 2>&1 | tee "logs/$stage.log"
