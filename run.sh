#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == sim ]]; then shift; exec bash tools/sim.sh "$@"; fi
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1

export XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/cache"
export PYTHONPATH="$PWD/src:$PWD"
mkdir -p cache data/v01 logs
if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then echo "Disable PYTHONOPTIMIZE for validation"; exit 2; fi
case "$1" in
 audit|vision|verify|sourcecheck|render|camera_usd) cmd=(python -B "src/$1.py");;
 test) cmd=(python -B -m unittest discover -s tests -p 'test_*.py' -v);;
 *) echo "usage: bash run.sh audit|vision|test|sourcecheck|verify|render|camera_usd"; exit 2;;
esac
nice -n 15 "${cmd[@]}" 2>&1 | tee "logs/$1.log"
