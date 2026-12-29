#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD/src"
mkdir -p cache data logs
export XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/cache" HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then echo "Disable PYTHONOPTIMIZE for validation"; exit 2; fi
case "$1" in
manifest|metadata|numeric|groups|aspect|strata|baseline|tables|intervals|overlap|download|compare|verify|report|profile) stage=$1; shift;;
*) exit 2;;
esac
nice -n 15 python -B src/"${stage}02.py" "$@" 2>&1 | tee "logs/$stage.log"
