#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec /root/miniconda3/envs/dinov3/bin/python -u regions.py "$@"
