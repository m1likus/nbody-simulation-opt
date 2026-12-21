#!usr/bin/bash

set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BENCH_BIN="${PROJECT_ROOT}/build/nbody_perf"

export OMP_NUM_THREADS=16
"$BENCH_BIN" --benchmark_filter='.OMP.'


export OMP_NUM_THREADS=8
"$BENCH_BIN" --benchmark_filter='.OMP.'


export OMP_NUM_THREADS=4
"$BENCH_BIN" --benchmark_filter='.OMP.'
