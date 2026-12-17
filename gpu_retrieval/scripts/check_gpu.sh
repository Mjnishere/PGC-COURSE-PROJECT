#!/usr/bin/env bash
# Run after building on a CUDA-capable machine.
set -euo pipefail
cd "$(dirname "$0")/.."
for D in 1 31 32 33 37 128 384; do
  ./bench_gpu --N 73 --D "$D" --Q 3 --K 32 --reps 2 --threads 4 --extended
done
./bench_gpu --N 3 --D 1 --Q 1 --K 3 --B 3 --reps 2 --extended
./bench_gpu --N 129 --D 37 --Q 7 --K 10 --qbatch 2 --reps 2 --extended
./bench_gpu --N 1 --D 1 --Q 1 --K 1 --reps 1 --extended
if command -v compute-sanitizer >/dev/null; then
  compute-sanitizer --tool memcheck --error-exitcode 9 ./bench_gpu --N 73 --D 37 --Q 3 --K 32 --B 73 --reps 1 --extended
else echo "compute-sanitizer not installed; memory checking skipped."; fi
