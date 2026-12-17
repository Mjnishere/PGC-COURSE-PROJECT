#!/usr/bin/env bash
# Profile one small, representative configuration; profiler overhead is not benchmark time.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results_v2/profiles
[[ -x ./bench_gpu ]] || { echo "Run make gpu ARCH=sm_120 first"; exit 1; }
args=(--N 65536 --D 128 --Q 32 --K 10 --threads 8 --reps 1 --mode custom)
if command -v nsys >/dev/null; then
  nsys profile --trace=cuda,osrt --stats=true --force-overwrite=true -o results_v2/profiles/retrieval_timeline ./bench_gpu "${args[@]}"
else echo "Nsight Systems CLI (nsys) unavailable; install it with your CUDA toolkit."; fi
if command -v ncu >/dev/null; then
  ncu --set full --kernel-name 'regex:(normalize_rows|score_tiled|topk_block)' --launch-count 6 --force-overwrite -o results_v2/profiles/retrieval_kernels ./bench_gpu "${args[@]}"
  ncu --import results_v2/profiles/retrieval_kernels.ncu-rep --page details > results_v2/profiles/kernel_details.txt
else echo "Nsight Compute CLI (ncu) unavailable; install it or profile using the native host."; fi
echo "Profile outputs: results_v2/profiles/"
