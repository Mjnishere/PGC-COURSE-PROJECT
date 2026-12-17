#!/usr/bin/env bash
# Run new measurements in results_v2, preserving original v1 evidence.
set -euo pipefail
cd "$(dirname "$0")/.."
OUTDIR="${OUTDIR:-results_v2}"
THREADS="${THREADS:-20}"
REPS="${REPS:-5}"
mkdir -p "$OUTDIR"
BIN=./bench_gpu
[[ -x "$BIN" ]] || { echo "build first: make gpu ARCH=sm_120"; exit 1; }
hdr=0
emit() {
  local tmp
  tmp=$(mktemp)
  if ! "$BIN" "$@" --threads "$THREADS" --reps "$REPS" --extended --csv > "$tmp"; then
    rm -f "$tmp"; echo "Benchmark failed; stopping." >&2; exit 1
  fi
  if [[ $hdr -eq 0 ]]; then cat "$tmp" > "$OUT"; hdr=1; else tail -n +2 "$tmp" >> "$OUT"; fi
  rm "$tmp"
}
OUT="$OUTDIR/sweep_N.csv"; hdr=0
for N in 65536 131072 262144 524288 1048576 2097152; do emit --N "$N" --D 128 --Q 64 --K 10; done
OUT="$OUTDIR/sweep_K.csv"; hdr=0
for K in 1 5 10 16 32; do emit --N 1048576 --D 128 --Q 64 --K "$K"; done
OUT="$OUTDIR/sweep_D.csv"; hdr=0
for D in 64 128 256 384 768; do emit --N 524288 --D "$D" --Q 64 --K 10; done
OUT="$OUTDIR/sweep_Q.csv"; hdr=0
for Q in 1 8 32 128 512; do emit --N 524288 --D 128 --Q "$Q" --K 10; done
OUT="$OUTDIR/sweep_B.csv"; hdr=0
for B in 1 4 16 64 256 1024; do emit --N 1048576 --D 128 --Q 16 --K 10 --B "$B" --mode custom; done
{ nvidia-smi; nvcc --version; lscpu; } > "$OUTDIR/hardware.txt"
echo "New benchmark CSVs written to $OUTDIR"
