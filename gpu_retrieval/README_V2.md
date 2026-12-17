# GPU Retrieval Pipeline — v2 upgrade
KLE Technological University · Parallel & Distributed Computing

> **Final review update (17 Dec 2026):** The team compiled and ran V2 on the RTX 5060 Ti; all actual test results and limitations are documented in [README.md](README.md). This is the technical upgrade guide; the final results supersede its planning notes. Use `requirements-tfidf.txt` for the lightweight offline lexical workflow.

This upgrade preserves the original custom parallel normalization, tiled scoring and hierarchical Top-K design. It adds a persistent GPU corpus, real-text semantic retrieval, a cuBLAS scoring comparison, reliable timing, a live API/UI and validation/profiling scripts.

## Contents
- **src/gpu_pipeline.cu / .h:** CUDA kernels, RAII allocations, persistent `GpuIndex`, stable tie-breaking, cold/warm retrieval, cuBLAS SGEMM + custom Top-K.
- **src/cpu_pipeline.cpp:** query and corpus-shard OpenMP parallelism (even for Q=1), deterministic merge.
- **src/common.h / cpu_bench.h:** strict options, independent per-result double-precision score validation, min/median/max timing samples.
- **src/main_cpu.cpp / main_gpu.cu:** benchmark drivers. New CSV fields include full native wall time, exact-ID recall, validity and ranges.
- **src/retrieval_worker.cpp:** persistent native search process; binary float32 vectors in, JSON ranked matches out.
- **app/server.py:** FastAPI, lazy embedding model, resident-worker cache, search and benchmark endpoints.
- **website/live.html:** functional search and benchmark dashboard; the old visualization remains at /analysis.
- **data/documents.jsonl:** original 28-document, PGC-themed text sample. It is not an external benchmark dataset.
- **scripts/import_documents.py:** import your own real CSV/JSONL collection.
- **scripts/sweep.sh / plot_v2.py:** new experiment CSVs, error-bar graphs and tables.
- **scripts/profile.sh / check_gpu.sh:** Nsight and CUDA correctness/memory tests.
- **tests/:** CPU and API tests.

Historical figures in `results/` and the explicitly named V1 historical presentation are v1 evidence. Do not present them as measurements of v2. New outputs go to `results_v2/`.

## 1. Build and run (RTX 5060 Ti)
Use Ubuntu/WSL on your GPU desktop. Check that NVIDIA drivers and CUDA Toolkit work first:
```bash
nvidia-smi
nvcc --version
g++ --version
# Enter gpu_retrieval inside the extracted project
make clean
make cpu
make gpu ARCH=sm_120
```

`ARCH=sm_120` is the architecture used by the original RTX 5060 Ti repository. Use the matching architecture for another NVIDIA GPU. The Makefile also supports `ARCH=native` if your nvcc version supports it. The GPU target links the CUDA Toolkit's cuBLAS library; it is not a separate Python dependency.

The GPU implementation is written for CUDA 12.8+ with Blackwell support, and V2 was subsequently compiled and executed on the team’s RTX 5060 Ti. See the original evidence in docs/screenshots/v2 and results_v2. For a new machine, run the validation commands before collecting results.

## 2. Validate before benchmarking
```bash
# Offline CPU test suite and native API integration (after installing dependencies)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-tfidf.txt
# Optional: pip install -r requirements.txt for neural embeddings
make test

# GPU: awkward dimensions, short segments, multiple query batches, ties
bash scripts/check_gpu.sh
```

The CPU tests exercise duplicate/zero vectors, deterministic IDs, small N, D not divisible by 32, single-query OpenMP sharding, negative/missing inputs, bad returned IDs/scores, persistent workers, cold/warm API and benchmark endpoint. The GPU script also invokes Compute Sanitizer if installed.

## 3. Measure the new pipeline
```bash
./bench_cpu --N 65536 --D 128 --Q 8 --K 10 --threads 20 --reps 5

# custom, thrust baseline, cuBLAS scoring baseline, each cold and warm
./bench_gpu --N 1048576 --D 128 --Q 64 --K 10 --threads 20 --reps 5 --extended

# test the change in single-query performance
./bench_gpu --N 1048576 --D 128 --Q 1 --K 10 --threads 20 --reps 5 --extended --mode custom

# full sweeps (can take substantial time)
THREADS=20 REPS=5 bash scripts/sweep.sh
python scripts/plot_v2.py
```

**Cold:** create device corpus, upload raw corpus, normalize, upload/normalize queries, score, select and return results, destroy allocations. CPU reference includes copies of raw inputs, preprocessing and search. CUDA context initialization and synthetic data generation are outside the measurement.

**Warm:** construct a persistent normalized device corpus once and exclude its loading cost from repeated query times. Query allocation/free, copies, normalization, scoring, selection and result copy remain included. This removes repeated corpus transfer and normalization; buffers other than the corpus are still allocated per query call. Warm-up calls per variant are excluded.

**Wall time:** upper median of complete measured repetitions, with min/max; stage event durations belong to that actual sample. Event sums do not include all host/API/allocation overhead. CPU search time combines scoring and selection; GPU stages are measured separately. Do not call the cold-to-warm speedup equivalent to a fair CPU-vs-GPU speedup: warm CPU with the same resident normalized corpus is supported by the live workers, but the sweep CPU row is cold. Compare CPU and cold GPU for end-to-end claims; compare warm vs cold GPU for residency improvement.

**Accuracy:** `recall` is exact-ID overlap with the CPU reference; `valid` separately checks each returned score against independently computed double-precision cosine, sorting, unique/range-valid IDs and per-rank values. Floating-point ties can legitimately reduce exact-ID recall while still returning a valid result. Runs with correctness failures exit nonzero. Unit tests do not establish universal correctness.

**Complexity:** local sorted lists have insertion cost up to O(K); block merging adds K reductions each, and stage two also scans B×K candidates. For fixed small K and B, the custom algorithm scales linearly with N. Do not claim O(N) independent of K or claim that Thrust always uses a comparison sort. V2 uses stable Thrust sorting for deterministic exact ties; these measurements are not interchangeable with v1's non-stable sort.

`--N`, `--D`, `--Q`, `--K`, `--reps`, `--threads`, `--B`, `--qbatch`, `--seed`, `--mode all|custom|thrust|cublas`, `--extended`, `--csv` are supported; K must be <=32 and <=N. Only GPU mode uses B and qbatch. Automatic query batches respect a 512 MiB **score-matrix-only** ceiling; corpus/candidate memory is separate. Large workloads still depend on GPU and host RAM.

## 4. Live semantic search
```bash
source .venv/bin/activate
uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000**. The first query downloads the configured sentence embedding model (Internet required) and encodes the 28 documents on the CPU. This first corpus encoding is one-time initialization, not part of native retrieval timing. The UI shows query encoding time separately, native corpus load, native search and measured Python worker request/IPC time. No CUDA operation is simulated; GPU mode needs the native binary and a functioning NVIDIA GPU.

Compare:
1. Enter a query such as “How does memory coalescing improve GPU performance?”
2. Choose **Custom CUDA**, **Reload per search**, and search.
3. Switch to **Keep resident** and run once to load, then twice to see the reused corpus (load = 0).
4. Compare with **CPU OpenMP**, **CUDA + Thrust**, and **cuBLAS + Top-K**.
5. Use **Live benchmark** to select N, D, Q, K, repetitions and CPU threads. Larger research sweeps should use the CLI.
6. Open historical benchmarks for the original kernel walkthrough.

The embedding model is kept on CPU so LLM/embedding model inference is not confused with retrieval speed. Query embeddings and corpus embeddings are passed to the native workers. Actual results return document IDs and cosine scores.

### CPU-only or offline demonstration
If your MacBook or laptop has no NVIDIA GPU, install a compatible OpenMP toolchain with g++ (macOS may require Homebrew GCC and `make CXX=g++-<version> CXXFLAGS="-O3 -std=c++17 -fopenmp"`). On Ubuntu/WSL:
```bash
make cpu
PGC_ENCODER=tfidf uvicorn app.server:app --host 127.0.0.1 --port 8000
```
This mode uses **lexical TF-IDF**, not neural semantic embeddings. It tests the identical native vector-search path offline. For neural embeddings on a CPU-only laptop, use the default encoder and choose CPU. Do not advertise offline TF-IDF as semantic embedding inference.

### Use real external or personal documents
Supply a CSV with `title,text` columns, or JSONL with those fields, for example export a corpus from your own notes or a publicly licensed dataset. The importer also accepts column names such as `document_title` and `body`:
```bash
python scripts/import_documents.py my_corpus.csv --title-column title --text-column text --output data/custom_documents.jsonl
PGC_DATASET=data/custom_documents.jsonl uvicorn app.server:app --host 127.0.0.1 --port 8000
```
The default neural model can be changed via `PGC_MODEL`. For larger datasets, start with a few thousand documents; encoding takes time. The application loads data into memory and caps the corpus at 50,000 documents. Restart the server to change models or data. Use corpus/document licenses appropriately.

## 5. Profile on your NVIDIA GPU
```bash
nsys --version
ncu --version
bash scripts/profile.sh
```
Inspect the Nsight Systems timeline and the Nsight Compute reports under `results_v2/profiles/`. Depending on your driver, CUDA toolkit and WSL environment, profiling counters may be unsupported or restricted by the GPU performance-counter permission settings. If necessary use supported native Linux profiling or the appropriate NVIDIA settings. Do not report unavailable counters or fabricate values.

Record:
- `normalize_rows`: global loads and shared-memory reduction.
- `score_tiled`: achieved occupancy, global load/store efficiency or traffic, shared-memory bank conflicts, register pressure.
- `topk_block`: registers/thread, local memory, shared-memory reduction, occupancy.
- Timeline: copies, CUDA kernels, launch gaps, cold vs warm.
- cuBLAS: separate score-stage and total-stage comparison against the custom tiled scoring.

Profile overhead is not ordinary execution latency; use `bench_gpu` without profiler for timings.

## 6. Results and presentation checklist
After real GPU tests:
- Record new hardware and tool versions and keep original evidence untouched.
- Replace headline speedup figures with **new, measured** v2 results in a separate updated deck.
- Present one chart comparing CPU with cold CUDA, one cold-versus-warm chart, and one custom scoring vs cuBLAS chart.
- Explain why persistent corpus removes the old transfer bottleneck.
- Show the live ranking and document-text retrieval.
- Add Nsight counters if actually available.
- Original v1 documentation claimed 48 GPU runs; the five committed sweep files contain 54 GPU result entries (27 configurations × 2 GPU variants).

The upgraded app is a local academic demonstration, not an internet-facing production system: no authentication, persistence database, multi-tenant isolation, or vector index beyond exhaustive search. Launch on localhost as documented. Do not expose it publicly without production security and resource controls.

### Optional public retrieval dataset (SciFact)
To run on a genuine public scientific-document collection instead of the bundled short demo, use the optional downloader. The [BEIR SciFact dataset card](https://huggingface.co/datasets/BeIR/scifact) lists 5,183 corpus documents and CC BY-SA 4.0. The data are not bundled in this ZIP; the script downloads them on your own machine.
```bash
pip install datasets
python scripts/download_scifact.py
PGC_DATASET=data/scifact_documents.jsonl uvicorn app.server:app --host 127.0.0.1 --port 8000
```

To compare cold and warm retrieval on actual document embeddings and text queries (not only synthetic vectors):
```bash
PGC_DATASET=data/scifact_documents.jsonl python scripts/benchmark_documents.py --queries data/scifact_queries.jsonl --Q 16 --K 10 --reps 3
# CPU-only, offline smoke test using bundled text and lexical TF-IDF
PGC_ENCODER=tfidf python scripts/benchmark_documents.py --cpu-only --Q 3 --K 5 --reps 2
```
This script compares returned results to independent NumPy float64 cosine scores and reports measured native load/query latency. The native cold value is the sum of that request's corpus load and query time, excluding process startup and IPC. CPU corpus loading uses OpenMP normalization for both CPU-worker query modes; serial refers to query search. Exact-ID overlap is not relevance accuracy against human qrels. A proper semantic relevance evaluation would require a separate qrels-based experiment.
