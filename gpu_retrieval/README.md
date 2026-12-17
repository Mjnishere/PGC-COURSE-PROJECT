# GPU Retrieval Pipeline with Parallel Preprocessing and Top-K Selection
**Parallel & Distributed Computing · KLE Technological University, Hubballi**  
**Team:** Mudit Nayak · Kartik · Manoj · Vinayak  
**Final review evidence:** 17 December 2026 · Version 2

![KLE Technological University](docs/figures/kle_logo.png)

## Final review: CPU-only laptop demonstration

The current review presentation is [GPU_Retrieval_Review_No_UI.pptx](presentation/GPU_Retrieval_Review_No_UI.pptx). It uses the native C++/CUDA architecture and terminal demonstration, not the web UI. Study with the [slide-by-slide Word guide](report/PGC_Slide_by_Slide_Understanding_Guide.docx) or [PDF guide](report/PGC_Slide_by_Slide_Understanding_Guide.pdf).

On Linux or Ubuntu WSL, from this folder:

```bash
make clean
make cpu
python3 demo_ranked_cli.py
./bench_cpu --N 65536 --D 128 --Q 8 --K 10 --threads 4 --reps 3
```

The ranking demo calls the native C++ worker with a small fixed-vector corpus, returning IDs 0, 2, 1 with scores 1.0, 0.8, 0.6 in both serial and OpenMP modes. No GPU, PyTorch, NumPy, virtual environment or web server is needed. Install GNU Make, a C++17 compiler with OpenMP support and Python 3 beforehand. The understanding guide includes macOS/Homebrew GCC instructions.

For GPU evidence, present the actual desktop benchmark, original screenshots, CSVs and profiling results in the archive. If available, connect to the GPU desktop via SSH and run the native GPU executable there; do not present historical GPU results as a fresh laptop run. The original UI implementation, its screenshots and academic report remain available as project evidence.

## Project overview
Given N corpus vectors of dimension D and Q query vectors, identify the K most similar corpus vectors for every query by exhaustive cosine similarity. The challenge is to parallelize normalization, dense scoring and selection and reduce unnecessary data movement while preserving retrieval validity.

## Objectives
- Implement serial/OpenMP CPU references, custom CUDA preprocessing, tiled scoring and hierarchical Top-K.
- Compare custom selection against full Thrust sorting; compare custom scoring against cuBLAS SGEMM.
- Keep a normalized corpus resident on the GPU and evaluate cold vs warm requests separately.
- Measure scalability across N, D, Q, K and B; validate results against independent numerical references.
- Demonstrate actual document ranking and a live synthetic benchmark, capture profiling and limitations.

## Literature survey
| Title | Year | Relevance |
|---|---:|---|
| [Term-weighting approaches in automatic text retrieval](https://doi.org/10.1016/0306-4573(88)90021-0) — Salton & Buckley | 1988 | Motivation for TF-IDF text vectors |
| [Scalable Parallel Programming with CUDA](https://research.nvidia.com/publication/2008-03_scalable-parallel-programming-cuda) — Nickolls et al. | 2008 | CUDA thread hierarchy and scalable kernels |
| [Efficient Top-K Query Processing on Massively Parallel Hardware](https://anilshanbhag.com/static/papers/gputopk_sigmod18.pdf) — Shanbhag et al. | 2018 | Parallel selection without full sorting |
| [Billion-Scale Similarity Search with GPUs](https://doi.org/10.1109/TBDATA.2019.2921572) — Johnson et al. | 2021 (online 2019) | GPU dense similarity search |

## Architecture and system modules
```mermaid
flowchart TD
    CLI["Native CLI: N, D, Q, K, threads, repetitions, mode"] --> Host["Generate corpus and query vectors on host"]
    Host --> CPU["CPU: serial / OpenMP"]
    Host --> GPU["GPU: CUDA / Thrust / cuBLAS"]
    CPU --> CNorm["L2 normalization"]
    CNorm --> CScore["Dot-product scoring + local Top-K"]
    CScore --> CMerge["Merge local candidates"]
    GPU --> H2D["Transfer corpus and queries to device"]
    H2D --> GNorm["Normalize vectors"]
    GNorm --> GScore["Tiled scoring or cuBLAS SGEMM"]
    GScore --> GSelect["Hierarchical Top-K or Thrust sort"]
    GSelect --> D2H["Return ranked IDs and scores"]
    CMerge --> Validate["Validate and report wall time, Recall@K and results"]
    D2H --> Validate
```

Warm GPU requests reuse the normalized device corpus; only new queries are uploaded and normalized. The optional historical web application is outside this review architecture.

1. **Input & encoding:** synthetic float32 vectors for performance; bundled 28-document TF-IDF lexical demonstration. Sentence embeddings are optional and were not tested in this evidence.
2. **CPU reference:** serial and OpenMP query/corpus sharding, local candidate lists and deterministic merge.
3. **GPU preprocessing:** shared-memory L2 norm reduction, zero-safe normalization.
4. **Scoring:** shared-memory padded tiles or cuBLAS SGEMM compute normalized dot products. Bounds checks permit irregular dimensions.
5. **Selection:** B blocks per query retain K candidates, then merge B×K candidates; compare with stable full-row Thrust sorting. K ≤ 32. Fixed small K/B give approximately linear scan complexity, not O(N) independent of K.
6. **Persistent worker:** resident normalized GPU corpus reused, query buffers still allocated per call; score batches cap score storage at 512 MiB, not all memory.
7. **Optional API/UI (outside final review):** FastAPI worker cache, JSON results over native IPC, search and live benchmark dashboard.

## Reproduce on Windows + WSL or native Linux
Tools: C++17, GCC/OpenMP, CUDA C++, cuBLAS, Thrust, GNU Make, Python, FastAPI, Uvicorn, scikit-learn, NumPy, Matplotlib, HTML/CSS/JS. Use WSL Ubuntu, not PowerShell for `make`. For RTX 5060 Ti:
```bash
nvidia-smi
nvcc --version
g++ --version
make clean
make cpu
make gpu ARCH=sm_120
python3 -m venv .venv
source .venv/bin/activate
# Lightweight offline dependencies; no PyTorch or model download needed for TF-IDF
pip install -r requirements-tfidf.txt
make test
bash scripts/check_gpu.sh
./bench_gpu --N 1048576 --D 128 --Q 64 --K 10 --threads 20 --reps 5 --extended
THREADS=20 REPS=5 bash scripts/sweep.sh
python scripts/plot_v2.py
bash scripts/profile.sh
PGC_ENCODER=tfidf python scripts/benchmark_documents.py --Q 6 --K 5 --reps 5
PGC_ENCODER=tfidf uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. On another GPU, set the correct ARCH; on CPU-only machines build CPU, choose CPU mode and use the offline TF-IDF encoder. Install sentence-transformers/PyTorch only if you choose the optional neural encoder. See [V2 technical guide](README_V2.md) for flags, resource limits and import/SciFact instructions. The project is for local demos, not public production deployment.

## Experimental setup and measurement policy
Intel Core Ultra 7 265K (20 OpenMP threads for sweeps); RTX 5060 Ti 16 GB class (16,311 MiB reported by nvidia-smi, device reports 17.1 GB decimal), 36 SMs, compute capability 12.0. Ubuntu WSL2, CUDA 13.3.73, GCC 15.2.0, GNU Make 4.4.1, driver KMD 610.88. See [hardware log](results_v2/hardware.txt).
- Synthetic engine times use median native wall-clock (five repetitions), including allocations/copies inside the operation; warm-up excluded. Minimum/maximum are observed ranges, not confidence intervals.
- **Cold** GPU includes corpus upload and normalization. **Warm** GPU excludes one-time resident corpus loading. CPU benchmark row is cold. Compare cold-to-cold for fair end-to-end speedup; warm-vs-cold CPU illustrates repeated workload advantage, not equal-residency speedup.
- Separate CUDA-event stages occur within measured operations but do not sum to total wall time. CPU scoring stage includes selection.
- Recall@K = exact-ID overlap vs CPU reference, not semantic relevance. Independent validation checks rank/order, score and IDs including possible floating-point ties.

## Main benchmark — standalone run
N=1,048,576, D=128, Q=64, K=10, threads=20, repetitions=5. 512 MiB corpus, 256 MiB full score matrix, about 17.18 GFLOP for scoring. [Transcribed CSV](results_v2/main_benchmark_transcribed.csv), [original screenshot](docs/screenshots/v2/10_main_benchmark.webp).

| Engine | Median ms | Min–max ms | Speedup vs cold CPU | Q/s | Recall@K |
|---|---:|---:|---:|---:|---:|
| CPU OpenMP | 580.997 | 559.878–590.499 | 1.00× | 110.2 | 1.00 |
| Custom CUDA (cold) | 97.442 | 83.584–100.121 | 5.96× | 656.8 | 1.00 |
| Thrust sort (cold) | 159.731 | 153.719–207.432 | 3.64× | 400.7 | 1.00 |
| cuBLAS + Top-K (cold) | 88.433 | 81.471–92.178 | 6.57× | 723.7 | 1.00 |
| Custom CUDA (resident) | 24.646 | 24.429–25.225 | 23.57× | 2,596.8 | 1.00 |
| Thrust sort (resident) | 86.651 | 78.997–91.239 | 6.71× | 738.6 | 1.00 |
| cuBLAS + Top-K (resident) | 11.899 | 11.679–12.066 | 48.83× | 5,378.6 | 1.00 |

All seven rows independently valid.
![Main comparison](docs/figures/main_latency.png)

### Bottleneck analysis
![GPU stages](docs/figures/main_breakdown.png)

- Cold custom CUDA is 5.96× faster than cold CPU; cold cuBLAS is 6.57× faster.
- Custom resident operation cuts latency from 97.442 to 24.646 ms (74.7% reduction), cuBLAS from 88.433 to 11.899 ms (86.5%). These exclude one-time corpus loading; 48.83× is warm cuBLAS vs cold CPU, not a warm-to-warm comparison.
- H2D drops 56.447 → 0.054 ms for custom, because fewer bytes are transferred; not a bandwidth improvement. Cold corpus H2D is a major bottleneck.
- Top-K stage: cold custom 1.902 ms vs Thrust 69.641 ms (36.6×), warm custom 1.880 vs 64.596 ms (34.4×). Full sorting performs unnecessary work when K is small.
- Cold custom score 14.941 ms vs cuBLAS 2.109 ms (7.08×); warm score 14.445 vs 2.088 ms (6.92×).
- Warm cuBLAS events total 4.305 ms, while wall time is 11.899 ms; remaining 7.594 ms is not explained by those event stages. Avoid attributing all of it to a particular call without evidence.
- Thrust cold range 153.719–207.432 ms is the widest relative range of the seven paths; retain all repetitions and do not claim statistical significance.

## Scaling experiments (separate runs, not the standalone sample)
Five sweeps, 27 configurations, 165 result rows, 138 GPU rows, 100% valid, all exact-ID recall 1.0; max CSV score difference 3.58e-7. Each sweep changes one variable; other parameters fixed as recorded in raw CSVs.

### Sweep N
65,536→2,097,152: CPU 42.480→1,291.850 ms; cold custom 6.592→194.340 ms; warm cuBLAS 1.620→21.240 ms. Larger corpus raises work and transfer.

[Raw CSV](results_v2/sweep_N.csv) · [Original plot](results_v2/sweep_N.png)

![Sweep N](docs/figures/analysis_N.png)

### Sweep D
64→768 at N=524,288: CPU 147.410→2,078.850 ms; warm custom 9.690→47.980 ms; warm cuBLAS 5.660→12.150 ms. At D=768 warm cuBLAS vs cold CPU reaches 171.06×; cold cuBLAS is 223.43 ms (9.30×).

[Raw CSV](results_v2/sweep_D.csv) · [Original plot](results_v2/sweep_D.png)

![Sweep D](docs/figures/analysis_D.png)

### Sweep Q
1→512 at N=524,288: cold CPU 117.030→1,854.860 ms, cold cuBLAS 39.700→66.590 ms; at Q=512 cold GPU speedup 27.86×. Batching amortizes overhead.

[Raw CSV](results_v2/sweep_Q.csv) · [Original plot](results_v2/sweep_Q.png)

![Sweep Q](docs/figures/analysis_Q.png)

### Sweep K
1→32: custom cold selection 0.79→10.66 ms; Thrust sorting remains about 63–73 ms, less sensitive to K. Maintain small K when appropriate.

[Raw CSV](results_v2/sweep_K.csv) · [Original plot](results_v2/sweep_K.png)

![Sweep K](docs/figures/analysis_K.png)

### Sweep B
B=1,4,16,64,256,1024 at N=1,048,576, Q=16. Measured custom selection 1.64, 0.72, 0.99, 1.25, 1.69, 1.82 ms. B=4 is best tested for this configuration only.

[Raw CSV](results_v2/sweep_B.csv) · [Original plot](results_v2/sweep_B.png)

![Sweep B](docs/figures/analysis_B.png)

## Profiling and correctness
Nsight Systems (N=65,536 D=128 Q=32 K=10 threads=8, single repetition) captured the CUDA timeline and SQLite statistics. GPU kernel-time shares: tiled score 49.4%, Top-K 30.5%, normalization 20.1%; H2D is 99.9% of **copy time**, not total runtime. CUDA API summary cudaFree 92.7% is dominated by one long call; not representative of steady-state kernel time. Trace files: [nsys report](results_v2/profiles/retrieval_timeline.nsys-rep), [SQLite](results_v2/profiles/retrieval_timeline.sqlite). Nsight Compute failed with ERR_NVGPUCTRPERM. Compute Sanitizer could not initialize WDDM debugger/device support; no memory-safety pass or occupancy figures claimed.
CPU unit tests and four integration tests passed. GPU edge tests returned valid results, including irregular D and N, and D=1 where six GPU modes had recall=.875 because of ties but independent numerical validity passed. See raw logs in docs/evidence.

## Live document retrieval
Bundled 28 documents, 450-dimensional TF-IDF, 6 queries, Top-5, five repetitions. Native cold load + query and warm query latency exclude Python IPC and process startup; these are a different protocol from synthetic sweeps. Encoding median 0.5077 ms. All modes valid, exact-ID recall 1.

| Mode | Cold load + query (ms) | Warm query (ms) |
|---|---:|---:|
| serial | 7.5584 | 0.0288 |
| openmp | 11.5314 | 2.9065 |
| custom | 249.9695 | 0.7400 |
| thrust | 318.4391 | 1.3407 |
| cublas | 525.3845 | 0.6850 |

Serial CPU wins at this tiny scale. The UI confirms actual ranked text, not just synthetic vectors; memory coalescing is the highest ranked result for the corresponding query (score 0.2011). These are lexical scores, not judged semantic relevance. Use a larger corpus and judged qrels to evaluate relevance.

## Implementation screenshots (original captures)

### Live Resident Search
Resident custom CUDA query: 28 documents, D=450, K=5; zero corpus load, 0.604 ms native, 0.857 ms request/IPC; TF-IDF lexical mode.

![01_live_resident_search](docs/screenshots/v2/01_live_resident_search.webp)

### Ranked Documents
The five results have decreasing cosine scores 0.2011, 0.1154, 0.1099, 0.1077 and 0.0860; memory coalescing ranks first. The original capture includes a Windows Snipping Tool notification.

![02_ranked_documents](docs/screenshots/v2/02_ranked_documents.webp)

### Aligned Benchmark
N=65,536, D=128, Q=8, K=10, three repetitions, four threads: CPU 28.554 ms, custom cold 5.929 ms, custom warm 1.641 ms, cuBLAS warm 1.202 ms. All seven rows valid.

![03_aligned_benchmark](docs/screenshots/v2/03_aligned_benchmark.webp)

### Unaligned Benchmark
N=65,541 and D=145 test boundary masking; CPU 21.803 ms, custom cold 6.251 ms, custom warm 2.077 ms, cuBLAS warm 1.058 ms. All seven rows valid.

![04_unaligned_benchmark](docs/screenshots/v2/04_unaligned_benchmark.webp)

### Small Workload
N=1,123, D=145, Q=8: CPU 0.157 ms is faster than custom warm 0.285 ms (GPU overhead dominates). All seven rows valid.

![05_small_workload](docs/screenshots/v2/05_small_workload.webp)

### Hardware
RTX 5060 Ti, NVIDIA-SMI 610.57.01, KMD 610.88, CUDA 13.3, GCC 15.2.0, GNU Make 4.4.1.

![06_hardware](docs/screenshots/v2/06_hardware.webp)

### Build
make cpu and make gpu ARCH=sm_120 build native benchmarks and workers with OpenMP, CUDA, cuBLAS.

![07_build](docs/screenshots/v2/07_build.webp)

### Automated Tests
CPU correctness/sharding/ties and four Python integration tests passed; D=1 exact-ID recall 0.875 on GPU but numerical validation passed. Other shown cases pass.

![08_automated_tests](docs/screenshots/v2/08_automated_tests.webp)

### Gpu Edge Cases
Awkward dimensions, small N and query batching pass numerical checks; Compute Sanitizer reports WDDM debugger/device initialization errors, so no memory-safety pass is claimed.

![09_gpu_edge_cases](docs/screenshots/v2/09_gpu_edge_cases.webp)

### Main Benchmark
Standalone million-vector benchmark: CPU 580.997 ms, custom cold 97.442 ms, custom warm 24.646 ms, cuBLAS warm 11.899 ms; all seven valid, recall 1.0.

![10_main_benchmark](docs/screenshots/v2/10_main_benchmark.webp)

### Scalability Sweeps
All five sweeps and the generated plots are present in results_v2; 165 result rows, all valid.

![11_scalability_sweeps](docs/screenshots/v2/11_scalability_sweeps.webp)

### Nsys Kernel Profile
Nsight Systems collected CUDA/API trace for N=65,536, D=128, Q=32; kernel time split scoring 49.4%, Top-K 30.5%, normalization 20.1%.

![12_nsys_kernel_profile](docs/screenshots/v2/12_nsys_kernel_profile.webp)

### Transfer Profile Document Bench
Nsight Systems transfer stats: H2D 99.9% of copy time; Nsight Compute counter access denied. TF-IDF 28-document test passes all five modes; serial CPU fastest.

![13_transfer_profile_document_bench](docs/screenshots/v2/13_transfer_profile_document_bench.webp)

## Completion & limitations
**Completed and tested on team hardware:** CPU/GPU builds, serial and OpenMP CPU, custom CUDA and Thrust and cuBLAS, cold/warm retrieval, persistent native search, live UI, synthetic scalability, score and ID validation, bundled TF-IDF benchmark and Nsight Systems capture.

**Not completed or not evidenced:** successful Compute Sanitizer, Nsight Compute hardware counters, external semantic benchmark and judged relevance, production deployment, power/energy or multi-GPU scaling. No claim that GPU wins for every workload. Future improvements: GPU buffer reuse, pinned/async transfer, fused scoring/selection, autotuning B, larger judged data, and native Linux profiling.

## Organized deliverables
- `src/`, `app/`, `website/`, `scripts/`, `tests/`, `data/`: tested V2 source and data.
- `results_v2/`: genuine V2 CSVs, plots, profiling, independent standalone transcription.
- `docs/screenshots/v2/`, `docs/evidence/`: 13 raw screenshots and terminal logs, evidence index.
- `docs/figures/`: additional analysis plots, architecture, university logo.
- `presentation/GPU_Retrieval_Review_No_UI.pptx`: current final review.
- `demo_ranked_cli.py`: CPU-only native ranked retrieval demonstration.
- `report/PGC_Slide_by_Slide_Understanding_Guide.docx` and PDF: review preparation, viva and laptop instructions.
- `report/PGC_Project_Report.docx` and PDF: detailed academic report.
- `results/`, `docs/README_V1_historical.md`, `presentation/GPU_Retrieval_Pipeline_V1_Historical.pptx`: historical V1 evidence only.
Original platform-specific compiled binaries were excluded; rebuild with Makefile. Source and measured results have not been rerun or altered during packaging.
