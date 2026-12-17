# V2 implementation evidence

Original screenshots captured by the team on December 17, 2026.

- [01_live_resident_search](../screenshots/v2/01_live_resident_search.webp): Resident custom CUDA query: 28 documents, D=450, K=5; zero corpus load, 0.604 ms native, 0.857 ms request/IPC; TF-IDF lexical mode.
- [02_ranked_documents](../screenshots/v2/02_ranked_documents.webp): The five results have decreasing cosine scores 0.2011, 0.1154, 0.1099, 0.1077 and 0.0860; memory coalescing ranks first. The original capture includes a Windows Snipping Tool notification.
- [03_aligned_benchmark](../screenshots/v2/03_aligned_benchmark.webp): N=65,536, D=128, Q=8, K=10, three repetitions, four threads: CPU 28.554 ms, custom cold 5.929 ms, custom warm 1.641 ms, cuBLAS warm 1.202 ms. All seven rows valid.
- [04_unaligned_benchmark](../screenshots/v2/04_unaligned_benchmark.webp): N=65,541 and D=145 test boundary masking; CPU 21.803 ms, custom cold 6.251 ms, custom warm 2.077 ms, cuBLAS warm 1.058 ms. All seven rows valid.
- [05_small_workload](../screenshots/v2/05_small_workload.webp): N=1,123, D=145, Q=8: CPU 0.157 ms is faster than custom warm 0.285 ms (GPU overhead dominates). All seven rows valid.
- [06_hardware](../screenshots/v2/06_hardware.webp): RTX 5060 Ti, NVIDIA-SMI 610.57.01, KMD 610.88, CUDA 13.3, GCC 15.2.0, GNU Make 4.4.1.
- [07_build](../screenshots/v2/07_build.webp): make cpu and make gpu ARCH=sm_120 build native benchmarks and workers with OpenMP, CUDA, cuBLAS.
- [08_automated_tests](../screenshots/v2/08_automated_tests.webp): CPU correctness/sharding/ties and four Python integration tests passed; D=1 exact-ID recall 0.875 on GPU but numerical validation passed. Other shown cases pass.
- [09_gpu_edge_cases](../screenshots/v2/09_gpu_edge_cases.webp): Awkward dimensions, small N and query batching pass numerical checks; Compute Sanitizer reports WDDM debugger/device initialization errors, so no memory-safety pass is claimed.
- [10_main_benchmark](../screenshots/v2/10_main_benchmark.webp): Standalone million-vector benchmark: CPU 580.997 ms, custom cold 97.442 ms, custom warm 24.646 ms, cuBLAS warm 11.899 ms; all seven valid, recall 1.0.
- [11_scalability_sweeps](../screenshots/v2/11_scalability_sweeps.webp): All five sweeps and the generated plots are present in results_v2; 165 result rows, all valid.
- [12_nsys_kernel_profile](../screenshots/v2/12_nsys_kernel_profile.webp): Nsight Systems collected CUDA/API trace for N=65,536, D=128, Q=32; kernel time split scoring 49.4%, Top-K 30.5%, normalization 20.1%.
- [13_transfer_profile_document_bench](../screenshots/v2/13_transfer_profile_document_bench.webp): Nsight Systems transfer stats: H2D 99.9% of copy time; Nsight Compute counter access denied. TF-IDF 28-document test passes all five modes; serial CPU fastest.