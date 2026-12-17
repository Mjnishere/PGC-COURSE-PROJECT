#!/usr/bin/env python3
"""CPU-only retrieval demo using the project's real native retrieval_cpu worker.
Run from gpu_retrieval/ after 'make cpu', or pass --worker /path/to/retrieval_cpu.
No NumPy, PyTorch, CUDA, or web server required.
"""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", default="./retrieval_cpu")
    args = parser.parse_args()
    worker = Path(args.worker).resolve()
    if not worker.is_file():
        parser.error(f"{worker} not found. Build the CPU target first (make cpu).")
    corpus = [(3.0, 4.0), (1.0, 0.0), (0.0, 5.0), (-3.0, -4.0), (0.0, 0.0)]
    query = (3.0, 4.0)
    def packed(values):
        return struct.pack(f"<{len(values)}f", *values)
    payload = b"LOAD 5 2\n" + packed([x for row in corpus for x in row])
    for mode in ("serial", "openmp"):
        payload += f"QUERY 1 3 {mode}\n".encode() + packed(query)
    payload += b"QUIT\n"
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    run = subprocess.run([str(worker)], input=payload, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, env=env, check=True)
    records = [json.loads(line) for line in run.stdout.splitlines()]
    if len(records) != 3 or not all(r.get("ok") for r in records):
        raise RuntimeError("Unexpected response from native worker")
    print("Corpus IDs and vectors:")
    for i, v in enumerate(corpus):
        print(f"  {i}: {v}")
    print(f"Query: {query}; K=3; load={records[0]['load_ms']:.3f} ms")
    for mode, reply in zip(("serial", "openmp"), records[1:]):
        ranked = reply["results"][0]
        print(f"\n{mode.upper()} actual native result:")
        for rank, hit in enumerate(ranked, 1):
            print(f"  {rank}. ID={hit['id']} vector={corpus[hit['id']]} cosine={hit['score']:.6f}")
        if [h["id"] for h in ranked] != [0, 2, 1] or not all(
            math.isclose(h["score"], want, abs_tol=2e-5)
            for h, want in zip(ranked, (1.0, .8, .6))
        ):
            raise RuntimeError("Unexpected IDs or cosine values")
        print(f"  Native query time: {reply['query_ms']:.3f} ms")
    print("\nPASS: both modes returned expected ranked IDs and scores.")
if __name__ == "__main__":
    main()
