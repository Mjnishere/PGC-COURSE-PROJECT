#!/usr/bin/env python3
"""Benchmark retrieval over actual document embeddings using the persistent native workers."""
import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app import server

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--queries",type=Path,help="JSONL with text fields (e.g. data/scifact_queries.jsonl)")
p.add_argument("--Q",type=int,default=16)
p.add_argument("--K",type=int,default=5)
p.add_argument("--reps",type=int,default=3)
p.add_argument("--cpu-only",action="store_true")
p.add_argument("--output",type=Path,default=ROOT/"results_v2/real_documents.csv")
a=p.parse_args()
if not 1<=a.Q<=512 or not 1<=a.K<=32 or not 1<=a.reps<=20:raise SystemExit("invalid Q/K/reps")
server.initialize()
C=server.STATE["vectors"];enc=server.STATE["encoder"]
if a.K>len(C):raise SystemExit("K exceeds corpus size")
if a.queries:
    with a.queries.open(encoding="utf-8") as source:
        queries=[json.loads(l)["text"] for l in source if l.strip()][:a.Q]
else:
    queries=["How can coalesced memory improve GPU speed?","Why does shared memory tiling help matrix multiplication?",
             "How do I choose the highest similarity vectors efficiently?","What is the impact of host-device transfer?",
             "How is an embedding used for information retrieval?","How can OpenMP exploit CPU cores?"][:a.Q]
if not queries:raise SystemExit("no query texts")
begin=time.perf_counter()
if server.ENCODER=="semantic":Q=np.asarray(enc.encode(queries,convert_to_numpy=True,normalize_embeddings=False),dtype=np.float32)
else:Q=np.asarray(enc.transform(queries).toarray(),dtype=np.float32)
encoding_ms=(time.perf_counter()-begin)*1000
# Independent NumPy double-precision exhaustive ground truth (not relevance labels).
def norm(x):
    z=x.astype(np.float64);return z/np.sqrt(np.sum(z*z,axis=1,keepdims=True)+1e-12)
S=norm(Q)@norm(C).T
ref=np.argsort(-S,axis=1,kind="stable")[:,:a.K]
ref_scores=np.take_along_axis(S,ref,axis=1)
def check(data):
    ids=np.array([[x["id"] for x in row] for row in data["results"]],dtype=int)
    vals=np.array([[x["score"] for x in row] for row in data["results"]])
    if ids.shape!=ref.shape or np.any(ids<0) or np.any(ids>=len(C)):
        raise RuntimeError("invalid result IDs")
    if any(len(set(row))!=a.K for row in ids) or np.any(np.diff(vals,axis=1)>0):raise RuntimeError("duplicates or unsorted result")
    actual=np.take_along_axis(S,ids,axis=1)
    if not np.allclose(vals,actual,rtol=0,atol=2e-5) or not np.allclose(vals,ref_scores,rtol=0,atol=2e-5):raise RuntimeError("retrieval correctness check failed")
    return sum(len(set(x)&set(y)) for x,y in zip(ids,ref))/(len(Q)*a.K)
rows=[]
modes=["serial","openmp"]+([] if a.cpu_only else ["custom","thrust","cublas"])
for mode in modes:
    kind="gpu" if mode in server.GPU_MODES else "cpu"
    binary=ROOT/f"retrieval_{kind}"
    if not binary.exists():raise SystemExit(f"build {binary.name} first")
    # Measure native corpus load and query separately. IPC and process startup
    # are intentionally excluded; compare with UI request time for that cost.
    cold=[];warm=[];load=[];recalls=[]
    for _ in range(a.reps):
        worker=server.Worker(binary,C)
        try:
            result=worker.request(f"QUERY {len(Q)} {a.K} {mode}",Q)
            recalls.append(check(result));load.append(worker.load_ms);cold.append(worker.load_ms+result["query_ms"])
        finally:worker.close()
    worker=server.Worker(binary,C)
    try:
        check(worker.request(f"QUERY {len(Q)} {a.K} {mode}",Q))
        for _ in range(a.reps):
            result=worker.request(f"QUERY {len(Q)} {a.K} {mode}",Q);recalls.append(check(result));warm.append(result["query_ms"])
    finally:worker.close()
    row={"mode":mode,"encoder":server.ENCODER,"data":str(server.DATASET.name),"N":len(C),"D":C.shape[1],"Q":len(Q),"K":a.K,
         "encoding_ms":round(encoding_ms,4),"load_median_ms":round(float(np.median(load)),4),
         "cold_load_plus_query_ms":round(float(np.median(cold)),4),"warm_query_ms":round(float(np.median(warm)),4),
         "cold_min_ms":round(min(cold),4),"cold_max_ms":round(max(cold),4),"warm_min_ms":round(min(warm),4),"warm_max_ms":round(max(warm),4),
         "min_exact_id_recall":min(recalls),"valid":1}
    rows.append(row);print(row)
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
print(f"Saved {a.output}; recall is engine agreement with exhaustive vector search, not semantic relevance recall.")
