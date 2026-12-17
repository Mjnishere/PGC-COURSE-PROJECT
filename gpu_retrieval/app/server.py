"""Local demonstration API for the native C++/CUDA retrieval engines."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODES = {"serial", "openmp", "custom", "thrust", "cublas"}
GPU_MODES = {"custom", "thrust", "cublas"}
ENCODER = os.environ.get("PGC_ENCODER", "semantic")
DATASET = Path(os.environ.get("PGC_DATASET", str(ROOT / "data/documents.jsonl"))).resolve()
MODEL = os.environ.get("PGC_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LOCK = threading.RLock()
STATE = {"documents": None, "vectors": None, "encoder": None, "workers": {}}


class Worker:
    def __init__(self, binary: Path, vectors: np.ndarray):
        self.proc = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=None, cwd=ROOT, bufsize=0)
        try:
            self.load_ms = self.request(f"LOAD {len(vectors)} {vectors.shape[1]}", vectors)["load_ms"]
        except Exception:
            self.close()
            raise

    def request(self, head: str, matrix: np.ndarray):
        data = np.ascontiguousarray(matrix, dtype="<f4")
        if not np.isfinite(data).all():
            raise ValueError("non-finite embedding")
        if self.proc.poll() is not None:
            raise RuntimeError("native worker has stopped; check server terminal")
        try:
            # Use a buffered write/loop: raw pipe writes can be partial.
            payload = head.encode("ascii") + b"\n" + data.tobytes()
            pending = memoryview(payload)
            while pending:
                n = self.proc.stdin.write(pending)
                if not n:
                    raise RuntimeError("worker input pipe closed")
                pending = pending[n:]
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("native worker failed; see server terminal")
            return json.loads(line)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"native worker communication failed: {exc}") from exc

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"QUIT\n")
                self.proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()


def initialize():
    if STATE["vectors"] is not None:
        return
    docs = []
    with DATASET.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                doc = json.loads(line)
                if not isinstance(doc.get("title"), str) or not isinstance(doc.get("text"), str):
                    raise RuntimeError("each JSONL document needs string title and text fields")
                docs.append({"title": doc["title"], "text": doc["text"]})
    if not 1 <= len(docs) <= 50_000:
        raise RuntimeError("dataset must contain 1..50000 documents")
    texts = [doc["title"] + ". " + doc["text"] for doc in docs]
    if ENCODER == "semantic":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("install requirements.txt for semantic embeddings, or set PGC_ENCODER=tfidf for offline testing") from exc
        # CPU encoding deliberately separates model inference from GPU retrieval.
        encoder = SentenceTransformer(MODEL, device="cpu")
        vectors = encoder.encode(texts, batch_size=32, convert_to_numpy=True,
                                 normalize_embeddings=False, show_progress_bar=True)
    elif ENCODER == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        encoder = TfidfVectorizer(max_features=2048)
        vectors = encoder.fit_transform(texts).toarray()
    else:
        raise RuntimeError("PGC_ENCODER must be semantic or tfidf")
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all() or not vectors.shape[1]:
        raise RuntimeError("invalid corpus embeddings")
    STATE.update(documents=docs, encoder=encoder, vectors=vectors)


def query_vector(text):
    enc = STATE["encoder"]
    if ENCODER == "semantic":
        v = enc.encode([text], convert_to_numpy=True, normalize_embeddings=False)
    else:
        v = enc.transform([text]).toarray()
    return np.ascontiguousarray(v, dtype=np.float32)


def binaries():
    return {"cpu": (ROOT / "retrieval_cpu").is_file(), "gpu": (ROOT / "retrieval_gpu").is_file(),
            "bench_cpu": (ROOT / "bench_cpu").is_file(), "bench_gpu": (ROOT / "bench_gpu").is_file()}


@asynccontextmanager
async def lifespan(_app):
    yield
    with LOCK:
        for worker in STATE["workers"].values():
            worker.close()
        STATE["workers"].clear()


app = FastAPI(title="GPU Retrieval Pipeline", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=5, ge=1, le=32)
    mode: str = "custom"
    residency: str = "warm"


class BenchmarkRequest(BaseModel):
    N: int = Field(default=65536, ge=1, le=2_097_152)
    D: int = Field(default=128, ge=1, le=768)
    Q: int = Field(default=8, ge=1, le=512)
    K: int = Field(default=10, ge=1, le=32)
    reps: int = Field(default=3, ge=1, le=10)
    threads: int = Field(default=4, ge=1, le=64)
    engine: str = "gpu"


@app.get("/")
def home():
    return FileResponse(ROOT / "website/live.html")


@app.get("/analysis")
def analysis():
    return FileResponse(ROOT / "website/index.html")


@app.get("/api/status")
def status():
    return {"binaries": binaries(), "encoder": ENCODER, "model": MODEL if ENCODER == "semantic" else "TF-IDF (lexical)",
            "indexed": STATE["vectors"] is not None, "document_count": len(STATE["documents"] or []),
            "dimension": STATE["vectors"].shape[1] if STATE["vectors"] is not None else None}


@app.post("/api/search")
def search(req: SearchRequest):
    if req.mode not in MODES or req.residency not in {"cold", "warm"}:
        raise HTTPException(422, "invalid engine or residency")
    with LOCK:
        kind = "gpu" if req.mode in GPU_MODES else "cpu"
        binary = ROOT / f"retrieval_{kind}"
        if not binary.is_file():
            raise HTTPException(503, f"{binary.name} missing; run make {kind}")
        worker = None
        try:
            initialize()
            if req.k > len(STATE["documents"]):
                raise HTTPException(422, f"K must not exceed the {len(STATE['documents'])} documents")
            begin = time.perf_counter()
            vector = query_vector(req.query)
            embed_ms = (time.perf_counter() - begin) * 1000
            start = time.perf_counter()
            reused = req.residency == "warm" and kind in STATE["workers"]
            if reused:
                worker = STATE["workers"][kind]
                load_ms = 0.0
            else:
                worker = Worker(binary, STATE["vectors"])
                load_ms = worker.load_ms
                if req.residency == "warm":
                    STATE["workers"][kind] = worker
            payload = worker.request(f"QUERY 1 {req.k} {req.mode}", vector)
            request_ms = (time.perf_counter() - start) * 1000
            results = [{**STATE["documents"][item["id"]], **item} for item in payload["results"][0]]
            return {"results": results, "mode": req.mode, "residency": req.residency,
                    "index_reused": reused, "load_ms": load_ms, "query_ms": payload["query_ms"],
                    "embedding_ms": embed_ms, "request_ms": request_ms, "stages": payload["stages"],
                    "dimension": vector.shape[1], "corpus_size": len(STATE["documents"]), "encoder": ENCODER}
        except HTTPException:
            raise
        except Exception as exc:
            if worker is not None and STATE["workers"].get(kind) is worker:
                STATE["workers"].pop(kind).close()
            raise HTTPException(503, str(exc)) from exc
        finally:
            if req.residency == "cold" and worker is not None:
                worker.close()


@app.post("/api/benchmark")
def benchmark(req: BenchmarkRequest):
    if req.K > req.N or req.engine not in {"cpu", "gpu"}:
        raise HTTPException(422, "K must be <= N and engine must be cpu or gpu")
    # Interactive UI limits avoid accidentally launching enormous jobs.
    if req.N * req.D > 70_000_000 or req.N * req.D * req.Q > 2_200_000_000:
        raise HTTPException(422, "interactive workload too large; use command-line sweeps for large experiments")
    binary = ROOT / f"bench_{req.engine}"
    if not binary.is_file():
        raise HTTPException(503, f"{binary.name} missing; run make {req.engine}")
    args = [str(binary), "--N", str(req.N), "--D", str(req.D), "--Q", str(req.Q), "--K", str(req.K),
            "--reps", str(req.reps), "--threads", str(req.threads), "--csv"]
    if req.engine == "gpu":
        args.append("--extended")
    with LOCK:
        try:
            result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=300, check=True)
            rows = list(csv.DictReader(io.StringIO(result.stdout)))
            if not rows or any(row.get("valid") != "1" for row in rows):
                raise RuntimeError("benchmark returned invalid results")
            return {"rows": rows, "config": req.model_dump() if hasattr(req, "model_dump") else req.dict()}
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(504, "benchmark exceeded 5 minutes; choose smaller dimensions") from exc
        except subprocess.CalledProcessError as exc:
            raise HTTPException(500, (exc.stderr or "benchmark correctness check failed")[-2000:]) from exc
        except Exception as exc:
            raise HTTPException(500, str(exc)) from exc
