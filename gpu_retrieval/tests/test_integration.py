import csv
import io
import json
import os
from pathlib import Path
import subprocess
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
os.environ["PGC_ENCODER"]="tfidf"
os.environ["OMP_NUM_THREADS"]="4"

class NativeTests(unittest.TestCase):
    def test_benchmark(self):
        out=subprocess.run([str(ROOT/"bench_cpu"),"--N","257","--D","37","--Q","1","--K","32","--reps","2","--threads","4","--csv"],capture_output=True,text=True,check=True)
        rows=list(csv.DictReader(io.StringIO(out.stdout)))
        self.assertEqual(len(rows),2)
        self.assertTrue(all(r["valid"]=="1" and float(r["recall"])==1 for r in rows))
    def test_bad_args(self):
        for args in (["--N","3","--K","4"],["--Q","0"],["--reps","0"],["--D","abc"],["--K"],["--N","-1"]):
            with self.subTest(args=args):
                p=subprocess.run([str(ROOT/"bench_cpu"),*args],capture_output=True)
                self.assertNotEqual(p.returncode,0)
    def test_persistent_worker(self):
        from app.server import Worker
        w=Worker(ROOT/"retrieval_cpu",np.array([[1,0],[0,1],[-1,0],[1,0]],dtype=np.float32))
        try:
            q=np.array([[1,0],[0,1]],dtype=np.float32)
            a=w.request("QUERY 2 2 serial",q)
            b=w.request("QUERY 2 2 openmp",q)
            self.assertEqual(a["results"],b["results"])
            self.assertEqual([x["id"] for x in a["results"][0]],[0,3])
            self.assertEqual(a["results"][1][0]["id"],1)
        finally:w.close()

class ApiTests(unittest.TestCase):
    def test_search_benchmark(self):
        from app.server import app
        from fastapi.testclient import TestClient
        with TestClient(app) as client:
            self.assertEqual(client.get("/").status_code,200)
            self.assertEqual(client.get("/analysis").status_code,200)
            self.assertEqual(client.get("/api/status").json()["encoder"],"tfidf")
            body={"query":"GPU memory coalescing","k":3,"mode":"openmp","residency":"warm"}
            first=client.post("/api/search",json=body)
            self.assertEqual(first.status_code,200,first.text)
            self.assertFalse(first.json()["index_reused"])
            second=client.post("/api/search",json=body)
            self.assertTrue(second.json()["index_reused"])
            self.assertEqual(second.json()["load_ms"],0)
            self.assertEqual(first.json()["results"],second.json()["results"])
            cold=client.post("/api/search",json={**body,"residency":"cold"})
            self.assertFalse(cold.json()["index_reused"])
            self.assertEqual(cold.json()["results"],first.json()["results"])
            bad=client.post("/api/search",json={**body,"k":32})
            self.assertEqual(bad.status_code,422)
            bench=client.post("/api/benchmark",json={"N":257,"D":33,"Q":2,"K":10,"threads":4,"reps":1,"engine":"cpu"})
            self.assertEqual(bench.status_code,200,bench.text)
            self.assertTrue(all(r["valid"]=="1" for r in bench.json()["rows"]))

if __name__=="__main__":unittest.main()
