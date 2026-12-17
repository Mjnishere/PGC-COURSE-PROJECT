#!/usr/bin/env python3
"""Download the public BEIR SciFact corpus and queries (optional).
Source: https://huggingface.co/datasets/BeIR/scifact
Dataset card states CC BY-SA 4.0. Data are not redistributed in this code bundle.
"""
import json
from pathlib import Path
try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit("Install the optional dependency: pip install datasets")
root=Path(__file__).resolve().parents[1]/"data"
root.mkdir(exist_ok=True)
for config, filename in [("corpus","scifact_documents.jsonl"),("queries","scifact_queries.jsonl")]:
    ds=load_dataset("BeIR/scifact",config,split=config)
    target=root/filename
    with target.open("w",encoding="utf-8") as f:
        for row in ds:
            obj={"source_id":str(row.get("_id","")),"text":row["text"]}
            if config=="corpus":obj["title"]=row.get("title") or "Untitled"
            f.write(json.dumps(obj,ensure_ascii=False)+"\n")
    print(f"Saved {len(ds)} {config} records to {target}")
(root/"SCIFACT_SOURCE.txt").write_text("Source: https://huggingface.co/datasets/BeIR/scifact\nDataset card license: CC BY-SA 4.0\nConverted only to JSONL; source IDs retained. Cite original SciFact and BEIR authors as directed by dataset card.\n")
