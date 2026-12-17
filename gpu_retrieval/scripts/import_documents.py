#!/usr/bin/env python3
"""Convert a real local CSV or JSONL document corpus to the demo's JSONL schema."""
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("input",type=Path)
p.add_argument("--output",type=Path,default=Path("data/custom_documents.jsonl"))
p.add_argument("--title-column",default="title")
p.add_argument("--text-column",default="text")
p.add_argument("--limit",type=int,default=50000)
a=p.parse_args()
if not 1<=a.limit<=50000:raise SystemExit("limit must be 1..50000")
if a.input.resolve()==a.output.resolve():raise SystemExit("choose a different output")
with a.input.open(encoding="utf-8-sig",newline="") as f:
    if a.input.suffix.lower()==".csv":source=csv.DictReader(f)
    elif a.input.suffix.lower()==".jsonl":source=(json.loads(line) for line in f if line.strip())
    else:raise SystemExit("input must be CSV or JSONL")
    docs=[]
    for i,row in enumerate(source):
        title=row.get(a.title_column) or f"Document {i+1}"
        text=row.get(a.text_column)
        if not isinstance(text,str) or not text.strip():continue
        docs.append({"title":str(title),"text":text.strip()})
        if len(docs)>=a.limit:break
if not docs:raise SystemExit("no usable documents found; check the column names")
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open("w",encoding="utf-8") as f:
    for doc in docs:f.write(json.dumps(doc,ensure_ascii=False)+"\n")
print(f"Wrote {len(docs)} documents to {a.output}")
