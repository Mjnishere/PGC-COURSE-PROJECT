#!/usr/bin/env python3
"""Read v2 benchmark CSVs; never overwrite v1 evidence."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument("--directory",type=Path,default=Path("results_v2"))
args=p.parse_args()
d=args.directory
if not d.is_dir():
    raise SystemExit("No v2 benchmark directory found; run scripts/sweep.sh")
summaries=[]
for axis in ("N","K","D","Q","B"):
    path=d/f"sweep_{axis}.csv"
    if not path.exists():
        continue
    rows=list(csv.DictReader(path.open()))
    if any(r.get("valid")!="1" for r in rows):
        raise SystemExit(f"Invalid benchmark entry in {path}")
    groups=defaultdict(list)
    for r in rows: groups[r["impl"]].append((int(r[axis]),float(r["total_ms"]),float(r["min_ms"]),float(r["max_ms"])))
    fig,ax=plt.subplots(figsize=(9,5))
    for name,pts in groups.items():
        pts.sort();x,y,lo,hi=zip(*pts)
        ax.errorbar(x,y,yerr=[[max(0,a-b) for a,b in zip(y,lo)],[max(0,b-a) for a,b in zip(y,hi)]],marker="o",capsize=2,label=name)
    ax.set_xlabel(axis);ax.set_ylabel("Median native wall time (ms)");ax.set_yscale("log")
    if axis in {"N","Q","B"}:ax.set_xscale("log",base=2)
    ax.grid(alpha=.3);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(d/f"sweep_{axis}.png",dpi=150);plt.close(fig)
    summaries.append(f"\n## Sweep {axis}\n\n| {axis} | Engine | Median ms | Min ms | Max ms | Exact-ID recall | Valid |\n|---:|---|---:|---:|---:|---:|---:|")
    for r in rows:
        summaries.append(f"| {r[axis]} | {r['impl']} | {r['total_ms']} | {r['min_ms']} | {r['max_ms']} | {r['recall']} | {r['valid']} |")
if not summaries:raise SystemExit("No v2 sweeps found")
(d/"summary.md").write_text("# V2 benchmark results\nMeasured median wall-clock time and min/max sample range. Cold and warm are different workloads.\n"+"\n".join(summaries)+"\n")
