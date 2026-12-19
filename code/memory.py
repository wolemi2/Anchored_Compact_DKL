"""Training memory per step (each saved storage counted once) and parameter count for every
(data set, method) in a bench.py output, using the configuration that the selection chose.
python memory.py --data_dir ../data --bench ../results/bench.jsonl --out ../results/memory.jsonl
"""
import argparse, json
import torch
from bench import load, build
from acdkl import default_dtype, n_params, train_memory_bytes_unique

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--bench", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--recompute", action="store_true", help="measure the memory-saving Wendland kernel (acdkl.RECOMPUTE)")
a = ap.parse_args()
if a.recompute:
    import acdkl
    acdkl.RECOMPUTE = True
dev = torch.device("cpu"); dt = default_dtype(dev)
seen = set()
with open(a.out, "w") as f:
    for p in a.bench:
        for l in open(p):
            r = json.loads(l)
            key = (r["dataset"], r["method"], json.dumps(r["chosen"], sort_keys=True))
            if key in seen:
                continue
            seen.add(key)
            X, y, tr, _ = load(a.data_dir, r["dataset"], 0)
            Xtr = torch.as_tensor((X[tr] - X[tr].mean(0)) / (X[tr].std(0) + 1e-8), dtype=dt)
            ytr = torch.as_tensor((y[tr] - y[tr].mean()) / y[tr].std(), dtype=dt)
            torch.manual_seed(0)
            model = build(r["chosen"], Xtr, r["dataset"], dt, dev)
            B = min(512, len(tr))
            out = dict(dataset=r["dataset"], method=r["method"], chosen=r["chosen"], params=n_params(model),
                       mem_unique_kb=train_memory_bytes_unique(model, Xtr[:B], ytr[:B], len(tr)) / 1024)
            f.write(json.dumps(out) + "\n")
            print(json.dumps(out), flush=True)
