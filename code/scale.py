"""Memory and time scaling with mini-batch size B and number of inducing points M (GPU study).
For each method and (B, M) it trains for `iters` steps on split 0 of a data set and records the peak
allocated memory on CUDA (or the device-independent estimate on CPU/MPS) and the time per step.

python scale.py --data_dir ../data --dataset protein --methods an256d_nolam svdkl due sngp de --out scale.jsonl
"""
import argparse, json, time
import numpy as np
import torch
from bench import load, build, SPECS
from acdkl import pick_device, default_dtype, n_params, train_memory_bytes, train_memory_bytes_unique

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--dataset", default="protein")
ap.add_argument("--methods", nargs="+", default=["rcdkl", "svdkl", "due", "sngp", "de"])
ap.add_argument("--batch", nargs="+", type=int, default=[256, 1024, 4096])
ap.add_argument("--inducing", nargs="+", type=int, default=[32, 64, 128, 256])
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--device", default="auto")
ap.add_argument("--out", required=True)
ap.add_argument("--recompute", action="store_true", help="use the memory-saving Wendland kernel (acdkl.RECOMPUTE)")
a = ap.parse_args()
if a.recompute:
    import acdkl
    acdkl.RECOMPUTE = True
dev = pick_device(a.device)
dt = default_dtype(dev)
X, y, tr, _ = load(a.data_dir, a.dataset, 0)
Xtr = torch.as_tensor((X[tr] - X[tr].mean(0)) / (X[tr].std(0) + 1e-8), dtype=dt, device=dev)
ytr = torch.as_tensor((y[tr] - y[tr].mean()) / y[tr].std(), dtype=dt, device=dev)
N = len(tr)
for m in a.methods:
    base = dict(SPECS[m][0], **SPECS[m][1][1])  # middle configuration of the grid
    Ms = a.inducing if "M" in base else [None]
    for M in Ms:
        for B in a.batch:
            cfg = dict(base, M=M) if M else base
            torch.manual_seed(0)
            model = build(cfg, Xtr, a.dataset, dt, dev)
            opt = torch.optim.Adam(model.parameters(), lr=0.01)
            est = train_memory_bytes(model, Xtr[:B], ytr[:B], N)
            est_u = train_memory_bytes_unique(model, Xtr[:B], ytr[:B], N)
            def step():
                bi = torch.randint(0, N, (B,), device=dev)
                opt.zero_grad()
                model.loss(Xtr[bi], ytr[bi], N).backward()
                opt.step()
            if dev.type == "cuda":
                (Xtr[:2] @ Xtr[:2].T).sum().item()  # cuBLAS workspace goes into the baseline
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                base_mem = torch.cuda.memory_allocated()
            for _ in range(5):  # warm-up steps (also allocate the Adam moments, which the peak includes)
                step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(a.iters):
                step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            r = dict(method=m, recompute=a.recompute, M=M, B=B, params=n_params(model), est_kb=est / 1024, est_unique_kb=est_u / 1024,
                     step_ms=1000 * (time.time() - t0) / a.iters, device=dev.type, dtype=str(dt))
            if dev.type == "cuda":
                r.update(peak_kb=(torch.cuda.max_memory_allocated() - base_mem) / 1024,
                         gpu=torch.cuda.get_device_name())
            print(json.dumps(r), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            del model, opt
