"""Distribution-shift test. The inputs are standardised and projected on their first principal
component (PC1). Training uses the lower 80% of PC1 (90% of it for fitting, 10% held out as the
in-distribution test set); near shift = the upper 20% of PC1; far shift = in-distribution test inputs
scaled by 5 (in standardised units). Every method is tuned with the same validation procedure as in
bench.py, inside the in-distribution training part.
Reports the AUROC of the predictive standard deviation (in-distribution vs shifted), the NLL and RMSE
on the near-shift points, and, for GP models, the fraction of points with k(Z, g(x)) = 0 exactly.

python ood.py --data_dir ../data --datasets boston --methods an256d_nolam due --splits 0 1 2 --out ood.jsonl
"""
import argparse, json, os
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from bench import FILES, run_select, SPECS
from acdkl import pick_device


def auroc(s_in, s_out):
    return float(roc_auc_score(np.r_[np.zeros(len(s_in)), np.ones(len(s_out))], np.r_[s_in, s_out]))


def load_all(data_dir, name):
    d = os.path.join(data_dir, "splits", FILES[name])
    a = np.loadtxt(os.path.join(data_dir, FILES[name] + ".txt"))
    fi = np.loadtxt(os.path.join(d, "index_features.txt")).astype(int)
    ti = int(np.loadtxt(os.path.join(d, "index_target.txt")))
    return a[:, fi], a[:, ti]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert len(a.splits) <= 3, "at most three splits (seeds) per experiment"
    dev = pick_device(a.device)
    torch.set_num_threads(a.threads)
    done = set()
    if os.path.exists(a.out):  # resume: skip (data set, method, split) triples already in the output file
        for l in open(a.out):
            try:
                r = json.loads(l); done.add((r["dataset"], r["method"], r["split"]))
            except (ValueError, KeyError):
                pass
    for ds in a.datasets:
        X, y = load_all(a.data_dir, ds)
        Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
        pc1 = Xs @ np.linalg.svd(Xs, full_matrices=False)[2][0]
        cut = np.quantile(pc1, 0.8)
        near = np.where(pc1 > cut)[0]
        for m in a.methods:
            for s in a.splits:
                if (ds, m, s) in done:
                    continue
                ind = np.random.RandomState(s).permutation(np.where(pc1 <= cut)[0])
                nt = int(0.1 * len(ind))
                te, tr = ind[:nt], ind[nt:]
                r, model, (Xtr, Xte, xm, xs) = run_select(X, y, tr, te, m, s, dev, a.iters, ds)
                ym, ysd = y[tr].mean(), y[tr].std()
                T = lambda z: torch.as_tensor((z - xm) / xs, dtype=Xtr.dtype, device=Xtr.device)
                mu_n, v_n, K_n = model.predict(T(X[near]))
                _, v_in, K_in = model.predict(Xte)
                _, v_far, K_far = model.predict(5 * Xte)
                mu_n = mu_n.cpu().double().numpy() * ysd + ym
                vn = v_n.cpu().double().numpy() * ysd ** 2
                yn = y[near]
                sd = lambda v: v.sqrt().cpu().double().numpy()
                r.update(dataset=ds, method=m, split=s, device=dev.type,
                         auroc_near=auroc(sd(v_in), sd(v_n)), auroc_far=auroc(sd(v_in), sd(v_far)),
                         near_rmse=float(np.sqrt(np.mean((mu_n - yn) ** 2))),
                         near_nll=float(np.mean(0.5 * np.log(2 * np.pi * vn) + 0.5 * (yn - mu_n) ** 2 / vn)))
                if K_in is not None:
                    zero = lambda K: float((K.abs() < 1e-12).all(0).float().mean())
                    r.update(prior_frac_in=zero(K_in), prior_frac_near=zero(K_n), prior_frac_far=zero(K_far))
                with torch.no_grad():  # empirical bi-Lipschitz ratios of the extractor on training pairs
                    if hasattr(model, "g"):
                        i = torch.randint(0, len(Xtr), (2000,)); j = torch.randint(0, len(Xtr), (2000,))
                        dx = (Xtr[i] - Xtr[j]).norm(dim=1); keep = dx > 1e-9
                        dh = (model.g(Xtr[i]) - model.g(Xtr[j])).norm(dim=1)
                        ratio = (dh[keep] / dx[keep]).cpu().numpy()
                        r.update(lip_lo=float(ratio.min()), lip_hi=float(ratio.max()))
                    # Theorem 2(c): sufficient input-space condition delta(x) >= rho / mu_g for exact reversion
                    if getattr(model, "Xu", None) is not None and type(model.g).__name__ == "ResSNFeatures" \
                            and model.k.kind == "wendland":
                        g = model.g; dd = Xtr.shape[1]
                        I = torch.eye(dd, dtype=Xtr.dtype, device=Xtr.device)
                        W0 = (g.inp(I) - g.inp(torch.zeros_like(I))).T          # w x d effective first layer
                        smin = float(torch.linalg.svdvals(W0).min()) if W0.shape[0] >= dd else 0.0
                        mu_g = smin * (1 - 0.9) ** len(g.blocks)
                        rho = float(model.k.ls.max())
                        delta = torch.cdist(5 * Xte, model.Xu).min(1).values
                        r.update(mu_g=mu_g, rho=rho, delta_far_max=float(delta.max()),
                                 thm2c_frac_far=float((delta >= rho / mu_g).float().mean()) if mu_g > 0 else 0.0)
                line = json.dumps(r)
                print(line, flush=True)
                with open(a.out, "a") as f:
                    f.write(line + "\n")
