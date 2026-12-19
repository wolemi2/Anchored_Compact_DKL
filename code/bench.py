"""UCI benchmark with the standard splits of Hernandez-Lobato and Adams (2015) / Gal and Ghahramani (2016).

Selection procedure (identical budget for every method): 10% of each training split is held out,
each configuration in the method's grid is fitted on the rest and scored by validation NLL, the best
configuration is refitted on the whole training split and evaluated once on the test split.

python bench.py --data_dir ../data --datasets boston --methods an256d_nolam svdkl --splits 6 7 8 --out res.jsonl
"""
import argparse, json, math, os, time
import numpy as np
import torch
from acdkl import (SVDKL, SNGP, DeepEnsemble, Kernel, SEPARABLE, ResSNFeatures, MLPFeatures, Identity,
                   pick_device, default_dtype, n_params, train_memory_bytes, renyi_entropy)

FILES = {"boston": "bostonHousing", "concrete": "concrete", "energy": "energy", "kin8nm": "kin8nm",
         "naval": "naval-propulsion-plant", "power": "power-plant", "protein": "protein-tertiary-structure",
         "wine": "wine-quality-red", "yacht": "yacht"}
LR_GRID = [{"lr": 0.003}, {"lr": 0.01}, {"lr": 0.03}]
# RC-DKL grid: the penalty weight and the data term (predictive log-likelihood or ELBO) are selected together.
RC_GRID = [{"objective": "pll", "lam": 0.01}, {"objective": "pll", "lam": 0.03}, {"objective": "elbo", "lam": 0.01}]
LAM_GRID = [{"lam": 0.01}, {"lam": 0.03}, {"lam": 0.1}]

# name: (base spec, grid). Every grid has three configurations, chosen on held-out training data.
SPECS = {
    "svgp":   ({"family": "svgp", "feat": "id", "kernel": "rbf", "M": 64, "objective": "elbo"}, LR_GRID),
    "svdkl":  ({"family": "svgp", "feat": "mlp", "kernel": "rbf", "M": 64, "objective": "elbo"}, LR_GRID),
    "ppgpr":  ({"family": "svgp", "feat": "mlp", "kernel": "rbf", "M": 64, "objective": "pll"}, LR_GRID),
    "due":    ({"family": "svgp", "feat": "res64", "kernel": "rbf", "M": 64, "objective": "elbo"}, LR_GRID),
    "sngp":   ({"family": "sngp", "feat": "res64"}, LR_GRID),
    "de":     ({"family": "de"}, LR_GRID),
    "rcdkl":  ({"family": "svgp", "feat": "res16", "kernel": "wendland", "M": 32, "reg": "nys", "lr": 0.01}, RC_GRID),
}


def add_spec(name, base, grid):
    SPECS[name] = (base, grid)


# Ablations: each changes one component of RC-DKL and keeps a three-configuration grid.
_b = SPECS["rcdkl"][0]
add_spec("rc_nolam", dict(_b, lam=0.0), [{"objective": "pll"}, {"objective": "elbo"}, {"objective": "pll", "lr": 0.003}])
add_spec("rc_pllonly", dict(_b, objective="pll"), LAM_GRID)          # data term fixed to PLL
add_spec("rc_gram", dict(_b, reg="gram"), RC_GRID)                    # exact Gram matrix of a 128-point sub-batch
add_spec("rc_q3", dict(_b, q=3), RC_GRID)                             # Renyi order 3
add_spec("rc_rbf", dict(_b, kernel="rbf"), RC_GRID)                   # non-compact kernel
add_spec("rc_bohman", dict(_b, kernel="bohman"), RC_GRID)             # separable Bohman
add_spec("rc_tpow", dict(_b, kernel="tpow"), RC_GRID)                 # separable truncated power
add_spec("rc_mlp", dict(_b, feat="mlpw16"), RC_GRID)                  # no spectral normalisation
add_spec("svdkl_lam", dict(SPECS["svdkl"][0], reg="nys"), LAM_GRID)   # the penalty on SV-DKL (ELBO, lr 0.01)
add_spec("due_lam", dict(SPECS["due"][0], reg="nys"), LAM_GRID)       # the penalty on DUE (ELBO, lr 0.01)

# Confirmatory experiment on the unseen splits 3-5, fixed in advance from the development splits 0-2:
# lambda = 0.1 with the PLL data term, learning rate selected exactly as for the baselines.
_c = {"family": "svgp", "feat": "res16", "kernel": "wendland", "M": 32, "reg": "nys", "objective": "pll"}
add_spec("rcdkl_c", dict(_c, lam=0.1), LR_GRID)
add_spec("rc_c_nolam", dict(_c, lam=0.0), LR_GRID)

# Revision pilot (development splits 0-2 only): components aimed at the weaknesses seen on the
# confirmation splits, each with the confirmatory setting (PLL, lambda = 0.1) and the learning-rate grid.
add_spec("rv_h", dict(_c, lam=0.1, hetero=True), LR_GRID)                          # input-dependent noise
add_spec("rv_l", dict(_c, lam=0.1, mean="linear"), LR_GRID)                        # linear mean function
add_spec("rv_hl", dict(_c, lam=0.1, hetero=True, mean="linear"), LR_GRID)          # both
add_spec("rv_w", dict(_c, lam=0.1, feat="res32", M=64), LR_GRID)                   # wider extractor, more inducing points
add_spec("rv_hlw", dict(_c, lam=0.1, feat="res32", M=64, hetero=True, mean="linear"), LR_GRID)

# Matched-budget baselines (development pilot): every model at about the size of RC-DKL, i.e. width 16,
# M = 32 inducing points, 256 random features for SNGP, and ensemble members sized to RC-DKL's parameter count.
add_spec("svgp_s", dict(SPECS["svgp"][0], M=32), LR_GRID)
add_spec("svdkl_s", dict(SPECS["svdkl"][0], feat="mlpw16", M=32), LR_GRID)
add_spec("ppgpr_s", dict(SPECS["ppgpr"][0], feat="mlpw16", M=32), LR_GRID)
add_spec("due_s", dict(SPECS["due"][0], feat="res16", M=32), LR_GRID)
add_spec("sngp_s", dict(SPECS["sngp"][0], feat="res16", D=256), LR_GRID)
add_spec("de_s", dict(SPECS["de"][0], hidden="match"), LR_GRID)

# Inducing-point bottleneck (development pilot): with the same extractor, SNGP with 256 random features was far
# more accurate than RC-DKL with 32 inducing points. A mean-field q(u) lets RC-DKL use more inducing points;
# M = 64 keeps the parameter count of RC-DKL (2,467 against 2,387 on boston).
add_spec("rv_m64d", dict(_c, lam=0.1, M=64, cov="diag"), LR_GRID)
add_spec("rv_m128d", dict(_c, lam=0.1, M=128, cov="diag"), LR_GRID)
add_spec("rv_m64", dict(_c, lam=0.1, M=64), LR_GRID)

# Diagnosis: with the PLL data term the M = 32 learned inducing points leave much of the prior variance unexplained
# (normalised trace gap t/T of 0.4-0.7 on kin8nm, power, protein and wine), so the mean underfits. Anchored inducing
# points g(X_u), with X_u from k-means on the training inputs, cost no parameters and follow the data; the trace-gap
# term (weight tg) asks the inducing points to cover the mini-batch, which also tightens Theorem 2.
add_spec("an128d", dict(_c, lam=0.1, M=128, cov="diag", anchor="kmeans"), LR_GRID)
add_spec("an256d", dict(_c, lam=0.1, M=256, cov="diag", anchor="kmeans"), LR_GRID)
add_spec("rc_tg", dict(_c, lam=0.1, tg=1.0), LR_GRID)
add_spec("an128d_tg", dict(_c, lam=0.1, M=128, cov="diag", anchor="kmeans", tg=1.0), LR_GRID)
add_spec("an128d_elbo", dict(_c, lam=0.1, M=128, cov="diag", anchor="kmeans", objective="elbo"), LR_GRID)
add_spec("an128d_nolam", dict(_c, lam=0.0, M=128, cov="diag", anchor="kmeans"), LR_GRID)
add_spec("rc_elbo", dict(_c, lam=0.1, objective="elbo"), LR_GRID)   # the confirmatory model with the ELBO data term
add_spec("an128d_2s", dict(_c, lam=0.1, M=128, cov="diag", anchor="kmeans", kernel="wendland2"), LR_GRID)
add_spec("rc_2s", dict(_c, lam=0.1, kernel="wendland2"), LR_GRID)
add_spec("an256d_elbo", dict(_c, lam=0.1, M=256, cov="diag", anchor="kmeans", objective="elbo"), LR_GRID)
add_spec("an256d_elbo_2s", dict(_c, lam=0.1, M=256, cov="diag", anchor="kmeans", objective="elbo", kernel="wendland2"), LR_GRID)
add_spec("an256d_nolam", dict(_c, lam=0.0, M=256, cov="diag", anchor="kmeans"), LR_GRID)
add_spec("an256d_2s", dict(_c, lam=0.1, M=256, cov="diag", anchor="kmeans", kernel="wendland2"), LR_GRID)
add_spec("an256d_2s_nolam", dict(_c, lam=0.0, M=256, cov="diag", anchor="kmeans", kernel="wendland2"), LR_GRID)
# Capacity chosen on validation data instead of the learning rate (three configurations, as for every model):
# on small noisy sets 256 anchors overfit, and the slowest learning rate sometimes underfits after the refit.
M_GRID = [{"M": 64}, {"M": 128}, {"M": 256}]
add_spec("an_mgrid", dict(_c, lam=0.1, cov="diag", anchor="kmeans", lr=0.01), M_GRID)
add_spec("an_mgrid_nolam", dict(_c, lam=0.0, cov="diag", anchor="kmeans", lr=0.01), M_GRID)

# Ablations of the final model (an256d_nolam) on the development splits, one component changed at a time.
_f = dict(_c, lam=0.0, M=256, cov="diag", anchor="kmeans")
add_spec("ab_learnedZ", dict(_f, anchor=None), LR_GRID)              # 256 learned inducing points in feature space
add_spec("ab_elbo", dict(_f, objective="elbo"), LR_GRID)              # ELBO data term
add_spec("ab_rbf", dict(_f, kernel="rbf"), LR_GRID)                   # non-compact kernel
add_spec("ab_mlp", dict(_f, feat="mlpw16"), LR_GRID)                  # extractor without spectral normalisation
add_spec("ab_learnX", dict(_f, anchor="kmeans_learn"), LR_GRID)       # anchors learned in input space (k-means start)
# camera-ready (Dec 2026): matched anchors vs learned inducing points, and baselines without lr 0.03
add_spec("an64d_nolam", dict(_f, M=64), LR_GRID)                       # 64 anchors
add_spec("ab_learnedZ64", dict(_f, anchor=None, M=64), LR_GRID)        # 64 learned inducing points in feature space
LR_LO = [{"lr": 0.003}, {"lr": 0.01}]
add_spec("svdkl_lo", SPECS["svdkl"][0], LR_LO)                         # SV-DKL with lr 0.03 removed from the grid
add_spec("ppgpr_lo", SPECS["ppgpr"][0], LR_LO)                         # PPGPR with lr 0.03 removed from the grid


def load(data_dir, name, split):
    d = os.path.join(data_dir, "splits", FILES[name])
    a = np.loadtxt(os.path.join(data_dir, FILES[name] + ".txt"))
    fi = np.loadtxt(os.path.join(d, "index_features.txt")).astype(int)
    ti = int(np.loadtxt(os.path.join(d, "index_target.txt")))
    tr = np.loadtxt(os.path.join(d, f"index_train_{split}.txt")).astype(int)
    te = np.loadtxt(os.path.join(d, f"index_test_{split}.txt")).astype(int)
    return a[:, fi], a[:, ti], tr, te


def make_features(kind, d, ds):
    if kind == "id":
        return Identity(d)
    if kind == "mlp":
        return MLPFeatures(d, (64, 64), 8)
    if kind.startswith("res"):
        return ResSNFeatures(d, int(kind[3:]), 2)
    if kind.startswith("mlpw"):
        w = int(kind[4:]); return MLPFeatures(d, (w, w), w)
    raise ValueError(kind)


def rcdkl_params(d, w=16, L=2, M=32):
    """Trainable parameters of RC-DKL (extractor, inducing points, variational parameters, three scalars)."""
    return d * w + w + L * (2 * w * w + 2 * w) + M * w + M + M * (M + 1) // 2 + 3


def de_matched_hidden(d, K=5):
    """Hidden width of each ensemble member so that the ensemble has about as many parameters as RC-DKL."""
    return max(1, round((rcdkl_params(d) / K - 2) / (d + 3)))


def kmeans(X, M, iters=10):
    """Lloyd's algorithm in input space from a random start (uses the global seed set by fit_eval)."""
    C = X[torch.randperm(len(X))[:M]].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        for j in range(M):
            idx = a == j
            if idx.any():
                C[j] = X[idx].mean(0)
    return C


def build(cfg, Xtr, ds, dt, device):
    d = Xtr.shape[1]
    if cfg["family"] == "de":
        h = de_matched_hidden(d) if cfg.get("hidden") == "match" else (100 if ds == "protein" else 50)
        return DeepEnsemble(d, h).to(device=device, dtype=dt)
    g = make_features(cfg["feat"], d, ds).to(device=device, dtype=dt)
    if cfg["family"] == "sngp":
        return SNGP(g, D=cfg.get("D", 1024)).to(device=device, dtype=dt)
    with torch.no_grad():
        Z0 = g(Xtr[torch.randperm(len(Xtr))[: cfg["M"]]])
        h = g(Xtr[torch.randperm(len(Xtr))[:500]])
        med = torch.cdist(h, h).median().item()
    kk = cfg["kernel"]
    sep = kk in SEPARABLE
    kern = Kernel(g.out_dim, kk, ard=(cfg["feat"] == "id") or sep,
                  init_ls=max(med if kk in ("wendland", "wendland2") else med / 2, 1e-2))
    if sep:
        with torch.no_grad():
            tau = (h.max(0).values - h.min(0).values).clamp_min(1e-2).cpu()
            kern.raw_ls.copy_(torch.log(torch.expm1(tau)))
    M = min(cfg["M"], len(Xtr)) if cfg.get("anchor") else cfg["M"]  # at most one anchor per training point
    return SVDKL(g, kern, M, cfg.get("objective", "elbo"), cfg.get("lam", 0.0), cfg.get("q", 2),
                 Z_init=Z0.cpu(), detach=cfg.get("detach", False),
                 reg=cfg.get("reg", "gram"), sub=cfg.get("sub", 128), hetero=cfg.get("hetero", False),
                 mean=cfg.get("mean"), din=d, cov=cfg.get("cov", "full"), tg=cfg.get("tg", 0.0),
                 anchors=(kmeans(Xtr, M).cpu() if cfg.get("anchor") else None),
                 learn_anchors=(cfg.get("anchor") == "kmeans_learn")).to(device=device, dtype=dt)


def fit_eval(X, y, tr, te, cfg, seed, device, iters, ds):
    torch.manual_seed(seed); np.random.seed(seed)
    dt = default_dtype(device)
    xm, xs = X[tr].mean(0), X[tr].std(0) + 1e-8
    ym, ys = y[tr].mean(), y[tr].std()
    T = lambda a: torch.as_tensor(a, dtype=dt, device=device)
    Xtr, Xte, ytr = T((X[tr] - xm) / xs), T((X[te] - xm) / xs), T((y[tr] - ym) / ys)
    if device.type == "cuda":  # measured peak memory of this fit, above the resident data
        (Xtr[:2] @ Xtr[:2].T).sum().item()  # allocates the cuBLAS workspace now, so it sits in the baseline
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        cuda_base = torch.cuda.memory_allocated()
    model = build(cfg, Xtr, ds, dt, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 0.01))
    N = len(tr); B = min(512, N)
    mem = train_memory_bytes(model, Xtr[:B], ytr[:B], N)
    t0 = time.time()
    for _ in range(iters):
        bi = torch.randint(0, N, (B,), device=device)
        opt.zero_grad()
        model.loss(Xtr[bi], ytr[bi], N).backward()
        opt.step()
    if isinstance(model, SNGP):
        model.fit_posterior(Xtr)
    if device.type == "cuda":
        torch.cuda.synchronize()
    tt = time.time() - t0
    model.eval()
    mu, var, Kux = model.predict(Xte)
    mu = mu.cpu().double().numpy() * ys + ym
    var = var.cpu().double().numpy() * ys ** 2
    yt = y[te]
    out = dict(rmse=float(np.sqrt(np.mean((mu - yt) ** 2))),
               nll=float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * (yt - mu) ** 2 / var)),
               params=n_params(model), mem_kb=mem / 1024, train_s=tt)
    if isinstance(model, SVDKL):
        with torch.no_grad():
            h = model.g(Xtr[torch.randperm(N, device=device)[:512]])
            K = model.k(h, h); v = model.k.var
            R = (K / v).cpu().double().numpy(); n = len(R)
            off = R[~np.eye(n, dtype=bool)]
            model.qf_h(h); A = model._A  # Nystrom quantities on the same 512 training points
            out.update(noise=float(model.noise) * ys ** 2, kux_zero=float((Kux.abs() < 1e-12).float().mean()),
                       mean_rho2=float(np.mean(off ** 2)), frac_rho_zero=float(np.mean(np.abs(off) < 1e-12)),
                       S2=float(renyi_entropy(K, 2)), S2_max=math.log(n),
                       S2_nys=float(renyi_entropy(A @ A.T, 2)),
                       trace_gap=float(1 - A.pow(2).sum() / torch.diagonal(K).sum()))
    if device.type == "cuda":
        out["peak_mem_kb"] = (torch.cuda.max_memory_allocated() - cuda_base) / 1024
    return out, model, (Xtr, Xte, xm, xs)


def configs(name):
    base, grid = SPECS[name]
    return [dict(base, **g) for g in grid]


def run_select(X, y, tr, te, name, split, device, iters, ds):
    inner = np.random.RandomState(100 + split).permutation(tr)
    nv = int(round(0.1 * len(tr)))
    va, itr = inner[:nv], inner[nv:]
    scores = []
    for c in configs(name):
        try:
            r, _, _ = fit_eval(X, y, itr, va, c, split, device, iters, ds)
            scores.append(r["nll"] if np.isfinite(r["nll"]) else np.inf)
        except Exception as e:  # e.g. a Cholesky failure counts as a failed configuration
            scores.append(np.inf)
    best = int(np.argmin(scores))
    r, model, aux = fit_eval(X, y, tr, te, configs(name)[best], split, device, iters, ds)
    r.update(chosen=configs(name)[best], val_nll=scores)
    return r, model, aux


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
        for m in a.methods:
            for s in a.splits:
                if (ds, m, s) in done:
                    print(f"skip {ds} {m} {s} (already in {a.out})", flush=True)
                    continue
                X, y, tr, te = load(a.data_dir, ds, s)
                r, _, _ = run_select(X, y, tr, te, m, s, dev, a.iters, ds)
                r.update(dataset=ds, method=m, split=s, device=dev.type)
                line = json.dumps(r)
                print(line, flush=True)
                with open(a.out, "a") as f:
                    f.write(line + "\n")
