"""Build every table of the paper and the supplementary material from the result files in ../results.

    cd scripts && python make_tables.py --out ../tables

Tables written (LaTeX):
  table1_test.tex          main comparison on the three test partitions (mean +/- sd, ranks, P and memory)
  table2_matched.tex       fixed anchors against learned inducing points at M = 64 and M = 256 (test partitions)
  s_ablation.tex           ablation on the development partitions
  s_cost.tex               P and training memory per step on every data set
  s_lr.tex                 learning rates chosen on validation data, and SV-DKL/PPGPR refitted without lr 0.03
  s_shift.tex              distribution shift, including the RBF variant and the Theorem 2(c) count
  s_pertest_matched.tex    per-data-set NLL and RMSE of the matched comparison
"""
import argparse, collections, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import bench, acdkl  # noqa: E402
from acdkl import n_params, train_memory_bytes_unique  # noqa: E402


def digits_for(ds, metric):
    if metric == "rmse":
        return {"kin8nm": 3, "naval": 4, "wine": 3}.get(ds, 2)
    return 2

RES = os.path.join(HERE, "..", "results")
DS = ["boston", "concrete", "energy", "kin8nm", "naval", "power", "protein", "wine", "yacht"]
BASE = ["svgp", "svdkl", "ppgpr", "due", "sngp", "de"]
NAMES = ["SVGP", "SV-DKL", "PPGPR", "DUE", "SNGP", "DE", "\\model"]
MODEL = "an256d_nolam"


def load(name, key=("dataset", "method")):
    g = collections.defaultdict(list)
    for l in open(os.path.join(RES, name)):
        r = json.loads(l)
        g[tuple(r[k] for k in key)].append(r)
    return g


def mean(g, d, m, k):
    return float(np.mean([r[k] for r in g[(d, m)]]))


def complete(g, m, n=3, datasets=DS):
    return all(len(g[(d, m)]) == n for d in datasets)


def ranks(g, methods, k, datasets=DS):
    R = np.array([np.argsort(np.argsort([mean(g, d, m, k) for m in methods])) + 1 for d in datasets])
    return R.mean(0)


def table(caption, label, cols, body, size="\\scriptsize", sep="3pt"):
    # Springer style: a caption made of full sentences ends with a full stop, a caption that is a phrase does not
    if ". " in caption and not caption.endswith("."):
        caption += "."
    return ("\\begin{table}[t]\\centering" + size + "\\setlength{\\tabcolsep}{" + sep + "}\n\\caption{" + caption + "}\n\\label{"
            + label + "}\n\\begin{tabular}{" + cols + "}\n\\toprule\n" + body + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def mem_rows():
    st = {(r["dataset"], r["method"]): r for r in map(json.loads, open(os.path.join(RES, "memory_stored.jsonl")))}
    rc = {(r["dataset"], r["method"]): r for r in map(json.loads, open(os.path.join(RES, "memory_recompute.jsonl")))}
    P = lambda d, m: st[(d, m)]["params"]
    MB = lambda d, m: (rc if m in (MODEL, "rcdkl_c") else st)[(d, m)]["mem_unique_kb"] / 1024
    return P, MB, st


def table1(g):
    M = BASE + [MODEL]
    lines = []
    for k, title in [("rmse", "RMSE"), ("nll", "NLL")]:
        lines.append("\\multicolumn{8}{l}{\\emph{%s}}\\\\" % title)
        for d in DS:
            mu = [mean(g, d, m, k) for m in M]
            sd = [float(np.std([r[k] for r in g[(d, m)]], ddof=1)) for m in M]
            dg = digits_for(d, k) if k == "rmse" else 2
            b = int(np.argmin(mu))
            cells = [("\\textbf{%s}" % f"{a:.{dg}f}" if j == b else f"{a:.{dg}f}") + f"{{\\tiny$\\pm${s:.{dg}f}}}"
                     for j, (a, s) in enumerate(zip(mu, sd))]
            lines.append(d + " & " + " & ".join(cells) + "\\\\")
        R = ranks(g, M, k); b = int(np.argmin(R))
        lines.append("mean rank & " + " & ".join(("\\textbf{%.2f}" if j == b else "%.2f") % v for j, v in enumerate(R)) + "\\\\")
        lines.append("\\midrule")
    P, MB, _ = mem_rows()
    for d in ("boston", "protein"):
        v = [(P(d, m), MB(d, m)) for m in M]
        bp, bm = int(np.argmin([x[0] for x in v])), int(np.argmin([x[1] for x in v]))
        cell = lambda j, x: (("\\textbf{%s}" % f"{x[0]:,}") if j == bp else f"{x[0]:,}") + " / " + \
            (("\\textbf{%s}" % f"{x[1]:.2f}") if j == bm else f"{x[1]:.2f}")
        lines.append(f"$P$ / Mem, \\texttt{{{d}}} & " + " & ".join(cell(j, x) for j, x in enumerate(v)) + "\\\\")
    body = " & " + " & ".join(NAMES) + "\\\\\n\\midrule\n" + "\n".join(lines)
    cap = ("Test results on three partitions not used during development, as mean $\\pm$ standard deviation over the partitions. "
           "Bold marks the lowest mean, and ranks use the means. $P$ is the number of parameters and Mem the training memory per "
           "step in MB (recomputing kernel for \\model{})")
    return table(cap, "tab:final", "lccccccc", body, sep="1.9pt")


def table2(g):
    """Fixed anchors against learned inducing points with the same extractor, kernel and objective."""
    pairs = [(64, "an64d_nolam", "ab_learnedZ64"), (256, MODEL, "ab_learnedZ")]
    lines = []
    for M, a, l in pairs:
        if not (complete(g, a) and complete(g, l)):
            print("table2: incomplete", M, a, l); continue
        dn = np.array([mean(g, d, a, "nll") - mean(g, d, l, "nll") for d in DS])
        dr = np.array([100 * (mean(g, d, a, "rmse") / mean(g, d, l, "rmse") - 1) for d in DS])
        for m, lab in [(l, f"learned, $M={M}$"), (a, f"anchors, $M={M}$")]:
            rk = ranks(g, BASE + [m], "nll")[-1], ranks(g, BASE + [m], "rmse")[-1]
            tg = np.mean([mean(g, d, m, "trace_gap") for d in DS])
            fail = sum(r["kux_zero"] >= 1 for d in DS for r in g[(d, m)])
            P = g[("boston", m)][0]["params"]
            extra = (f"{(dn < 0).sum()}/{(dn > 0).sum()} & {np.median(dn):+.3f} & {(dr < 0).sum()}/{(dr > 0).sum()} & {np.median(dr):+.1f}"
                     if m == a else "-- & -- & -- & --")
            lines.append(f"{lab} & {P:,} & {rk[0]:.2f} / {rk[1]:.2f} & {tg:.3f} & {fail} & {extra}\\\\")
        lines.append("\\midrule")
    if complete(g, MODEL) and complete(g, "ab_learnedZ64"):
        # the parameter-matched view: 256 anchors (P = 1,827 on boston) against 64 learned points (P = 2,467)
        dn = np.array([mean(g, d, MODEL, "nll") - mean(g, d, "ab_learnedZ64", "nll") for d in DS])
        dr = np.array([100 * (mean(g, d, MODEL, "rmse") / mean(g, d, "ab_learnedZ64", "rmse") - 1) for d in DS])
        lines.append(f"anchors 256 vs learned 64 & & & & & {(dn < 0).sum()}/{(dn > 0).sum()} & {np.median(dn):+.3f} & "
                     f"{(dr < 0).sum()}/{(dr > 0).sum()} & {np.median(dr):+.1f}\\\\")
    else:
        lines = lines[:-1]
    body = ("Inducing points & $P$ & NLL / RMSE rank & $t/T$ & prior & W/L NLL & $\\Delta$NLL & W/L RMSE & $\\Delta$RMSE\\,\\%\\\\\n\\midrule\n"
            + "\n".join(lines))
    cap = ("Anchors against inducing points learned in feature space (same extractor, kernel and objective) on the test "
           "partitions. Ranks are against the six baselines, $t/T$ is the mean trace gap, ``prior'' counts fits that returned "
           "the prior, and W/L and the medians $\\Delta$ compare the anchors with the learned points over nine data sets. "
           "$P$ is for \\texttt{boston}")
    return table(cap, "tab:matched", "lrcccrrrr", body, sep="2.5pt")


def s_pertest_matched(g):
    M = ["an64d_nolam", "ab_learnedZ64", MODEL, "ab_learnedZ"]
    H = ["anchors 64", "learned 64", "anchors 256", "learned 256"]
    lines = []
    for k, title in [("nll", "NLL"), ("rmse", "RMSE")]:
        lines.append("\\multicolumn{5}{l}{\\emph{%s}}\\\\" % title)
        for d in DS:
            dg = digits_for(d, k) if k == "rmse" else 2
            cells = [f"{mean(g, d, m, k):.{dg}f}{{\\tiny$\\pm${np.std([r[k] for r in g[(d, m)]], ddof=1):.{dg}f}}}" if len(g[(d, m)]) == 3 else "--" for m in M]
            lines.append(d + " & " + " & ".join(cells) + "\\\\")
    body = " & " + " & ".join(H) + "\\\\\n\\midrule\n" + "\n".join(lines)
    return table("Per-data-set test NLL and RMSE (mean $\\pm$ standard deviation over three partitions) of fixed anchors and learned inducing points",
                 "tab:s_matched", "lcccc", body)


ABL = [("\\model{} (final model)", MODEL), ("two-scale Wendland kernel", "an256d_2s_nolam"), ("$M=128$ anchors", "an128d_nolam"),
       ("$M$ chosen on validation data", "an_mgrid_nolam"), ("256 learned inducing points", "ab_learnedZ"),
       ("anchors learned in input space", "ab_learnX"), ("ELBO data term", "ab_elbo"), ("RBF kernel", "ab_rbf"),
       ("plain MLP extractor (no SN)", "ab_mlp"), ("32 learned inducing points, full $S$", "rcdkl_c")]


def s_ablation(g):
    torch.manual_seed(0); dt = torch.float64
    X = torch.randn(455, 13, dtype=dt); y = torch.randn(455, dtype=dt)
    def pm(m):
        cfg = dict(bench.SPECS[m][0]); cfg.setdefault("lr", 0.01)
        if m == "an_mgrid_nolam": cfg["M"] = 256
        acdkl.RECOMPUTE = True
        torch.manual_seed(0); mod = bench.build(cfg, X, "boston", dt, torch.device("cpu"))
        out = n_params(mod), train_memory_bytes_unique(mod, X.clone(), y.clone(), 455) / 2 ** 20
        acdkl.RECOMPUTE = False
        return out
    lines = []
    for name, m in ABL:
        if not complete(g, m):
            print("ablation: incomplete", m); continue
        dn = [mean(g, d, m, "nll") - mean(g, d, MODEL, "nll") for d in DS]
        dr = [100 * (mean(g, d, m, "rmse") / mean(g, d, MODEL, "rmse") - 1) for d in DS]
        rk = [ranks(g, BASE + [m], k)[-1] for k in ("nll", "rmse")]
        tg = np.mean([mean(g, d, m, "trace_gap") for d in DS])
        P, mem = pm(m)
        ws = "--" if m == MODEL else f"{sum(x < 0 for x in dn)}/{sum(x > 0 for x in dn)}"
        lines.append(f"{name} & {np.median(dn):+.3f} & {np.median(dr):+.1f} & {ws} & {rk[0]:.2f} / {rk[1]:.2f} & {tg:.3f} & {P:,} & {mem:.2f}\\\\")
    body = "Variant & $\\Delta$NLL & $\\Delta$RMSE\\,\\% & W/L & NLL / RMSE rank & $t/T$ & $P$ & Mem\\\\\n\\midrule\n" + "\n".join(lines)
    cap = ("Ablation on the development partitions, one change per row. $\\Delta$ is the median change from the final model over "
           "data sets (negative is better), W/L counts data sets with lower/higher NLL, ranks are among the six baselines and the "
           "variant, and $t/T$ is the mean trace gap. $P$ and memory (MB, recomputing kernel) are for \\texttt{boston}")
    return table(cap, "tab:s_abl", "lrrcccrr", body)


def s_cost():
    P, MB, st = mem_rows()
    M = BASE + [MODEL]
    groups = [("boston", ["boston"], 13), ("concrete, energy, kin8nm", ["concrete", "energy", "kin8nm"], 8), ("naval", ["naval"], 16),
              ("power", ["power"], 4), ("protein", ["protein"], 9), ("wine", ["wine"], 11), ("yacht", ["yacht"], 6)]
    lines = []
    for title, f, fmt in [("$P$", P, "{:,}"), ("Training memory per step (MB)", MB, "{:.2f}")]:
        lines.append("\\multicolumn{9}{l}{\\emph{%s}}\\\\" % title)
        for lab, ds, d in groups:
            for m in M:
                assert len({round(float(f(x, m)), 4) for x in ds}) == 1, (lab, m)
            v = [f(ds[0], m) for m in M]; t = [fmt.format(x) for x in v]; b = int(np.argmin(v))
            lines.append(f"{lab} & {d} & " + " & ".join(("\\textbf{%s}" % s) if j == b else s for j, s in enumerate(t)) + "\\\\")
    stored = [r["mem_unique_kb"] / 1024 for k, r in st.items() if k[1] == MODEL]
    body = "data set & $d$ & " + " & ".join(NAMES) + "\\\\\n\\midrule\n" + "\n".join(lines)
    cap = ("Trainable parameters $P$ and training memory per step (MB) on every data set. Memory for \\model{} uses the recomputing "
           f"kernel (the runs reported needed {min(stored):.2f}--{max(stored):.2f}\\,MB). Bold marks the smallest value")
    return table(cap, "tab:s_cost", "lr" + "r" * 7, body, sep="2.6pt")


def s_lr(g):
    M = BASE + [MODEL]
    lines = []
    for m, nm in zip(M, NAMES):
        c = collections.Counter(r["chosen"]["lr"] for d in DS for r in g[(d, m)])
        lines.append(nm + " & " + " & ".join(str(c.get(lr, 0)) for lr in (0.003, 0.01, 0.03)) + "\\\\")
    t1 = table("Learning rate chosen on validation data in the 27 test fits of each model", "tab:s_lrcount", "lccc",
               " & 0.003 & 0.01 & 0.03\\\\\n\\midrule\n" + "\n".join(lines))
    D5 = ["boston", "concrete", "kin8nm", "wine", "yacht"]
    lines = []
    for m, lo, nm in [("svdkl", "svdkl_lo", "SV-DKL"), ("ppgpr", "ppgpr_lo", "PPGPR")]:
        if not complete(g, lo, datasets=D5):
            print("s_lr: incomplete", lo); continue
        for mm, lab in [(m, "$\\{0.003,0.01,0.03\\}$"), (lo, "$\\{0.003,0.01\\}$")]:
            fail = sum(r["kux_zero"] >= 1 for d in D5 for r in g[(d, mm)])
            nll = " & ".join(f"{mean(g, d, mm, 'nll'):.2f}" for d in D5)
            rmse = " & ".join(f"{mean(g, d, mm, 'rmse'):.{digits_for(d, 'rmse')}f}" for d in D5)
            lines.append(f"{nm}, {lab} & {fail} & NLL & {nll}\\\\")
            lines.append(f" & & RMSE & {rmse}\\\\")
    t2 = table("SV-DKL and PPGPR on the five data sets with fits that returned the prior, refitted with 0.03 removed from the "
               "learning-rate grid. ``prior'' counts fits (of 15) that returned the prior at every test point; the other columns "
               "give the mean test NLL and RMSE", "tab:s_lo", "lrlccccc",
               "Model, grid & prior & & " + " & ".join(D5) + "\\\\\n\\midrule\n" + "\n".join(lines))
    return t1 + "\n" + t2


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def s_shift(g):
    D6 = ["boston", "concrete", "energy", "kin8nm", "power", "yacht"]
    M = ["svdkl", "ppgpr", "due", "sngp", "de", MODEL, "ab_rbf"]
    H = ["SV-DKL", "PPGPR", "DUE", "SNGP", "DE", "\\model", "RBF anchors"]
    for m in M:
        if not complete(g, m, datasets=D6):
            print("s_shift: incomplete", m); return ""
    def row(lab, k, best, rk=False):
        v = list(ranks(g, M, k, D6)) if rk else [np.mean([mean(g, d, m, k) for d in D6]) for m in M]
        b = (max if best == "max" else min)(v)
        return lab + " & " + " & ".join(("\\textbf{%.2f}" if abs(x - b) < 1e-9 else "%.2f") % x for x in v) + "\\\\"
    lines = [row("AUROC near ($\\uparrow$)", "auroc_near", "max"), row("AUROC far ($\\uparrow$)", "auroc_far", "max"),
             row("NLL near, mean rank", "near_nll", "min", True), row("NLL in distribution, mean rank", "nll", "min", True)]
    pf = [np.mean([r.get("prior_frac_far", np.nan) for d in D6 for r in g[(d, m)]]) for m in M]
    lines.append("prior fraction, far & " + " & ".join("--" if np.isnan(x) else f"{x:.2f}" for x in pf) + "\\\\")
    body = " & " + " & ".join(H) + "\\\\\n\\midrule\n" + "\n".join(lines)
    rows = [r for d in D6 for r in g[(d, MODEL)]]
    note = ""
    if all("thm2c_frac_far" in r for r in rows):
        note = (" For \\model{}, " + f"$\\mu_g$ ranged from ${sci(min(r['mu_g'] for r in rows))}$ to ${sci(max(r['mu_g'] for r in rows))}$, so "
                f"Theorem~1(c) requires $\\delta(x)\\ge{min(r['rho'] / r['mu_g'] for r in rows):,.0f}$, whereas the largest "
                f"far-shift distance to an anchor was {max(r['delta_far_max'] for r in rows):.1f}. No far-shift input satisfies "
                f"the sufficient condition ({100 * max(r['thm2c_frac_far'] for r in rows):.0f}\\%)")
    cap = ("Distribution shift on six data sets (three seeds). AUROC of the predictive standard deviation against near- and "
           "far-shift points, near-shift and in-distribution NLL ranks, and the fraction of far-shift points at which "
           "every kernel value with the inducing points is below $10^{-12}$ (exactly zero for the Wendland kernel)." + note)
    return table(cap, "tab:s_shift", "l" + "c" * len(M), body)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "tables"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    test, dev, shift = load("test.jsonl"), load("development.jsonl"), load("shift.jsonl")
    out = {"table1_test.tex": table1(test), "table2_matched.tex": table2(test), "s_pertest_matched.tex": s_pertest_matched(test),
           "s_ablation.tex": s_ablation(dev), "s_cost.tex": s_cost(), "s_lr.tex": s_lr(test), "s_shift.tex": s_shift(shift)}
    for k, v in out.items():
        open(os.path.join(a.out, k), "w").write(v)
        print("wrote", k)
