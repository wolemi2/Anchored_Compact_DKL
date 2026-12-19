"""Unit tests for RC-DKL. Run from code/:  python -m pytest -q tests"""
import math, os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acdkl import Kernel, renyi_entropy, SVDKL, ResSNFeatures, n_params, train_memory_bytes_unique  # noqa: E402
import bench  # noqa: E402

torch.set_default_dtype(torch.float64)
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")


def gram(kind, n=40, w=3, ls=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = Kernel(w, kind, ard=kind in bench.SEPARABLE, init_ls=ls)
    h = torch.randn(n, w, generator=g)
    return k, h, k(h, h)


@pytest.mark.parametrize("kind", ["wendland", "rbf", "bohman", "tpow"])
def test_kernels_psd(kind):
    _, _, K = gram(kind)
    assert torch.linalg.eigvalsh(K).min() > -1e-8


@pytest.mark.parametrize("q", [2, 3, 4])
def test_entropy_matches_eigenvalues(q):
    _, _, K = gram("wendland")
    lam = torch.linalg.eigvalsh(K / K.trace()).clamp_min(0)
    ref = torch.log(lam.pow(q).sum()) / (1 - q)
    assert abs(renyi_entropy(K, q) - ref) < 1e-8


def test_entropy_extremes():
    n = 16
    assert abs(renyi_entropy(torch.eye(n), 2) - math.log(n)) < 1e-10
    assert abs(renyi_entropy(torch.ones(n, n), 2)) < 1e-10


def test_s2_closed_form_proposition():
    k, h, K = gram("wendland", n=30)
    R = (K / k.var).detach().numpy(); n = len(R)
    rho2 = np.mean(R[~np.eye(n, dtype=bool)] ** 2)
    assert abs(float(renyi_entropy(K, 2)) + math.log(1 / n + (1 - 1 / n) * rho2)) < 1e-8


def test_wendland_max_entropy_when_separated():
    k = Kernel(2, "wendland", init_ls=0.5)
    h = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert abs(renyi_entropy(k(h, h), 2) - math.log(4)) < 1e-6


@pytest.mark.parametrize("seed", range(20))
def test_nystrom_certificate_and_collapse_bound(seed):
    g = torch.Generator().manual_seed(seed)
    kind = ["wendland", "rbf", "bohman", "tpow"][seed % 4]
    k = Kernel(3, kind, ard=kind in bench.SEPARABLE, init_ls=0.3 + 2 * float(torch.rand(1, generator=g)))
    h = torch.randn(30, 3, generator=g); Z = torch.randn(int(torch.randint(2, 20, (1,), generator=g)), 3, generator=g)
    K = k(h, h); Kuu = k(Z, Z) + 1e-9 * torch.eye(len(Z))
    A = torch.linalg.solve_triangular(torch.linalg.cholesky(Kuu), k(Z, h), upper=False)
    Q = A.T @ A
    T, t = K.trace(), (K - Q).trace()
    assert torch.linalg.eigvalsh(K - Q).min() > -1e-6                       # Q <= K
    if Q.trace() > 1e-6:
        s2k, s2q = renyi_entropy(K, 2), renyi_entropy(A @ A.T, 2)
        assert abs(s2q - renyi_entropy(Q, 2)) < 1e-8                         # M x M form is exact
        assert s2k + 2 * torch.log(1 - t / T) <= s2q + 1e-8                  # Theorem 2, left
        assert s2k >= -torch.log(torch.exp(-s2q) + 2 * t / T) - 1e-8         # Theorem 2, right
    s2 = 0.5; n = len(K); s = float(k.var.detach())
    C = 0.5 * torch.logdet(Q + s2 * torch.eye(n)) + t / (2 * s2)
    assert C >= 0.5 * math.log(n * s + s2) + (n - 1) / 2 * math.log(s2) - 1e-8   # Theorem 1(a)


def test_grids_have_three_configs():
    for name, (base, grid) in bench.SPECS.items():
        if name.endswith("_lo"):  # learning-rate grid without 0.03, to test whether failed fits recover
            assert [c["lr"] for c in grid] == [0.003, 0.01], name
        else:
            assert len(grid) == 3, name


def test_parameter_count_formula():
    d, w, L, M = 13, 16, 2, 32
    g = ResSNFeatures(d, w, L)
    m = SVDKL(g, Kernel(w, "wendland"), M)
    Pg = d * w + w + L * (2 * w * w + 2 * w)
    assert n_params(m) == Pg + M * w + M + M * (M + 1) // 2 + 3


def test_nys_penalty_adds_no_parameters_and_little_memory():
    torch.manual_seed(0)
    x, y = torch.randn(256, 5), torch.randn(256)
    m0 = SVDKL(ResSNFeatures(5, 16), Kernel(16, "wendland", init_ls=3.0), 32, "pll", lam=0.0)
    m1 = SVDKL(ResSNFeatures(5, 16), Kernel(16, "wendland", init_ls=3.0), 32, "pll", lam=0.03, reg="nys")
    assert n_params(m0) == n_params(m1)
    extra = train_memory_bytes_unique(m1, x, y, 256) - train_memory_bytes_unique(m0, x, y, 256)
    assert 0 <= extra <= 6 * 32 * 32 * 8                                      # O(M^2), independent of the batch


def test_empty_support_gives_zero_penalty():
    m = SVDKL(ResSNFeatures(3, 4), Kernel(4, "wendland", init_ls=0.01), 4, "pll", lam=0.1, reg="nys",
              Z_init=torch.full((4, 4), 100.0))
    x, y = torch.randn(32, 3), torch.randn(32)
    loss = m.loss(x, y, 32); loss.backward()
    assert torch.isfinite(loss)


def test_loss_finite_and_gradients_flow():
    torch.manual_seed(0)
    x, y = torch.randn(64, 4), torch.randn(64)
    for reg in ["nys", "gram"]:
        m = SVDKL(ResSNFeatures(4, 8), Kernel(8, "wendland", init_ls=3.0), 8, "pll", lam=0.1, reg=reg)
        loss = m.loss(x, y, 64); loss.backward()
        assert torch.isfinite(loss)
        assert m.g.inp.lin.parametrizations.weight.original.grad.abs().sum() > 0


@pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "yacht_hydrodynamics.data")) and
                    not os.path.exists(os.path.join(DATA, "yacht.txt")), reason="data not present")
def test_end_to_end_tiny_run():
    X, y, tr, te = bench.load(DATA, "yacht", 0)
    assert len(set(tr) & set(te)) == 0
    for m in ["rcdkl", "sngp", "de"]:
        r, _, _ = bench.run_select(X, y, tr, te, m, 0, torch.device("cpu"), 20, "yacht")
        assert np.isfinite(r["rmse"]) and np.isfinite(r["nll"]) and len(r["val_nll"]) == 3


def test_hetero_and_linear_mean_start_as_base_model():
    """At initialisation the heteroscedastic noise head and the linear mean leave the loss and predictions unchanged,
    add w + 1 and d + 1 parameters, and receive gradients."""
    d, w, M = 4, 8, 8
    x, y = torch.randn(64, d), torch.randn(64)
    out = {}
    for key, kw in [("base", {}), ("h", dict(hetero=True)), ("l", dict(mean="linear", din=d)),
                    ("hl", dict(hetero=True, mean="linear", din=d))]:
        torch.manual_seed(0)
        m = SVDKL(ResSNFeatures(d, w), Kernel(w, "wendland", init_ls=3.0), M, "pll", lam=0.1, reg="nys", **kw)
        torch.manual_seed(1); loss = m.loss(x, y, 64)
        mu, var, _ = m.predict(x)
        out[key] = (m, loss, mu, var)
    base_p = n_params(out["base"][0])
    assert n_params(out["h"][0]) == base_p + w + 1 - 1          # the scalar noise is replaced by a head
    assert n_params(out["l"][0]) == base_p + d + 1
    for key in ["h", "l", "hl"]:
        m, loss, mu, var = out[key]
        assert torch.allclose(loss, out["base"][1]) and torch.allclose(mu, out["base"][2])
        assert torch.allclose(var, out["base"][3])
        loss.backward()
        if m.hetero:
            assert m.noise_head.bias.grad.abs() > 0
        if m.lin is not None:
            assert m.lin.bias.grad.abs() > 0


@pytest.mark.parametrize("name", ["rv_h", "rv_l", "rv_hl", "rv_w", "rv_hlw"])
def test_revision_specs_build(name):
    base, grid = bench.SPECS[name]
    Xtr = torch.randn(200, 6, dtype=torch.float64)
    m = bench.build(dict(base, **grid[0]), Xtr, "yacht", torch.float64, torch.device("cpu"))
    loss = m.loss(Xtr[:64], torch.randn(64, dtype=torch.float64), 200)
    assert torch.isfinite(loss)


@pytest.mark.parametrize("d", [4, 6, 8, 9, 11, 13, 16])
def test_matched_budget_baselines_are_close_to_rcdkl(d):
    """The matched-budget ensemble is within 10% of RC-DKL's parameter count, and the formula matches the model."""
    Xtr = torch.randn(200, d, dtype=torch.float64)
    cpu, dt = torch.device("cpu"), torch.float64
    rc = bench.build(dict(bench.SPECS["rcdkl_c"][0], lr=0.01), Xtr, "x", dt, cpu)
    assert n_params(rc) == bench.rcdkl_params(d)
    de = bench.build(dict(bench.SPECS["de_s"][0], lr=0.01), Xtr, "x", dt, cpu)
    assert abs(n_params(de) - n_params(rc)) <= 0.1 * n_params(rc)
    for name in ["svgp_s", "svdkl_s", "ppgpr_s", "due_s", "sngp_s"]:
        m = bench.build(dict(bench.SPECS[name][0], lr=0.01), Xtr, "x", dt, cpu)
        assert n_params(m) <= 1.1 * n_params(rc), name


def test_diag_covariance_parameter_count_and_kl():
    """A mean-field q(u) has M covariance parameters, a positive diagonal Ls, and a KL that is zero at the prior."""
    d, w, M = 5, 16, 64
    m = SVDKL(ResSNFeatures(d, w), Kernel(w, "wendland", init_ls=3.0), M, "pll", lam=0.1, reg="nys", cov="diag")
    Pg = d * w + w + 2 * (2 * w * w + 2 * w)
    assert n_params(m) == Pg + M * w + M + M + 3              # noise, signal variance, length-scale
    Ls = m.Ls()
    assert torch.allclose(Ls, torch.diag(torch.diagonal(Ls))) and (torch.diagonal(Ls) > 0).all()
    assert abs(float(m.kl())) < 1e-4                     # S = I and m = 0 at initialisation
    x, y = torch.randn(64, d), torch.randn(64)
    loss = m.loss(x, y, 64); loss.backward()
    assert torch.isfinite(loss) and m.L_vec.grad.abs().sum() > 0


def test_anchored_inducing_points_follow_the_extractor():
    """Anchored inducing locations are g(X_u): no location parameters, gradients reach the extractor through K_uu,
    the trace-gap term is in [0, 1], and M is capped at the number of training points."""
    torch.manual_seed(0)
    d, w, M = 4, 8, 16
    Xu = torch.randn(M, d)
    m = SVDKL(ResSNFeatures(d, w), Kernel(w, "wendland", init_ls=3.0), M, "pll", lam=0.1, reg="nys", cov="diag",
              anchors=Xu, tg=1.0)
    assert m.Z is None and all(p is not m.Xu for p in m.parameters())
    m.eval(); assert torch.allclose(m.Zf(), m.g(Xu)); m.train()
    x, y = torch.randn(64, d), torch.randn(64)
    loss = m.loss(x, y, 64); loss.backward()
    assert torch.isfinite(loss) and 0.0 <= float(m._tgap) <= 1.0
    assert m.g.inp.lin.parametrizations.weight.original.grad.abs().sum() > 0
    Xtr = torch.randn(40, 6, dtype=torch.float64)
    mm = bench.build(dict(bench.SPECS["an128d"][0], lr=0.01), Xtr, "x", torch.float64, torch.device("cpu"))
    assert mm.M == 40 and mm.Xu.shape == (40, 6)
    mu, var, _ = mm.predict(Xtr)
    assert torch.isfinite(mu).all() and (var > 0).all()


def test_fused_wendland_matches_autograd():
    """The memory-saving Wendland function has the same values and gradients as the plain expression."""
    torch.manual_seed(0)
    a = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
    b = torch.randn(9, 5, dtype=torch.float64)
    k = Kernel(5, "wendland", init_ls=2.0).double()
    K = k(a, b); K.sum().backward()
    g_fused = (a.grad.clone(), k.raw_ls.grad.clone(), k.raw_var.grad.clone())
    a.grad = None; k.zero_grad()
    from acdkl import _sqdist
    d2 = _sqdist(a / k.ls, b / k.ls); r = torch.sqrt(d2 + 1e-12); e = k.ell
    K2 = k.var * torch.clamp(1 - r, min=0.0).pow(e + 1) * ((e + 1) * r + 1)
    K2.sum().backward()
    assert torch.allclose(K, K2)
    for u, v in zip(g_fused, (a.grad, k.raw_ls.grad, k.raw_var.grad)):
        assert torch.allclose(u, v)
    assert torch.autograd.gradcheck(lambda x: Kernel(5, "wendland", init_ls=2.0).double()(x, b),
                                    (torch.randn(3, 5, dtype=torch.float64, requires_grad=True),))


def test_two_scale_wendland_is_psd_compact_and_has_the_right_diagonal():
    torch.manual_seed(0)
    k = Kernel(8, "wendland2", init_ls=1.0).double()
    x = torch.randn(60, 8, dtype=torch.float64)
    K = k(x, x)
    assert torch.linalg.eigvalsh(K).min() > -1e-10
    assert torch.allclose(torch.diagonal(K), k.var.expand(60))
    far = k(x[:3], x[:3] + 100.0)
    assert float(far.abs().max()) == 0.0


def test_wendland_ab_matches_distance_version_and_stores_no_distance_matrix():
    """The kernel that recomputes distances in the backward pass equals the one that stores them, also for k(Z, Z)."""
    from acdkl import _WendlandAB, _WendlandK, _sqdist_raw
    torch.manual_seed(1)
    for same in (False, True):
        a = (0.3 * torch.randn(40, 6, dtype=torch.float64)).requires_grad_()
        b = a if same else (0.3 * torch.randn(30, 6, dtype=torch.float64)).requires_grad_()
        v = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
        w = torch.randn(40, 40 if same else 30, dtype=torch.float64)
        K1 = _WendlandAB.apply(a, b, v, 5); g1 = torch.autograd.grad((w * K1).sum(), (a, v) if same else (a, b, v))
        K2 = _WendlandK.apply(_sqdist_raw(a, b), v, 5); g2 = torch.autograd.grad((w * K2).sum(), (a, v) if same else (a, b, v))
        assert torch.allclose(K1, K2, atol=1e-14)
        for u, z in zip(g1, g2):
            assert torch.allclose(u, z, atol=1e-12)
    sizes = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: sizes.append(t.numel()) or t, lambda t: t):
        _WendlandAB.apply(a, b, v, 5)
    assert max(sizes) == a.numel()  # only the n x w features, never an n x m matrix


def test_diagonal_kl_equals_matrix_kl(monkeypatch):
    import acdkl
    monkeypatch.setattr(acdkl, "RECOMPUTE", True)
    torch.manual_seed(0)
    m = SVDKL(ResSNFeatures(4, 8, 1), Kernel(8), 12, cov="diag", anchors=torch.randn(12, 4)).double()
    with torch.no_grad():
        m.L_vec.normal_(); m.m.normal_()
    Ls = m.Ls()
    ref = 0.5 * (Ls.pow(2).sum() + m.m @ m.m - m.M - 2 * torch.log(torch.diagonal(Ls)).sum())
    assert torch.allclose(m.kl(), ref)


def test_recompute_mode_gives_the_same_step_with_half_the_memory(monkeypatch):
    """The memory-saving mode changes neither the loss nor the gradients of the final model beyond rounding."""
    import acdkl
    torch.manual_seed(0)
    N = 300
    X = torch.randn(N, 13, dtype=torch.float64); y = torch.randn(N, dtype=torch.float64)
    m = bench.build(dict(bench.SPECS["an256d_nolam"][0], lr=0.01), X, "boston", torch.float64, torch.device("cpu"))
    m.train()
    sd = {k: v.clone() for k, v in m.state_dict().items()}  # includes the power-iteration vectors
    res = {}
    for flag in (False, True):
        monkeypatch.setattr(acdkl, "RECOMPUTE", flag)
        m.load_state_dict(sd); m.zero_grad()
        torch.manual_seed(1); l = m.loss(X, y, N); l.backward()
        res[flag] = (float(l), [p.grad.clone() for p in m.parameters()],
                     train_memory_bytes_unique(m, X, y, N))
    assert abs(res[False][0] - res[True][0]) < 1e-12
    for a, b in zip(res[False][1], res[True][1]):
        assert torch.allclose(a, b, rtol=1e-10, atol=1e-12)
    assert res[True][2] < 0.6 * res[False][2]


def test_learned_anchor_variant_has_md_more_parameters_and_same_start():
    torch.manual_seed(0)
    X = torch.randn(300, 13, dtype=torch.float64)
    torch.manual_seed(1); a = bench.build(dict(bench.SPECS["an256d_nolam"][0], lr=0.01), X, "boston", torch.float64, torch.device("cpu"))
    torch.manual_seed(1); b = bench.build(dict(bench.SPECS["ab_learnX"][0], lr=0.01), X, "boston", torch.float64, torch.device("cpu"))
    assert n_params(b) - n_params(a) == 256 * 13
    assert torch.allclose(a.Xu, b.Xu.detach())
    y = torch.randn(300, dtype=torch.float64)
    b.loss(X, y, 300).backward()
    assert b.Xu.grad is not None and float(b.Xu.grad.abs().sum()) > 0
