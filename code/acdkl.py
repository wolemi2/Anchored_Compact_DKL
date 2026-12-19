"""Anchored compact deep kernel learning (AC-DKL) and baselines.

Pure PyTorch; runs on CPU, CUDA or Apple MPS (float64 on CPU/CUDA, float32 on MPS).

AC-DKL = spectrally normalised residual extractor g (width 16, two blocks)
       + M = min(256, N) fixed k-means anchors in input space, with inducing points z_m = g(anchor_m)
       + compactly supported Wendland kernel on the features
       + whitened sparse variational GP with diagonal q(v), trained on the predictive log-likelihood.
In bench.py the paper's model is the specification "an256d_nolam".

The module also contains code from the development of the model (the earlier RC-DKL variant with a
matrix-based Renyi entropy penalty, kept so that the ablations can be reproduced; lam = 0 switches it off).
Baselines: SVGP, SV-DKL, PPGPR-DKL, DUE (all via the same SVGP class), SNGP, deep ensembles.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_dtype(device):
    return torch.float32 if device.type == "mps" else torch.float64


# ----------------------------------------------------------------------------- features
class SNLinear(nn.Module):
    """Linear layer whose spectral norm is at most `coeff` (power iteration)."""

    def __init__(self, din, dout, coeff=0.95, n_power=1):
        super().__init__()
        self.lin = nn.utils.parametrizations.spectral_norm(nn.Linear(din, dout), n_power_iterations=n_power)
        self.coeff = coeff

    def forward(self, x):
        return self.coeff * self.lin(x)


class ResSNFeatures(nn.Module):
    """g(x) = h_L o ... o h_1 (W0 x), h_l(z) = z + c * W2 relu(W1 z), ||W||_2 <= 1.
    Upper Lipschitz <= ||W0|| (1 + c)^L, lower Lipschitz >= sigma_min(W0) (1 - c)^L."""

    def __init__(self, din, width=16, depth=2, coeff=0.9):
        super().__init__()
        self.inp = SNLinear(din, width, coeff=1.0)
        self.blocks = nn.ModuleList(
            [nn.Sequential(SNLinear(width, width, 1.0), nn.ReLU(), SNLinear(width, width, coeff)) for _ in range(depth)]
        )
        self.out_dim = width

    def forward(self, x):
        z = self.inp(x)
        for b in self.blocks:
            z = z + b(z)
        return z


class MLPFeatures(nn.Module):
    """Plain DKL extractor (Wilson et al., 2016 style)."""

    def __init__(self, din, hidden=(64, 64), out=16):
        super().__init__()
        layers, d = [], din
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers += [nn.Linear(d, out)]
        self.net = nn.Sequential(*layers)
        self.out_dim = out

    def forward(self, x):
        return self.net(x)


class Identity(nn.Module):
    def __init__(self, din):
        super().__init__()
        self.out_dim = din

    def forward(self, x):
        return x


# ----------------------------------------------------------------------------- kernels
def _sqdist_raw(a, b):
    return a.pow(2).sum(-1, keepdim=True) - 2 * a @ b.T + b.pow(2).sum(-1)[None]


def _sqdist(a, b):
    return (a.pow(2).sum(-1, keepdim=True) - 2 * a @ b.T + b.pow(2).sum(-1)[None]).clamp_min(0.0)


def _bohman(t):
    # Bohman (1960): (1 - t) cos(pi t) + sin(pi t) / pi on [0, 1], zero beyond; PD on R^1 (indeed R^3)
    return (1 - t) * torch.cos(math.pi * t) + torch.sin(math.pi * t) / math.pi


def _tpow(t, a=1.5, nu=3.0):
    # truncated power (1 - t^a)_+^nu, 0 < a < 2; PD on R^1 for nu >= nu_1(a).
    # a = 1.5, nu = 3 passes a numerical Fourier-transform check (see check_pd.py).
    return (1 - t.clamp_min(1e-12).pow(a)).clamp_min(0.0).pow(nu)


SEPARABLE = {"bohman": _bohman, "tpow": _tpow,
             "tpow1": lambda t: _tpow(t, 1.0, 2.0)}


class _WendlandK(torch.autograd.Function):
    """K = var * phi(r), phi(r) = (1 - r)_+^(e+1) ((e+1) r + 1), r = sqrt(max(D2, 0)). Only the raw squared
    distances D2 are kept for the backward pass, which uses dphi/dD2 = -(e+1)(e+2)(1 - r)_+^e / 2."""

    @staticmethod
    def forward(ctx, d2raw, var, e):
        r = torch.sqrt(d2raw.clamp_min(0.0) + 1e-12)
        ctx.save_for_backward(d2raw, var)
        ctx.e = e
        return var * (torch.clamp(1 - r, min=0.0).pow(e + 1) * ((e + 1) * r + 1))

    @staticmethod
    def backward(ctx, g):
        d2raw, var = ctx.saved_tensors
        e = ctx.e
        r = torch.sqrt(d2raw.clamp_min(0.0) + 1e-12)
        u = torch.clamp(1 - r, min=0.0)
        g_d2 = g * var * (-0.5 * (e + 1) * (e + 2)) * u.pow(e) * (d2raw >= 0)
        g_var = (g * u.pow(e + 1) * ((e + 1) * r + 1)).sum().reshape(var.shape)
        return g_d2, g_var, None


class _WendlandAB(torch.autograd.Function):
    """K = var * phi(||a_i - b_j||) for the Wendland phi above. Only the scaled features a (n x w) and b (m x w)
    are kept for the backward pass, which recomputes the squared distances; the gradient is the same as that of
    _WendlandK applied to _sqdist_raw(a, b), but no n x m matrix is stored."""

    @staticmethod
    def forward(ctx, a, b, var, e):
        d2 = _sqdist_raw(a, b)
        r = torch.sqrt(d2.clamp_min(0.0) + 1e-12)
        ctx.save_for_backward(a, b, var)
        ctx.e = e
        return var * (torch.clamp(1 - r, min=0.0).pow(e + 1) * ((e + 1) * r + 1))

    @staticmethod
    def backward(ctx, g):
        a, b, var = ctx.saved_tensors
        e = ctx.e
        d2 = _sqdist_raw(a, b)
        r = torch.sqrt(d2.clamp_min(0.0) + 1e-12)
        u = torch.clamp(1 - r, min=0.0)
        G = g * var * (-0.5 * (e + 1) * (e + 2)) * u.pow(e) * (d2 >= 0)  # dL/d(d2)
        g_var = (g * u.pow(e + 1) * ((e + 1) * r + 1)).sum().reshape(var.shape)
        ga = 2 * (G.sum(1, keepdim=True) * a - G @ b)
        gb = 2 * (G.sum(0)[:, None] * b - G.T @ a)
        return ga, gb, g_var, None


# RECOMPUTE = True: the Wendland kernel stores only the scaled features and recomputes the squared distances in
# the backward pass, and the KL of a diagonal q(v) does not form an M x M matrix. Each step then agrees with the
# default up to rounding error (see tests), and training memory falls by about half. The default (False)
# reproduces the runs reported in the paper exactly; memory.py --recompute measures the saving.
RECOMPUTE = False


def _wendland(a, b, var, e):
    if RECOMPUTE:
        return _WendlandAB.apply(a, b, var, e)
    return _WendlandK.apply(_sqdist_raw(a, b), var, e)


class _WeightedSq(torch.autograd.Function):
    """q_b = sum_m w_m A_mb^2 without storing A^2: the backward pass reuses A."""

    @staticmethod
    def forward(ctx, A, w):
        ctx.save_for_backward(A, w)
        return (w[:, None] * A * A).sum(0)

    @staticmethod
    def backward(ctx, g):
        A, w = ctx.saved_tensors
        return 2 * w[:, None] * A * g[None, :], (A * A * g[None, :]).sum(1)


class Kernel(nn.Module):
    def __init__(self, dim, kind="wendland", ard=False, init_ls=1.0):
        super().__init__()
        self.kind, self.dim = kind, dim
        n = dim if ard else 1
        self.raw_ls = nn.Parameter(torch.full((n,), math.log(math.expm1(init_ls))))
        self.raw_var = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        # Wendland phi_{D,1}: positive definite on R^D for D <= dim
        self.ell = dim // 2 + 2
        if kind == "wendland2":  # sum of a short- and a long-range Wendland component (both compactly supported)
            with torch.no_grad():
                self.raw_var.fill_(math.log(math.expm1(0.5)))
            self.raw_ls2 = nn.Parameter(torch.tensor(math.log(math.expm1(3.0 * init_ls))))
            self.raw_var2 = nn.Parameter(torch.tensor(math.log(math.expm1(0.5))))

    @property
    def ls(self):
        return F.softplus(self.raw_ls) + 1e-4

    @property
    def var1(self):
        return F.softplus(self.raw_var) + 1e-6

    @property
    def var(self):
        """Prior variance k(x, x)."""
        if self.kind == "wendland2":
            return self.var1 + F.softplus(self.raw_var2) + 1e-6
        return self.var1

    def forward(self, a, b, detach=False):
        ls = self.ls.detach() if detach else self.ls
        if self.kind in SEPARABLE:
            # separable compact kernel: product over feature coordinates of a 1-D compact
            # correlation with cut-off tau_k (= self.ls[k]); PD on R^w because each factor is PD on R.
            t = ((a[:, None, :] - b[None, :, :]).abs() / ls).clamp(max=1.0)
            return self.var * SEPARABLE[self.kind](t).clamp_min(0.0).prod(-1)
        if self.kind == "wendland":
            return _wendland(a / ls, b / ls, self.var, self.ell)  # support radius = lengthscale
        if self.kind == "wendland2":
            ls2 = F.softplus(self.raw_ls2) + 1e-4
            ls2 = ls2.detach() if detach else ls2
            v2 = F.softplus(self.raw_var2) + 1e-6
            return (_wendland(a / ls, b / ls, self.var1, self.ell)
                    + _wendland(a / ls2, b / ls2, v2, self.ell))
        d2 = _sqdist(a / ls, b / ls)
        if self.kind == "rbf":
            return self.var * torch.exp(-0.5 * d2)
        raise ValueError(self.kind)

    def diag(self, a):
        return self.var.expand(a.shape[0])


# ----------------------------------------------------------------------------- RC-DKL / SVGP family
def renyi_entropy(K, q=2):
    """Matrix-based Renyi entropy of integer order q >= 2 of A = K / tr K (closed form, no eigendecomposition)."""
    A = K / torch.diagonal(K).sum()
    if q == 2:
        t = A.pow(2).sum()
    elif q == 3:
        t = ((A @ A) * A).sum()
    else:
        t = torch.linalg.eigvalsh(A).clamp_min(0).pow(q).sum()
    return torch.log(t) / (1 - q)


class SVDKL(nn.Module):
    """Whitened SVGP on learned features. objective: 'elbo' (Hensman et al.) or 'pll' (Jankowiak et al.).
    lam > 0 adds the Renyi entropy regulariser (RC-DKL)."""

    def __init__(self, features, kernel, M, objective="elbo", lam=0.0, q=2, sub=128, Z_init=None, detach=False,
                 reg="gram", hetero=False, mean=None, din=None, cov="full", anchors=None, tg=0.0,
                 learn_anchors=False):
        super().__init__()
        self.g, self.k, self.M = features, kernel, M
        self.objective, self.lam, self.q, self.sub = objective, float(lam), int(q), int(sub)
        self.detach = bool(detach)  # True: the regulariser shapes the features only, not the kernel scale
        # reg = "gram": S_q of the exact Gram matrix of a sub-batch of `sub` points (O(sub^2) memory);
        # reg = "nys":  S_q of the Nystrom matrix Q = A^T A, A = L^{-1} K_ux, of the whole mini-batch,
        #               computed from the M x M matrix A A^T (no extra kernel evaluations, O(M^2) memory).
        self.reg = reg
        p = features.out_dim
        # anchors: fixed training inputs X_u (M x d) whose features g(X_u) are the inducing locations, so the
        # inducing points follow the data as the extractor changes and cost no parameters.
        if anchors is not None:
            if learn_anchors:  # input-space inducing inputs learned as parameters (global inducing points)
                self.Xu = nn.Parameter(anchors.clone())
            else:
                self.register_buffer("Xu", anchors.clone())
            self.Z = None
        else:
            self.Xu = None
            self.Z = nn.Parameter(Z_init.clone() if Z_init is not None else torch.randn(M, p))
        self.tg = float(tg)  # weight of the normalised Nystrom trace gap t/T of the mini-batch
        self.m = nn.Parameter(torch.zeros(M))
        self.cov = cov
        if cov == "diag":  # mean-field q(u): M free entries, so more inducing points fit the same budget
            self.L_vec = nn.Parameter(torch.full((M,), math.log(math.expm1(1.0))))
        else:
            self.register_buffer("tri", torch.tril_indices(M, M), persistent=False)
            init = torch.zeros(M * (M + 1) // 2)
            init[(self.tri[0] == self.tri[1])] = math.log(math.expm1(1.0))
            self.L_vec = nn.Parameter(init)  # M(M+1)/2 free entries, S = Ls Ls^T starts at I
        self.hetero = bool(hetero)
        if self.hetero:  # input-dependent noise variance sigma^2(x) = softplus(v^T h + b), w + 1 parameters
            self.noise_head = nn.Linear(p, 1)
            with torch.no_grad():
                self.noise_head.weight.zero_(); self.noise_head.bias.fill_(math.log(math.expm1(0.1)))
        else:
            self.raw_noise = nn.Parameter(torch.tensor(math.log(math.expm1(0.1))))
        self.lin = None
        if mean == "linear":  # linear mean function beta^T x + c on the inputs, d + 1 parameters
            self.lin = nn.Linear(din, 1)
            with torch.no_grad():
                self.lin.weight.zero_(); self.lin.bias.zero_()

    @property
    def noise(self):
        """Scalar noise variance (for a heteroscedastic model, the value at h = 0)."""
        if self.hetero:
            return F.softplus(self.noise_head.bias[0]) + 1e-6
        return F.softplus(self.raw_noise) + 1e-6

    def noise_at(self, h):
        if self.hetero:
            return F.softplus(self.noise_head(h).squeeze(-1)) + 1e-6
        return self.noise

    def mean_at(self, x):
        return 0.0 if self.lin is None else self.lin(x).squeeze(-1)

    def Ls(self):
        if self.cov == "diag":
            return torch.diag_embed(F.softplus(self.L_vec) + 1e-6)
        M = self.M
        L = torch.zeros(M, M, dtype=self.L_vec.dtype, device=self.L_vec.device)
        L = L.index_put((self.tri[0], self.tri[1]), self.L_vec)
        d = torch.diagonal(L)
        return torch.tril(L, -1) + torch.diag_embed(F.softplus(d) + 1e-6)

    def jitter(self):
        return 1e-4 if self.m.dtype == torch.float32 else 1e-6

    def Zf(self):
        """Inducing locations in feature space."""
        return self.g(self.Xu) if self.Xu is not None else self.Z

    def qf_h(self, h, Z=None):
        Z = self.Zf() if Z is None else Z
        Kuu = self.k(Z, Z) + self.jitter() * torch.eye(self.M, dtype=h.dtype, device=h.device)
        L = torch.linalg.cholesky(Kuu)
        Kux = self.k(Z, h)
        A = torch.linalg.solve_triangular(L, Kux, upper=False)  # M x B
        mu = A.T @ self.m
        kd = self.k.diag(h)
        if self.cov == "diag":  # var = k - sum A^2 + sum s^2 A^2 = k + sum (s^2 - 1) A^2
            s2 = (F.softplus(self.L_vec) + 1e-6).pow(2)
            var = kd + _WeightedSq.apply(A, s2 - 1)
        else:
            SA = self.Ls().T @ A
            var = kd - A.pow(2).sum(0) + SA.pow(2).sum(0)
        self._A = A
        self._tgap = 1 - A.pow(2).sum() / kd.sum()  # normalised trace gap t/T of this batch
        return mu, var.clamp_min(1e-10), Kux

    def kl(self):
        if self.cov == "diag" and RECOMPUTE:  # same value as below, without forming the M x M diagonal matrix
            s = F.softplus(self.L_vec) + 1e-6
            return 0.5 * (s.pow(2).sum() + self.m @ self.m - self.M - 2 * torch.log(s).sum())
        Ls = self.Ls()
        return 0.5 * (Ls.pow(2).sum() + self.m @ self.m - self.M - 2 * torch.log(torch.diagonal(Ls)).sum())

    def data_term(self, y, mu, var, s2=None):
        s2 = self.noise if s2 is None else s2
        if self.objective == "elbo":
            return -0.5 * torch.log(2 * math.pi * s2) - 0.5 * ((y - mu).pow(2) + var) / s2
        v = s2 + var  # predictive log-likelihood
        return -0.5 * torch.log(2 * math.pi * v) - 0.5 * (y - mu).pow(2) / v

    def entropy(self, h):
        if self.reg == "nys":
            A = self._A
            if self.detach:  # recompute A with the kernel scale detached
                Z = self.Zf()
                Kuu = self.k(Z, Z, detach=True) + self.jitter() * torch.eye(self.M, dtype=h.dtype, device=h.device)
                A = torch.linalg.solve_triangular(torch.linalg.cholesky(Kuu), self.k(Z, h, detach=True), upper=False)
            G = A @ A.T  # the non-zero spectrum of A A^T equals that of Q = A^T A
            if float(torch.diagonal(G).sum().detach()) < 1e-12:  # no point of the batch inside any support: no penalty
                return G.sum() * 0.0
            return renyi_entropy(G, self.q)
        hs = h[: self.sub]
        return renyi_entropy(self.k(hs, hs, detach=self.detach), self.q)

    def loss(self, x, y, N):
        """Negative objective per training point."""
        if self.Xu is not None:  # one pass for anchors and batch, so both see the same spectral normalisation
            H = self.g(torch.cat([self.Xu, x]))
            Z, h = H[: self.M], H[self.M:]
        else:
            h, Z = self.g(x), None
        mu, var, _ = self.qf_h(h, Z)
        mu = mu + self.mean_at(x)
        out = -self.data_term(y, mu, var, self.noise_at(h)).mean() + self.kl() / N
        if self.lam > 0:
            out = out - self.lam * self.entropy(h)
        if self.tg > 0:
            out = out + self.tg * self._tgap
        return out

    @torch.no_grad()
    def predict(self, x):
        h = self.g(x)
        mu, var, Kux = self.qf_h(h)
        return mu + self.mean_at(x), var + self.noise_at(h), Kux


# ----------------------------------------------------------------------------- SNGP (Liu et al., 2020)
class SNGP(nn.Module):
    """Spectrally normalised residual extractor + random Fourier feature GP output layer.
    Trained on the Gaussian likelihood with a N(0, I) prior on the output weights; the predictive
    covariance is the exact (Gaussian-likelihood) Laplace posterior, computed once after training."""

    def __init__(self, features, D=1024, ls=1.0):
        super().__init__()
        self.g, self.D = features, D
        self.register_buffer("W", torch.randn(D, features.out_dim) / ls)
        self.register_buffer("b", 2 * math.pi * torch.rand(D))
        self.beta = nn.Parameter(torch.zeros(D))
        self.raw_noise = nn.Parameter(torch.tensor(math.log(math.expm1(0.1))))
        self.register_buffer("Sigma", torch.eye(D))

    @property
    def noise(self):
        return F.softplus(self.raw_noise) + 1e-6

    def phi(self, x):
        return math.sqrt(2.0 / self.D) * torch.cos(self.g(x) @ self.W.T + self.b)

    def loss(self, x, y, N):
        s2 = self.noise
        r = y - self.phi(x) @ self.beta
        nll = 0.5 * torch.log(2 * math.pi * s2) + 0.5 * r.pow(2) / s2
        return nll.mean() + 0.5 * self.beta.pow(2).sum() / N

    @torch.no_grad()
    def fit_posterior(self, X, bs=2048):
        P = torch.eye(self.D, dtype=X.dtype, device=X.device)
        for i in range(0, len(X), bs):
            F_ = self.phi(X[i:i + bs])
            P += F_.T @ F_ / self.noise
        self.Sigma = torch.linalg.inv(P)

    @torch.no_grad()
    def predict(self, x):
        F_ = self.phi(x)
        var = ((F_ @ self.Sigma) * F_).sum(1)
        return F_ @ self.beta, var + self.noise, None


# ----------------------------------------------------------------------------- deep ensembles
class DeepEnsemble(nn.Module):
    """Lakshminarayanan et al. (2017): K heteroscedastic MLPs (one hidden layer), Gaussian NLL,
    predictions combined as a uniform Gaussian mixture. Members are trained jointly (summed loss)."""

    def __init__(self, din, hidden=50, K=5):
        super().__init__()
        self.nets = nn.ModuleList([nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, 2)) for _ in range(K)])

    def _out(self, x):
        o = torch.stack([n(x) for n in self.nets])  # K x B x 2
        return o[..., 0], F.softplus(o[..., 1]) + 1e-6

    def loss(self, x, y, N):
        mu, var = self._out(x)
        return (0.5 * torch.log(2 * math.pi * var) + 0.5 * (y - mu).pow(2) / var).mean(1).sum()

    @torch.no_grad()
    def predict(self, x):
        mu, var = self._out(x)
        m = mu.mean(0)
        return m, (var + mu.pow(2)).mean(0) - m.pow(2), None


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def train_memory_bytes_unique(model, x, y, N):
    """As train_memory_bytes, but each saved storage is counted once (views and re-saves of the same
    tensor share memory). This is the figure reported in the paper."""
    seen = {}
    x, y = x.clone(), y.clone()  # a fresh batch, as in training (a slice would carry the whole data set's storage)

    def pack(t):
        try:
            st = t.untyped_storage()
            seen[(st.data_ptr(), t.device.type)] = st.nbytes()
        except (RuntimeError, NotImplementedError):
            seen[id(t)] = t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        l = model.loss(x, y, N)
    l.backward()
    model.zero_grad(set_to_none=True)
    esize = next(model.parameters()).element_size()
    pids = {p.untyped_storage().data_ptr() for p in model.parameters()}
    saved = sum(v for k, v in seen.items() if not (isinstance(k, tuple) and k[0] in pids))  # parameters counted below
    buf = sum(b.numel() * b.element_size() for b in model.buffers())
    return 4 * n_params(model) * esize + buf + saved


def train_memory_bytes(model, x, y, N):
    """Device-independent training footprint for one step:
    parameters + gradients + two Adam moments (4P) plus tensors saved for backward."""
    saved = [0]

    def pack(t):
        saved[0] += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        l = model.loss(x, y, N)
    l.backward()
    model.zero_grad(set_to_none=True)
    esize = next(model.parameters()).element_size()
    buf = sum(b.numel() * b.element_size() for b in model.buffers())
    return 4 * n_params(model) * esize + buf + saved[0]
