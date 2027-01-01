"""
dwlc_core.py - shared routines for
"Rare bending defects and short-chain cyclization in a discrete wormlike chain"

Two-dimensional discrete wormlike chain of N segments of length a (all lengths in units of a).
Each joint has the turning-angle density (Eq. 2)

    P(gamma) = [exp(-alpha gamma^2/2) + exp(-eps_k) exp(-alpha_k gamma^2/2)] / z_gamma

on (-pi, pi]. A model is a tuple (alpha, eps_k, alpha_k); eps_k = None gives the harmonic chain.

Contents
  models and single-joint statistics ... make_P, cos_n, lp_over_a, matched_alpha
  real-space propagator (Sect. 5) ...... Propagator, closure, closure_by_defects, shares_by_total
  transfer matrices (Sect. 7) .......... force_extension, quenched_extension, bending_tip, y2_linear
  Monte Carlo (Sects. 6 and 10) ........ sample_gamma, direct_mc, is_mc_harmonic, closed_configs, min_separation
  plotting helpers ..................... style, panel_letter, COLORS
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

# ------------------------------------------------------------------ models
MODELS = {"harm": (20.0, None, None),      # harmonic WLC, l_p = 40a
          "K1": (20.0, 6.0, 0.4),          # fixed elastic core, p_k = 1.643 %, l_p = 27.93a
          "K2": (29.4266, 6.5, 0.4)}       # l_p-matched control, p_k = 1.214 %, l_p = 40.00a
KT_PN_NM = 4.11                            # k_B T at 298 K (pN nm)
A_NM = 1.25                                # segment length (nm), about 3.7 bp
BP_PER_SEGMENT = 3.7


def make_P(alpha, eps_k=None, alpha_k=None):
    """Normalised P(gamma). Returns (P, (p_k, P_h, P_k)) with P = (1-p_k) P_h + p_k P_k (Eq. 3)."""
    wh = lambda g: np.exp(-0.5 * alpha * g * g)
    zh = quad(wh, -np.pi, np.pi, epsabs=1e-14, epsrel=1e-13)[0]
    if eps_k is None:
        return (lambda g: wh(g) / zh), (0.0, lambda g: wh(g) / zh, None)
    wk = lambda g: np.exp(-eps_k) * np.exp(-0.5 * alpha_k * g * g)
    zk = quad(wk, -np.pi, np.pi, epsabs=1e-16, epsrel=1e-13)[0]
    Z = zh + zk
    return (lambda g: (wh(g) + wk(g)) / Z), (zk / Z, lambda g: wh(g) / zh, lambda g: wk(g) / zk)


def z_gamma(alpha, eps_k=None, alpha_k=None):
    """Single-joint partition function z_gamma (Eq. 5)."""
    z = quad(lambda g: np.exp(-0.5 * alpha * g * g), -np.pi, np.pi, epsabs=1e-14)[0]
    if eps_k is not None:
        z += quad(lambda g: np.exp(-eps_k) * np.exp(-0.5 * alpha_k * g * g), -np.pi, np.pi, epsabs=1e-16)[0]
    return z


def cos_n(P, n=1):
    """<cos(n gamma)>."""
    return quad(lambda g: P(g) * np.cos(n * g), -np.pi, np.pi, epsabs=1e-14, epsrel=1e-13, limit=200)[0]


def lp_over_a(P):
    """Persistence length l_p/a = -1/ln<cos gamma>."""
    return -1.0 / np.log(cos_n(P, 1))


def matched_alpha(eps_k, alpha_k, lp=40.0):
    """Core stiffness alpha giving l_p = lp exactly (lower branch below the l_p maximum)."""
    f = lambda al: lp_over_a(make_P(al, eps_k, alpha_k)[0])
    peak = minimize_scalar(lambda al: -f(al), bounds=(5, 400), method="bounded", options={"xatol": 1e-4})
    if -peak.fun < lp:
        raise ValueError("l_p = %g unreachable for eps_k=%g, alpha_k=%g (maximum %.2f)" % (lp, eps_k, alpha_k, -peak.fun))
    return brentq(lambda al: f(al) - lp, 5.0, peak.x, xtol=1e-10)


def lp_maximum(eps_k, alpha_k):
    """Largest l_p/a reachable by stiffening the core at fixed (eps_k, alpha_k), and the alpha where it occurs."""
    f = lambda al: lp_over_a(make_P(al, eps_k, alpha_k)[0])
    r = minimize_scalar(lambda al: -f(al), bounds=(5, 400), method="bounded", options={"xatol": 1e-4})
    return -r.fun, r.x


# ------------------------------------------------------------------ real-space propagator
def kernel_mass(P, nth):
    """hat P_j = P(gamma_j) dtheta, gamma_j = j dtheta reduced to [-pi, pi)."""
    dth = 2 * np.pi / nth
    g = (np.arange(nth) * dth + np.pi) % (2 * np.pi) - np.pi
    return P(g) * dth


class Propagator:
    """q[j, x, y]: position density on a node-centred grid of spacing h, probability mass in angular
    bin j (theta_j = j dtheta). Box half-width Lbox (default (N+1)a, so no periodic image is reached)."""

    def __init__(self, N, h, nth=48, Lbox=None):
        self.h, self.nth = h, nth
        self.M = int(round(((N + 1) if Lbox is None else Lbox) / h))
        self.G = 2 * self.M + 1
        self.dth = 2 * np.pi / nth
        th = self.dth * np.arange(nth)
        d = np.stack([np.cos(th), np.sin(th)], 1) / h
        self.ix = np.floor(d).astype(int)
        self.fx = d - self.ix

    def circ(self, Phat):
        j = np.arange(self.nth)
        return Phat[(j[:, None] - j[None, :]) % self.nth]       # C[j', j] = hat P[j' - j]

    def shift(self, a, j):
        """a(R) -> a(R - a t_j): bilinear weights summing to one (mass conserving)."""
        (ix, iy), (fx, fy) = self.ix[j], self.fx[j]
        out = (1 - fx) * (1 - fy) * np.roll(a, (ix, iy), (0, 1))
        out += fx * (1 - fy) * np.roll(a, (ix + 1, iy), (0, 1))
        out += (1 - fx) * fy * np.roll(a, (ix, iy + 1), (0, 1))
        out += fx * fy * np.roll(a, (ix + 1, iy + 1), (0, 1))
        return out

    def first_segment(self):
        """p_1: one segment from the origin along theta_1 = 0."""
        q = np.zeros((self.nth, self.G, self.G))
        delta = np.zeros((self.G, self.G))
        delta[self.M, self.M] = 1.0 / self.h ** 2
        q[0] = self.shift(delta, 0)
        return q

    def advance(self, q, C):
        """Eq. (9): angular convolution, then translation by a t(theta')."""
        q2 = np.tensordot(C, q, axes=(1, 0))
        for j in range(self.nth):
            q2[j] = self.shift(q2[j], j)
        return q2

    def origin(self, q):
        """Origin-cell estimator of the return density."""
        return q[..., self.M, self.M]

    def disk(self, q, rc):
        """Average of the density over the grid nodes with |R| < rc."""
        x = (np.arange(self.G) - self.M) * self.h
        mask = (x[:, None] ** 2 + x[None, :] ** 2) < rc ** 2
        return q[..., mask].sum(-1) / mask.sum()


def closure(P, Nlist, h, nth=48, rcs=(), Lbox=None):
    """One propagation to max(Nlist). Returns N -> dict(bond=J_bond, free=J_free, disk={rc: J_bond disk})
    (Eqs. 7, 8, 10), in units of a^-2."""
    Nlist = sorted(set(Nlist))
    pr = Propagator(max(Nlist), h, nth, Lbox)
    Ph = kernel_mass(P, nth)
    C = pr.circ(Ph)
    close = Ph[(0 - np.arange(nth)) % nth] / pr.dth                # P(theta_1 - theta_j) as a density
    q = pr.first_segment()
    out = {}
    for N in range(2, max(Nlist) + 1):
        q = pr.advance(q, C)
        if N in Nlist:
            o = pr.origin(q)
            out[N] = dict(bond=float((o * close).sum()), free=float(o.sum()),
                          disk={rc: float((pr.disk(q, rc) * close).sum()) for rc in rcs})
    return out


def extrapolate(j_coarse, j_fine):
    """O(h^2) Richardson extrapolation from spacings h and h/2."""
    return (4.0 * j_fine - j_coarse) / 3.0


def closure_by_defects(parts, Nlist, h, nth=48, mmax=6):
    """Defect-resolved closure density (Eq. 16). m = number of kinked interior joints, m >= mmax in the
    last bin. Returns N -> (Jh[m], Jk[m]) with the closing joint harmonic (Jh) or kinked (Jk)."""
    pk, Ph_fun, Pk_fun = parts
    Nlist = sorted(set(Nlist))
    pr = Propagator(max(Nlist), h, nth)
    mh = kernel_mass(lambda g: (1 - pk) * Ph_fun(g), nth)
    mk = kernel_mass(lambda g: pk * Pk_fun(g), nth)
    Ch, Ck = pr.circ(mh), pr.circ(mk)
    j = np.arange(nth)
    close_h, close_k = mh[(0 - j) % nth] / pr.dth, mk[(0 - j) % nth] / pr.dth
    S = mmax + 1
    q = [pr.first_segment()] + [np.zeros((nth, pr.G, pr.G)) for _ in range(S - 1)]
    out = {}
    for N in range(2, max(Nlist) + 1):
        new = []
        for m in range(S):
            t = np.tensordot(Ch, q[m], axes=(1, 0))
            if m >= 1:
                t += np.tensordot(Ck, q[m - 1], axes=(1, 0))
            if m == S - 1:
                t += np.tensordot(Ck, q[m], axes=(1, 0))
            for jj in range(nth):
                t[jj] = pr.shift(t[jj], jj)
            new.append(t)
        q = new
        if N in Nlist:
            out[N] = (np.array([(pr.origin(q[m]) * close_h).sum() for m in range(S)]),
                      np.array([(pr.origin(q[m]) * close_k).sum() for m in range(S)]))
    return out


def shares_by_total(Jh, Jk):
    """Share of J by the TOTAL number of kinked joints (closing joint included), index = number."""
    tot = np.zeros(len(Jh) + 1)
    tot[:len(Jh)] += Jh
    tot[1:] += Jk
    return tot / tot.sum()


HERE = Path(__file__).resolve().parent


def cyclization_curves(cache=HERE / "cyclization_data.json", Nmin=8, Nsplice=45, Nmax=70):
    """J_bond(N) for harm, K1, K2: h = a/8 for N <= 45, h = a/4 for 45 < N <= 70; J_free for N <= 45
    (h = a/8). Computed once (about 10 min) and cached in cyclization_data.json; figure4.py and
    figure6.py both read it. Delete the file to recompute."""
    path = Path(cache)
    if path.exists():
        return json.loads(path.read_text())
    data = {}
    for k, par in MODELS.items():
        t = time.time()
        P = make_P(*par)[0]
        r8 = closure(P, range(Nmin, Nsplice + 1), 0.125)
        r4 = closure(P, range(Nsplice, Nmax + 1), 0.25)
        data[k] = dict(N=list(range(Nmin, Nmax + 1)),
                       bond=[r8[N]["bond"] for N in range(Nmin, Nsplice + 1)] + [r4[N]["bond"] for N in range(Nsplice + 1, Nmax + 1)],
                       free=[r8[N]["free"] for N in range(Nmin, Nsplice + 1)],
                       splice=[r8[Nsplice]["bond"], r4[Nsplice]["bond"]])
        print("cyclization curve %s done (%.0f s)" % (k, time.time() - t), flush=True)
    path.write_text(json.dumps(data))
    return data


# ------------------------------------------------------------------ transfer matrices
def _angles(nth):
    th = 2 * np.pi * np.arange(nth) / nth
    g = (th[:, None] - th[None, :] + np.pi) % (2 * np.pi) - np.pi
    return th, g


def _weights(par, g, scale_k=1.0):
    alpha, ek, ak = par
    w = np.exp(-0.5 * alpha * g * g)
    if ek is not None:
        w = w + scale_k * np.exp(-ek) * np.exp(-0.5 * ak * g * g)
    return w


def force_extension(par, forces, nth=720):
    """Long-chain force-extension (Eqs. 12-13) and kink fraction p_k(f) = -d ln(lambda)/d eps_k.
    forces in pN. Returns array (len(forces), 2): <R_x>/L, p_k (NaN for the harmonic chain)."""
    th, g = _angles(nth)
    out = []
    for f in forces:
        e = np.exp(0.5 * f * A_NM / KT_PN_NM * np.cos(th))

        def top(sk):
            ev, V = np.linalg.eigh(_weights(par, g, sk) * e[:, None] * e[None, :])
            return ev[-1], V[:, -1]

        _, v = top(1.0)
        ext = (v * v * np.cos(th)).sum() / (v * v).sum()
        pk = np.nan
        if par[1] is not None:
            d = 1e-4
            pk = (np.log(top(np.exp(d))[0]) - np.log(top(np.exp(-d))[0])) / (2 * d)
        out.append((ext, pk))
    return np.array(out)


def quenched_extension(par, forces, nth=360, nseg=60000, burn=2000, seed=11):
    """Force-extension with QUENCHED defects: exactly p_k*nseg joints frozen in the kinked state at
    random positions; extension from the derivative of the disorder-averaged free energy per segment."""
    alpha, ek, ak = par
    pk = make_P(*par)[1][0]
    th, g = _angles(nth)
    dth = 2 * np.pi / nth
    Kh = make_P(alpha)[0](g) * dth
    Kk = make_P(ak)[0](g) * dth
    rng = np.random.default_rng(seed)
    states = np.zeros(nseg, bool)
    states[:int(round(pk * nseg))] = True
    rng.shuffle(states)
    res = []
    for f in forces:
        b = f * A_NM / KT_PN_NM
        vals = []
        for bb in (b * (1 - 1e-3), b * (1 + 1e-3)):
            e = np.exp(bb * np.cos(th))
            Th, Tk = Kh * e[:, None], Kk * e[:, None]
            v = np.ones(nth) / nth
            L = 0.0
            for i in range(nseg):
                v = (Tk if states[i] else Th) @ v
                s = v.sum()
                v /= s
                if i >= burn:
                    L += np.log(s)
            vals.append(L / (nseg - burn))
        res.append((vals[1] - vals[0]) / (2e-3 * b))
    return np.array(res)


def y2_linear(par, N):
    """Eq. (14): <y^2>/a^2 of the free end of a grafted chain (theta_1 = 0)."""
    P = make_P(*par)[0]
    c1, c2 = cos_n(P, 1), cos_n(P, 2)
    s = 0.0
    for i in range(1, N + 1):
        s += 0.5 * (1 - c2 ** (i - 1))
        for j in range(i + 1, N + 1):
            s += c1 ** (j - i) * (1 - c2 ** (i - 1))
    return s


def bending_tip(par, N, f, nth=1440):
    """<y>/L of a grafted chain (first segment along x) under a transverse end force f (pN)."""
    P = make_P(*par)[0]
    th, g = _angles(nth)
    K = P(g) * (2 * np.pi / nth)

    def lnZ(b):
        v = np.zeros(nth)
        v[0] = 1.0
        e = np.exp(b * np.sin(th))
        L = 0.0
        for _ in range(N - 1):
            v = e * (K @ v)
            s = v.sum()
            v /= s
            L += np.log(s)
        return L

    b = f * A_NM / KT_PN_NM
    d = 1e-4 * max(b, 1e-3)
    return (lnZ(b + d) - lnZ(b - d)) / (2 * d) / N


# ------------------------------------------------------------------ Monte Carlo
def sample_gamma(rng, shape, par):
    """Turning angles drawn exactly from P(gamma) (two-state mixture, truncated to (-pi, pi])."""
    alpha, ek, ak = par
    pk = make_P(*par)[1][0] if ek is not None else 0.0
    g = rng.standard_normal(shape) / np.sqrt(alpha)
    if pk > 0:
        kk = rng.random(shape) < pk
        gk = rng.standard_normal(kk.sum()) / np.sqrt(ak)
        bad = np.abs(gk) > np.pi
        while bad.any():
            gk[bad] = rng.standard_normal(bad.sum()) / np.sqrt(ak)
            bad = np.abs(gk) > np.pi
        g[kk] = gk
    bad = np.abs(g) > np.pi
    while bad.any():
        g[bad] = rng.standard_normal(bad.sum()) / np.sqrt(alpha)
        bad = np.abs(g) > np.pi
    return g


def _chain(g):
    th = np.concatenate([np.zeros((g.shape[0], 1)), np.cumsum(g, 1)], 1)
    return th, np.cumsum(np.cos(th), 1), np.cumsum(np.sin(th), 1)


def direct_mc(par, N, rcs, nsamp, seed=1, batch=1_000_000):
    """Disk-averaged bond-weighted closure density by direct sampling. Returns {rc: (mean, standard error)}."""
    P = make_P(*par)[0]
    rng = np.random.default_rng(seed)
    acc = {rc: [0.0, 0.0] for rc in rcs}
    n = 0
    while n < nsamp:
        B = min(batch, int(nsamp - n))
        th, x, y = _chain(sample_gamma(rng, (B, N - 1), par))
        R2 = x[:, -1] ** 2 + y[:, -1] ** 2
        wc = P((-th[:, -1] + np.pi) % (2 * np.pi) - np.pi)
        for rc in rcs:
            v = wc * (R2 < rc * rc) / (np.pi * rc * rc)
            acc[rc][0] += v.sum()
            acc[rc][1] += (v * v).sum()
        n += B
    return {rc: (s / n, np.sqrt((s2 / n - (s / n) ** 2) / n)) for rc, (s, s2) in acc.items()}


def is_mc_harmonic(alpha, N, rcs, nsamp, seed=20270101, batch=500_000):
    """Importance sampling for the harmonic chain: proposal = equal mixture of Gaussians centred on
    +2pi/N and -2pi/N (width alpha^-1/2); exact weights. Returns {rc: (mean, standard error)}."""
    P = make_P(alpha)[0]
    sig, mu, nj = alpha ** -0.5, 2 * np.pi / N, N - 1
    rng = np.random.default_rng(seed)
    acc = {rc: [0.0, 0.0] for rc in rcs}
    n = 0
    while n < nsamp:
        B = min(batch, int(nsamp - n))
        s = rng.choice([-1.0, 1.0], size=(B, 1))
        g = s * mu + sig * rng.standard_normal((B, nj))
        ok = np.all(np.abs(g) < np.pi, axis=1)
        lq = np.logaddexp((-0.5 * ((g - mu) / sig) ** 2).sum(1), (-0.5 * ((g + mu) / sig) ** 2).sum(1)) \
            + np.log(0.5) - nj * np.log(sig * np.sqrt(2 * np.pi))
        with np.errstate(divide="ignore"):
            lw = np.log(P(g)).sum(1) - lq
        th, x, y = _chain(g)
        R2 = x[:, -1] ** 2 + y[:, -1] ** 2
        wc = np.exp(lw) * P((-th[:, -1] + np.pi) % (2 * np.pi) - np.pi) * ok
        for rc in rcs:
            v = wc * (R2 < rc * rc) / (np.pi * rc * rc)
            acc[rc][0] += v.sum()
            acc[rc][1] += (v * v).sum()
        n += B
    return {rc: (s / n, np.sqrt((s2 / n - (s / n) ** 2) / n)) for rc, (s, s2) in acc.items()}


def closed_configs(par, N, nsamp, rc=1.0, seed=1, batch=500_000):
    """Direct sampling; keeps configurations closing within rc. Returns (closing weights, bead positions)."""
    P = make_P(*par)[0]
    rng = np.random.default_rng(seed)
    W, PTS = [], []
    n = 0
    while n < nsamp:
        th, x, y = _chain(sample_gamma(rng, (batch, N - 1), par))
        sel = x[:, -1] ** 2 + y[:, -1] ** 2 < rc * rc
        if sel.any():
            W.append(P((-th[sel, -1] + np.pi) % (2 * np.pi) - np.pi))
            p = np.zeros((sel.sum(), N + 1, 2))
            p[:, 1:, 0], p[:, 1:, 1] = x[sel], y[sel]
            PTS.append(p)
        n += batch
    return np.concatenate(W), np.concatenate(PTS), n


def closed_configs_harmonic_is(alpha, N, nbatch=8, batch=200_000, keep=5000, rc=1.0, seed=99):
    """Importance-sampled closed harmonic configurations (weights include importance and closing weights)."""
    P = make_P(alpha)[0]
    sig, mu, nj = alpha ** -0.5, 2 * np.pi / N, N - 1
    rng = np.random.default_rng(seed)
    W, PTS = [], []
    for _ in range(nbatch):
        s = rng.choice([-1.0, 1.0], (batch, 1))
        g = s * mu + sig * rng.standard_normal((batch, nj))
        lq = np.logaddexp((-0.5 * ((g - mu) / sig) ** 2).sum(1), (-0.5 * ((g + mu) / sig) ** 2).sum(1)) \
            + np.log(0.5) - nj * np.log(sig * np.sqrt(2 * np.pi))
        with np.errstate(divide="ignore"):
            lw = np.log(P(g)).sum(1) - lq
        th, x, y = _chain(g)
        sel = np.nonzero(x[:, -1] ** 2 + y[:, -1] ** 2 < rc * rc)[0][:keep]
        W.append(np.exp(lw[sel]) * P((-th[sel, -1] + np.pi) % (2 * np.pi) - np.pi))
        p = np.zeros((len(sel), N + 1, 2))
        p[:, 1:, 0], p[:, 1:, 1] = x[sel], y[sel]
        PTS.append(p)
    return np.concatenate(W), np.concatenate(PTS)


def _seg_dist(P0, P1, Q0, Q1):
    """Minimum distance between 2D segments P0P1 and Q0Q1 (zero if they cross)."""
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    r, s, qp = P1 - P0, Q1 - Q0, Q0 - P0
    rxs = cross(r, s)
    with np.errstate(divide="ignore", invalid="ignore"):
        t, u = cross(qp, s) / rxs, cross(qp, r) / rxs
    inter = (np.abs(rxs) > 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)

    def pt_seg(p, a, b):
        ab = b - a
        tt = np.clip(((p - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
        return np.linalg.norm(p - (a + tt[..., None] * ab), axis=-1)

    d = np.minimum.reduce([pt_seg(P0, Q0, Q1), pt_seg(P1, Q0, Q1), pt_seg(Q0, P0, P1), pt_seg(Q1, P0, P1)])
    return np.where(inter, 0.0, d)


def min_separation(pts, N, kmin, chunk=2000):
    """Minimum distance between segments separated by at least kmin segments along the ring."""
    I, J = np.triu_indices(N, 1)
    cyc = np.minimum(J - I, N - (J - I))
    I, J = I[cyc >= kmin], J[cyc >= kmin]
    out = np.empty(len(pts))
    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk]
        out[s:s + chunk] = _seg_dist(p[:, I], p[:, I + 1], p[:, J], p[:, J + 1]).min(1)
    return out


# ------------------------------------------------------------------ plotting
COLORS = {"harm": "#1f4ea1", "K1": "#c62828", "K2": "#2e7d32"}
STYLES = {"harm": "-", "K1": "-", "K2": "--"}
LABELS = {"harm": "harmonic", "K1": "K1", "K2": "K2"}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
