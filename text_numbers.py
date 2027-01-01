#!/usr/bin/env python3
"""Numbers quoted in the text that are not in a figure or table. Choose one or more sections:
  models       p_k, l_p, <cos gamma>, c2, z_gamma ratios (Sect. 2-4), long-chain limits (Eq. 15),
               N* estimates (Eq. 17)                                                 seconds
  r2           <R^2> from the propagator vs Eq. (6) at N = 10, 25, 40 (h = a/8)       ~2 min
  closure      J_bond vs J_free enhancements at N = 25 (h = a/8)                       ~2 min
  defects      defect-resolved closure at N = 25 (h = a/8): shares, mean number of defects,
               kinked closing joint (Eq. 16)                                           ~5 min
  evenodd      enhancements at N = 24, 25, 26 (h -> 0 from a/8, a/16)                  ~5 min
  seglength    segment-length test a' = a/2 (K2, l_p = 80a', p_k' = p_k/2),
               L = 24a..26a, h -> 0 from a'/4 and a'/8                                 ~15 min
  bending      grafted chain: <y^2> from Eq. (14) at N = 25, 100 and tip deflection at
               0.1, 1, 5 pN (N = 25)                                                   ~1 min
  quenched     force-extension with quenched defects (6e4 segments) vs annealed        ~15 min
Usage: python text_numbers.py models bending ...   (no argument: all sections)"""
import sys

import numpy as np
from scipy.optimize import fsolve

from dwlc_core import (A_NM, KT_PN_NM, MODELS, Propagator, bending_tip, closure, closure_by_defects,
                       cos_n, extrapolate, force_extension, kernel_mass, lp_over_a, make_P,
                       quenched_extension, shares_by_total, y2_linear, z_gamma)

want = set(sys.argv[1:]) or {"models", "r2", "closure", "defects", "evenodd", "seglength", "bending", "quenched"}
P = {k: make_P(*MODELS[k]) for k in MODELS}

if "models" in want:
    print("== models")
    c = {}
    for k in MODELS:
        Pk, parts = P[k]
        c[k] = cos_n(Pk)
        print("%-4s p_k=%.3f%%  <cos g>=%.6f  c2=%.4f  l_p/a=%.3f  z_gamma=%.5f"
              % (k, 100 * parts[0], c[k], cos_n(Pk, 2), lp_over_a(Pk), z_gamma(*MODELS[k])))
    for k in ("K1", "K2"):
        b = lambda x: (1 + x) / (1 - x)
        print("%s: z_gamma ratio %.3f; long-chain limit %.4f (l_p ratio %.4f); N* = pi^2 alpha/eps_k = %.0f"
              % (k, z_gamma(*MODELS[k]) / z_gamma(*MODELS["harm"]), b(c["harm"]) / b(c[k]),
                 lp_over_a(P["harm"][0]) / lp_over_a(P[k][0]), np.pi ** 2 * MODELS[k][0] / MODELS[k][1]))

if "r2" in want:
    print("== <R^2> check (h = a/8)")
    for k in MODELS:
        Pk = P[k][0]
        cc = cos_n(Pk)
        pr = Propagator(40, 0.125)
        C = pr.circ(kernel_mass(Pk, 48))
        q = pr.first_segment()
        x = (np.arange(pr.G) - pr.M) * pr.h
        R2 = (x[:, None] ** 2 + x[None, :] ** 2)
        out = []
        for N in range(2, 41):
            q = pr.advance(q, C)
            if N in (10, 25, 40):
                num = (q.sum(0) * R2).sum() * pr.h ** 2
                ex = N + 2 * sum((N - s) * cc ** s for s in range(1, N))
                out.append("N=%d %+.3f%%" % (N, 100 * (num / ex - 1)))
        print("%-4s " % k + "  ".join(out))

if "closure" in want:
    print("== closure conventions, N = 25, h = a/8")
    r = {k: closure(P[k][0], [25], 0.125)[25] for k in MODELS}
    for k in ("K1", "K2"):
        print("%s: J_bond ratio %.0f   J_free ratio %.0f" % (k, r[k]["bond"] / r["harm"]["bond"], r[k]["free"] / r["harm"]["free"]))

if "defects" in want:
    print("== defect decomposition, N = 25, h = a/8")
    for k in ("K1", "K2"):
        Jh, Jk = closure_by_defects(P[k][1], [25], 0.125)[25]
        sh = shares_by_total(Jh, Jk)
        tot = Jh.sum() + Jk.sum()
        mean = (np.arange(len(sh)) * sh).sum()
        print("%s: 0-1 %.2f%%  2 %.1f%%  3 %.1f%%  >=4 %.1f%%  <m> %.2f (unconstrained %.2f)  closing joint kinked %.1f%%  J sum %.5g"
              % (k, 100 * (sh[0] + sh[1]), 100 * sh[2], 100 * sh[3], 100 * sh[4:].sum(), mean,
                 25 * P[k][1][0], 100 * Jk.sum() / tot, tot))

if "evenodd" in want:
    print("== even-odd modulation (h -> 0)")
    Ns = [24, 25, 26]
    e = {}
    for k in MODELS:
        j8, j16 = closure(P[k][0], Ns, 0.125), closure(P[k][0], Ns, 0.0625)
        e[k] = {N: extrapolate(j8[N]["bond"], j16[N]["bond"]) for N in Ns}
    for k in ("K1", "K2"):
        print("%s/harm: " % k + "  ".join("N=%d %.0f" % (N, e[k][N] / e["harm"][N]) for N in Ns))

if "seglength" in want:
    print("== segment length a' = a/2 (units of a')")
    pk2 = P["K2"][1][0]

    def eqs(v):
        al, ek = v
        Pn, parts = make_P(al, ek, 0.4)
        return [lp_over_a(Pn) - 80.0, parts[0] - pk2 / 2]

    al, ek = fsolve(eqs, [58.9, 7.55], xtol=1e-12)
    ah = fsolve(lambda v: [lp_over_a(make_P(v[0])[0]) - 80.0], [40.0])[0]
    print("alpha' = %.3f  eps_k' = %.3f  p_k' = %.3f%%  harmonic alpha' = %.2f" % (al, ek, 100 * make_P(al, ek, 0.4)[1][0], ah))
    Ns = [48, 49, 50, 51, 52]
    res = {}
    for name, Pn in (("harm", make_P(ah)[0]), ("K2'", make_P(al, ek, 0.4)[0])):
        j4, j8 = closure(Pn, Ns, 0.25), closure(Pn, Ns, 0.125)
        res[name] = {N: extrapolate(j4[N]["bond"], j8[N]["bond"]) for N in Ns}
    print("enhancement: " + "  ".join("L=%.1fa %.0f" % (N / 2, res["K2'"][N] / res["harm"][N]) for N in Ns))

if "bending" in want:
    print("== bending response")
    for N in (25, 100):
        yh, yk = y2_linear(MODELS["harm"], N), y2_linear(MODELS["K2"], N)
        print("N=%d: <y^2>/a^2 harmonic %.3f  K2 %.3f  (K2 %+.1f%%)" % (N, yh, yk, 100 * (yk / yh - 1)))
    for f in (0.1, 1.0, 5.0):
        th, tk = bending_tip(MODELS["harm"], 25, f), bending_tip(MODELS["K2"], 25, f)
        print("N=25, f=%g pN: <y>/L harmonic %.4f  K2 %.4f  (K2 %+.1f%%)" % (f, th, tk, 100 * (tk / th - 1)))

if "quenched" in want:
    print("== quenched vs annealed defects")
    forces = np.logspace(np.log10(6e-3), np.log10(20.0), 25)
    for k in ("K1", "K2"):
        qn = quenched_extension(MODELS[k], forces)
        an = force_extension(MODELS[k], forces, nth=360)[:, 0]
        hm = force_extension(MODELS["harm"], forces, nth=360)[:, 0]
        dq = 100 * (qn / an - 1)
        print("%s: quenched vs annealed: %+.2f%% at %.3g pN, extreme %+.2f%% at %.3g pN; quenched vs harmonic within %.1f%%"
              % (k, dq[0], forces[0], dq[np.argmax(abs(dq))], forces[np.argmax(abs(dq))], np.max(abs(100 * (qn / hm - 1)))))
