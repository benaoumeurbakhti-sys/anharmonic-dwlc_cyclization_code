#!/usr/bin/env python3
"""Tables 2, 3 and 4: numerical convergence of J_bond (origin estimator, units a^-2).
  --table 2 : combined spatial and angular convergence at N = 25: h = a/4, a/8, a/16 with
              n_theta = 48, 96, 192 (K2: 48, 192), O(h^2) extrapolation and enhancement ratios.
              Needs about 3 GB of memory and 30 min.
  --table 3 : N = 25: h = a/2 ... a/16; n_theta = 48, 96, 192 and box half-width 26a, 31a, 40a
              (at h = a/4); capture radius r_c = 0.5a, a, 2a (at h = a/8); h -> 0 extrapolation;
              and the enhancements at r_c = 2a with both estimators extrapolated to h -> 0.
  --table 4 : N = 15 (h = a/2 ... a/16) and N = 50 (h = a/2 ... a/8), with extrapolation.
Without --table all three are computed."""
import argparse

from dwlc_core import MODELS, closure, extrapolate, make_P

ap = argparse.ArgumentParser()
ap.add_argument("--table", type=int, choices=(2, 3, 4))
a = ap.parse_args()
P = {k: make_P(*MODELS[k])[0] for k in MODELS}
H = {0.5: "a/2", 0.25: "a/4", 0.125: "a/8", 0.0625: "a/16"}


def J(k, N, h, nth=48, Lbox=None, rcs=()):
    return closure(P[k], [N], h, nth=nth, rcs=rcs, Lbox=Lbox)[N]


if a.table in (None, 2):
    print("Table 2  (N = 25, box 26a)")
    ext = {}
    for k, nths in (("harm", (48, 96, 192)), ("K1", (48, 96, 192)), ("K2", (48, 192))):
        for nth in nths:
            v = {h: J(k, 25, h, nth, Lbox=26)["bond"] for h in (0.25, 0.125, 0.0625)}
            ext[k, nth] = extrapolate(v[0.125], v[0.0625])
            print("%-4s n_theta=%-3d " % (k, nth) + "  ".join("h=%s %.5g" % (H[h], v[h]) for h in v)
                  + "  extrapolated %.5g" % ext[k, nth], flush=True)
    for k, nths in (("K1", (48, 96, 192)), ("K2", (48, 192))):
        print("%s/harm: " % k + "  ".join("n_theta=%d %.1f" % (n, ext[k, n] / ext["harm", n]) for n in nths))

if a.table in (None, 3):
    print("Table 3  (N = 25)")
    ext = {}
    for k in MODELS:
        v = {h: J(k, 25, h)["bond"] for h in H}
        ext[k] = extrapolate(v[0.125], v[0.0625])
        print("%-4s " % k + "  ".join("h=%s %.5g" % (H[h], v[h]) for h in v) + "  extrapolated %.4g" % ext[k], flush=True)
        print("     h=a/4: " + "  ".join("n_theta=%d %.7g" % (n, J(k, 25, 0.25, n)["bond"]) for n in (48, 96, 192)))
        print("     h=a/4: " + "  ".join("L_box=%da %.7g" % (L, J(k, 25, 0.25, Lbox=L)["bond"]) for L in (26, 31, 40)))
        r = J(k, 25, 0.125, rcs=(0.5, 1.0, 2.0))
        print("     h=a/8: r_c->0 %.4g  " % r["bond"] + "  ".join("r_c=%ga %.4g" % (rc, r["disk"][rc]) for rc in r["disk"]))
    d2 = {}
    for k in MODELS:
        d8, d16 = J(k, 25, 0.125, rcs=(2.0,))["disk"][2.0], J(k, 25, 0.0625, rcs=(2.0,))["disk"][2.0]
        d2[k] = extrapolate(d8, d16)
    print("enhancement, h->0: r_c->0  K1 %.0f  K2 %.0f;  r_c=2a  K1 %.0f  K2 %.0f"
          % (ext["K1"] / ext["harm"], ext["K2"] / ext["harm"], d2["K1"] / d2["harm"], d2["K2"] / d2["harm"]))

if a.table in (None, 4):
    print("Table 4")
    for N, hs in ((15, (0.5, 0.25, 0.125, 0.0625)), (50, (0.5, 0.25, 0.125))):
        v = {k: [J(k, N, h)["bond"] for h in hs] for k in MODELS}
        for i, h in enumerate(hs):
            print("N=%d h=%-4s " % (N, H[h]) + "  ".join("%s %.5g" % (k, v[k][i]) for k in MODELS)
                  + "  K1/harm %.3g" % (v["K1"][i] / v["harm"][i]), flush=True)
        e = {k: extrapolate(v[k][-2], v[k][-1]) for k in MODELS}
        print("N=%d extrapolated " % N + "  ".join("%s %.5g" % (k, e[k]) for k in MODELS) + "  K1/harm %.3g" % (e["K1"] / e["harm"]))
