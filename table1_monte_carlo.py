#!/usr/bin/env python3
"""Table 1: Monte Carlo validation of the propagator at N = 25, at matched capture radius r_c.
  K1, K2 : direct sampling of P(gamma) (1.0e8 and 1.4e8 samples) vs propagator at h = a/8;
  harmonic (alpha = 20): importance sampling (1.5e8 samples) vs propagator extrapolated from
           h = a/8 and a/16.
  --ladder : also the direct-sampling check for harmonic chains with alpha = 2, 5, 10 (r_c = a).
  --samples-scale x : multiply every sample count by x (e.g. 0.01 for a quick test).
About 20 min on 4 cores at full sample counts."""
import argparse

from dwlc_core import MODELS, closure, direct_mc, extrapolate, is_mc_harmonic, make_P

ap = argparse.ArgumentParser()
ap.add_argument("--ladder", action="store_true")
ap.add_argument("--samples-scale", type=float, default=1.0)
a = ap.parse_args()
N = 25


def row(name, rc, mc, prop):
    m, se = mc
    print("%-9s r_c=%-5g MC (%.4e +- %.1e)  propagator %.4e  ratio %.3f" % (name, rc, m, se, prop, prop / m))


for k, rcs, ns in (("K1", (1.5, 1.0, 0.75), 1.0e8), ("K2", (2.0, 1.5, 1.0), 1.4e8)):
    P = make_P(*MODELS[k])[0]
    prop = closure(P, [N], 0.125, rcs=rcs)[N]["disk"]
    mc = direct_mc(MODELS[k], N, rcs, int(ns * a.samples_scale), seed=1 if k == "K1" else 2)
    for rc in rcs:
        row(k, rc, mc[rc], prop[rc])

rcs = (2.0, 1.0, 0.5)
P = make_P(20.0)[0]
d8, d16 = closure(P, [N], 0.125, rcs=rcs)[N]["disk"], closure(P, [N], 0.0625, rcs=rcs)[N]["disk"]
mc = is_mc_harmonic(20.0, N, rcs, int(1.5e8 * a.samples_scale))
for rc in rcs:
    row("harmonic", rc, mc[rc], extrapolate(d8[rc], d16[rc]))

if a.ladder:
    for al in (2.0, 5.0, 10.0):
        par = (al, None, None)
        prop = closure(make_P(al)[0], [N], 0.125, rcs=(1.0,))[N]["disk"][1.0]
        row("alpha=%g" % al, 1.0, direct_mc(par, N, (1.0,), int(1e8 * a.samples_scale), seed=3)[1.0], prop)
