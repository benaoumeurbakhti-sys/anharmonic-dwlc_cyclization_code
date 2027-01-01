#!/usr/bin/env python3
"""Figure 4 (fig3.pdf): short-chain cyclization.
 (a) J_bond(N) (units a^-2) for the harmonic WLC, K1 and K2, N = 8..70 (h = a/8 for N <= 45,
     h = a/4 above), with a base-pair axis (a = 3.7 bp) and the 50-120 bp window shaded;
 (b) enhancement J_kink/J_harm, bond-weighted (N <= 70) and free-end (N <= 45) closure, with the
     exact long-chain limits of Eq. (15).
The curves are computed once by dwlc_core.cyclization_curves (about 10 min on 4 cores) and cached
in cyclization_data.json, which figure6.py also reads."""
import numpy as np

from dwlc_core import BP_PER_SEGMENT, COLORS, HERE, MODELS, cos_n, cyclization_curves, make_P, style

d = cyclization_curves()
N = np.array(d["harm"]["N"])
Nf = N[:len(d["harm"]["free"])]
Jb = {k: np.array(d[k]["bond"]) for k in MODELS}
Jf = {k: np.array(d[k]["free"]) for k in MODELS}
for k in MODELS:
    a8, a4 = d[k]["splice"]
    print("%-4s splice at N=45: h=a/8 %.4g, h=a/4 %.4g (%.2f%%)" % (k, a8, a4, 100 * (a4 / a8 - 1)))
c = {k: cos_n(make_P(*MODELS[k])[0]) for k in MODELS}
beff = {k: (1 + c[k]) / (1 - c[k]) for k in MODELS}
lim = {k: beff["harm"] / beff[k] for k in ("K1", "K2")}
print("long-chain limits: K1 %.4f, K2 %.4f" % (lim["K1"], lim["K2"]))
for n in (25, 45, 60, 70):
    i = list(N).index(n)
    print("N=%d: K1/harm %.3g, K2/harm %.3g" % (n, Jb["K1"][i] / Jb["harm"][i], Jb["K2"][i] / Jb["harm"][i]))

plt = style()
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.08, 2.9), layout="constrained")
lab = {"harm": r"harmonic WLC, $l_p=40a$", "K1": r"K1 kinkable, $l_p=27.9a$",
       "K2": r"K2 kinkable, $l_p=40.0a$ (matched)"}
for k, ls in (("harm", "-"), ("K1", "-"), ("K2", "--")):
    axA.semilogy(N, Jb[k], color=COLORS[k], ls=ls, lw=1.5, label=lab[k])
axA.axvspan(50 / BP_PER_SEGMENT, 120 / BP_PER_SEGMENT, color="0.88", zorder=0)
axA.set_xlabel("segments $N$")
axA.set_ylabel(r"$J$ $(a^{-2})$")
axA.legend(loc="lower right", fontsize=7)
m = N >= 14
axB.semilogy(N[m], Jb["K1"][m] / Jb["harm"][m], color=COLORS["K1"], lw=1.6, label="K1, bond-weighted closure")
mf = Nf >= 14
axB.semilogy(Nf[mf], Jf["K1"][mf] / Jf["harm"][mf], color=COLORS["K1"], ls=":", lw=1.4, label="K1, free-end closure")
axB.semilogy(N[m], Jb["K2"][m] / Jb["harm"][m], color=COLORS["K2"], ls="--", lw=1.6,
             label=r"K2 ($l_p$ matched), bond-weighted")
axB.semilogy(Nf[mf], Jf["K2"][mf] / Jf["harm"][mf], color=COLORS["K2"], ls=":", lw=1.4, label="K2, free-end closure")
axB.axhline(lim["K1"], color=COLORS["K1"], ls="-.", lw=0.9)
axB.axhline(lim["K2"], color=COLORS["K2"], ls="-.", lw=0.9)
axB.axhspan(1e2, 1e3, color="0.88", zorder=0)
axB.text(69, 3e2, "range indicated\nby experiment", ha="right", va="center", fontsize=7, color="0.35")
axB.set_xlabel("segments $N$")
axB.set_ylabel(r"$J_{\rm kink}/J_{\rm harm}$")
axB.legend(loc="upper right", fontsize=7)
for ax, t in ((axA, "(a)"), (axB, "(b)")):
    top = ax.secondary_xaxis("top", functions=(lambda x: x * BP_PER_SEGMENT, lambda x: x / BP_PER_SEGMENT))
    top.set_xlabel("base pairs")
    ax.set_title(t, loc="left", fontsize=9)
fig.savefig(HERE / "fig3.pdf")
print("wrote fig3.pdf")
