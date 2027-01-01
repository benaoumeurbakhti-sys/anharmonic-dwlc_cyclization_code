#!/usr/bin/env python3
"""Figure 5 (fig6.pdf): defect statistics and defect-stiffness dependence.
 (a,b) share of J_bond carried by closed configurations with 0-1, 2, 3 and >=4 kinked joints
       (closing joint included), Eq. (16), for K1 and K2, N = 14..45 (h = a/4, 48 bins, r_c -> 0);
 (c) enhancement at N = 25 for persistence-length-matched chains (l_p = 40a) versus p_k for
     alpha_k = 0.05, 0.4, 1, 2 (h -> 0 from h = a/8 and a/16; bars: range over N = 24, 25, 26).
About 10 min on 4 cores. Results are cached in figure5_data.json; --replot redraws from it."""
import json
import sys
import time

import numpy as np

from dwlc_core import (HERE, MODELS, closure, closure_by_defects, extrapolate, make_P,
                       matched_alpha, panel_letter, shares_by_total, style)

CACHE = HERE / "figure5_data.json"
FAMILIES = {0.05: [7.0, 7.5, 8.0, 9.0, 10.0], 0.4: [6.25, 6.5, 7.0, 7.5, 8.0, 9.0],
            1.0: [5.5, 6.0, 7.0, 8.0, 9.0], 2.0: [4.75, 5.0, 6.0, 7.0, 8.0]}


def J_extrap(P, Ns=(24, 25, 26)):
    j8, j16 = closure(P, Ns, 0.125), closure(P, Ns, 0.0625)
    return {N: extrapolate(j8[N]["bond"], j16[N]["bond"]) for N in Ns}


def compute():
    t0 = time.time()
    Ns = list(range(14, 46))
    data = {"N": Ns, "shares": {}, "matched": []}
    for k in ("K1", "K2"):
        dec = closure_by_defects(make_P(*MODELS[k])[1], Ns, 0.25)
        sh = [shares_by_total(*dec[N]) for N in Ns]
        data["shares"][k] = [[s[0] + s[1], s[2], s[3], s[4:].sum()] for s in sh]
        print("decomposition %s done (%.0f s)" % (k, time.time() - t0), flush=True)
    Jh = J_extrap(make_P(20.0)[0])
    for ak, eks in FAMILIES.items():
        for ek in eks:
            alpha = matched_alpha(ek, ak, 40.0)
            P, parts = make_P(alpha, ek, ak)
            Jk = J_extrap(P)
            data["matched"].append(dict(alpha_k=ak, eps_k=ek, alpha=alpha, p_k=parts[0],
                                        enh={str(N): Jk[N] / Jh[N] for N in Jk}))
            print("alpha_k=%g eps_k=%g: alpha=%.4f p_k=%.3f%% enhancement(25)=%.1f (%.0f s)"
                  % (ak, ek, alpha, 100 * parts[0], data["matched"][-1]["enh"]["25"], time.time() - t0), flush=True)
    CACHE.write_text(json.dumps(data))
    return data


data = json.loads(CACHE.read_text()) if "--replot" in sys.argv else compute()
from matplotlib.ticker import FuncFormatter

Ns = np.array(data["N"])
F = {k: np.array(v) for k, v in data["shares"].items()}
i25 = list(Ns).index(25)
print("shares at N=25 (0-1, 2, 3, >=4): K1 %s, K2 %s" % (np.round(F["K1"][i25], 3), np.round(F["K2"][i25], 3)))
plt = style()
cols = ["#d9d9d9", "#2b2b2b", "#7f7f7f", "#b5b5b5"]
names = ["0–1", "2", "3", r"$\geq$4"]
fam_col = {0.05: "#08306b", 0.4: "#2e7d32", 1.0: "#6a51a3", 2.0: "#9e9ac8"}
fam_mk = {0.05: "o", 0.4: "s", 1.0: "^", 2.0: "D"}
fig = plt.figure(figsize=(7.08, 2.7), layout="constrained")
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25])
axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
for ax, k in zip(axs[:2], ("K1", "K2")):
    ax.stackplot(Ns, F[k].T, colors=cols, edgecolor="white", linewidth=0.3, step="mid")
    ax.set_xlim(14, 45)
    ax.set_ylim(0, 1)
    ax.set_xlabel("segments $N$")
    ax.text(0.97, 0.03, k, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="white", fontweight="bold")
axs[0].set_ylabel(r"share of $J_{\rm bond}$")
axs[1].tick_params(labelleft=False)
mids = np.cumsum(F["K2"][-1]) - F["K2"][-1] / 2
for m, nm in zip(mids, names):
    axs[1].annotate(nm, xy=(45, m), xytext=(47, m), fontsize=7, va="center", annotation_clip=False, color="#2b2b2b")
axs[1].annotate("kinked\njoints", xy=(45, 1.0), xytext=(46.2, 1.06), fontsize=7, va="bottom", annotation_clip=False, color="#2b2b2b")
ax = axs[2]
for ak in FAMILIES:
    r = [x for x in data["matched"] if abs(x["alpha_k"] - ak) < 1e-9]
    p = np.array([100 * x["p_k"] for x in r])
    e = np.array([[x["enh"][n] for n in ("24", "25", "26")] for x in r])
    ax.vlines(p, e.min(1), e.max(1), color=fam_col[ak], lw=1.0, alpha=0.6)
    ax.plot(p, e[:, 1], marker=fam_mk[ak], color=fam_col[ak], lw=1.0, ms=4, label=r"$\alpha_k=%g$" % ak)
k2 = [x for x in data["matched"] if abs(x["alpha_k"] - 0.4) < 1e-9 and abs(x["eps_k"] - 6.5) < 1e-9][0]
ax.plot(100 * k2["p_k"], k2["enh"]["25"], marker="s", ms=8, mfc="none", mec="black", mew=1.0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("kink probability per joint $p_k$ (%)")
ax.set_ylabel(r"$J_{\rm kink}/J_{\rm harm}$ at $l_p=40a$")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
ax.set_xticks([0.05, 0.1, 0.5, 1, 3])
ax.set_ylim(0.6, 1.2e4)
ax.legend(loc="upper left", fontsize=7, handlelength=1.6)
for a_, l_ in zip(axs, "abc"):
    panel_letter(a_, l_, dx=-0.22 if l_ == "a" else -0.12)
fig.savefig(HERE / "fig6.pdf")
print("wrote fig6.pdf")
