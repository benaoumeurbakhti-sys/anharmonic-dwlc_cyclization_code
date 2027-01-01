#!/usr/bin/env python3
"""Figure 3 (fig5.pdf): long-chain force-extension, Eqs. (12)-(13).
 (a) <R_x>/L for the harmonic chain, K1 and K2 (720 angular bins, 60 forces from 6e-3 to 20 pN);
     inset: signed percentage deviation from the harmonic curve;
 (b) fraction of kinked joints p_k(f) = -d ln(lambda)/d eps_k for K1 and K2.
About 2 min."""
import numpy as np

from dwlc_core import COLORS, HERE, MODELS, STYLES, force_extension, panel_letter, style

forces = np.logspace(np.log10(6e-3), np.log10(20.0), 60)
fe = {k: force_extension(MODELS[k], forces) for k in MODELS}
dev = {k: 100 * (fe[k][:, 0] - fe["harm"][:, 0]) / fe["harm"][:, 0] for k in ("K1", "K2")}
i01 = np.argmin(abs(forces - 0.1))
print("max K2 deviation %+.2f%% at %.3g pN" % (dev["K2"].max(), forces[dev["K2"].argmax()]))
print("K1 deviation %+.1f%% at %.3g pN, %+.1f%% at %.3g pN" % (dev["K1"][0], forces[0], dev["K1"][i01], forces[i01]))
print("p_k at 20 pN: K1 %.2f%%, K2 %.2f%%" % (100 * fe["K1"][-1, 1], 100 * fe["K2"][-1, 1]))

lab = {"harm": r"harmonic, $l_p=40a$", "K1": r"K1, $l_p=27.9a$", "K2": r"K2, $l_p=40.0a$"}
plt = style()
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.08, 2.9), layout="constrained")
for k in MODELS:
    axA.plot(forces, fe[k][:, 0], color=COLORS[k], ls=STYLES[k], lw=1.6, label=lab[k])
axA.set_xscale("log")
axA.set_xlabel("force $f$ (pN)")
axA.set_ylabel(r"relative extension $\langle R_x\rangle/L$")
axA.set_ylim(0, 1.02)
ins = axA.inset_axes([0.58, 0.24, 0.38, 0.30])
for k in ("K1", "K2"):
    ins.plot(forces, dev[k], color=COLORS[k], ls=STYLES[k], lw=1.2)
ins.axhline(0, color="#6B6B6B", lw=0.6)
ins.set_xscale("log")
ins.set_ylabel("deviation (%)", fontsize=7)
ins.tick_params(labelsize=7)
ins.set_ylim(-33, 6)
ins.set_xticks([1e-2, 1e0])
for k in ("K1", "K2"):
    axB.plot(forces, 100 * fe[k][:, 1], color=COLORS[k], ls=STYLES[k], lw=1.6)
    axB.text(0.012, 100 * fe[k][3, 1] + 0.08, k, color=COLORS[k], fontsize=8)
axB.set_xscale("log")
axB.set_xlabel("force $f$ (pN)")
axB.set_ylabel("kinked joints $p_k(f)$ (%)")
axB.set_ylim(0, 1.9)
fig.legend(*axA.get_legend_handles_labels(), loc="outside lower center", ncols=3, handlelength=2.4, fontsize=8)
panel_letter(axA, "a")
panel_letter(axB, "b")
fig.savefig(HERE / "fig5.pdf")
print("wrote fig5.pdf")
