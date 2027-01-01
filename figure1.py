#!/usr/bin/env python3
"""Figure 1 (fig1.pdf): (a) the two routes to a short loop (schematic);
(b) single-joint turning-angle density P(gamma) of the harmonic chain, K1 and K2 (semilog).
Runs in a few seconds."""
import numpy as np

from dwlc_core import COLORS, HERE, MODELS, lp_over_a, make_P, panel_letter, style

plt = style()
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.08, 2.9), layout="constrained",
                               gridspec_kw={"width_ratios": [1, 1.15]})

# (a) schematic: harmonic circle versus a lens closed by two localized defects
t = np.linspace(0, 2 * np.pi, 400)
axA.plot(np.cos(t), np.sin(t), color=COLORS["harm"], lw=1.6)
half = 0.62                                  # half-angle of each gently bent arc
c = 1 / np.tan(half)                         # centre offset of an arc through (+-1, 0)
r = 1 / np.sin(half)
s = np.linspace(-half, half, 200)
axA.plot(r * np.sin(s), r * np.cos(s) - c, color=COLORS["K1"], lw=1.8)
axA.plot(r * np.sin(s), -(r * np.cos(s) - c), color=COLORS["K1"], lw=1.8)
axA.plot([-1, 1], [0, 0], "o", color=COLORS["K1"], ms=4)
axA.set_aspect("equal")
axA.axis("off")
axA.set_title("(a) two routes to a short loop", fontsize=9)
axA.legend(handles=[plt.Line2D([], [], color=COLORS["harm"], lw=1.6,
                               label="harmonic: curvature spread over every joint"),
                    plt.Line2D([], [], color=COLORS["K1"], lw=1.8,
                               label="kinkable: two soft defects, gently bent in between")],
           loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=7)

# (b) P(gamma)
g = np.linspace(-np.pi, np.pi, 2001)
lab = {"harm": r"harmonic, $\alpha=20$",
       "K1": r"K1: $\varepsilon_k=6$, $\alpha_k=0.4$",
       "K2": r"K2: $\alpha=29.4$, $\varepsilon_k=6.5$"}
for k, ls in (("harm", "-"), ("K1", "-"), ("K2", "--")):
    P, parts = make_P(*MODELS[k])
    axB.semilogy(g, P(g), color=COLORS[k], ls=ls, lw=1.6, label=lab[k])
    print("%-4s p_k = %.3f %%   l_p/a = %.3f" % (k, 100 * parts[0], lp_over_a(P)))
axB.set_ylim(1e-12, 10)
axB.set_xlim(-np.pi, np.pi)
axB.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
axB.set_xlabel(r"turning angle $\gamma$")
axB.set_ylabel(r"$P(\gamma)$")
axB.set_title("(b) single-bond distribution", fontsize=9)
axB.legend(loc="lower center", fontsize=7)
fig.savefig(HERE / "fig1.pdf")
print("wrote fig1.pdf")
