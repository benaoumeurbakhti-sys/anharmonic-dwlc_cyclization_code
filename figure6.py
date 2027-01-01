#!/usr/bin/env python3
"""Figure 6 (fig4.pdf): loop energetics.
 (a) loop free energy -ln(J a^2) against 1/N (N = 10..60) for the harmonic chain and K1, with the
     theoretical slope 2 pi^2 alpha = 395 (not fitted; its offset is set by the harmonic value at
     N = 60) and the slope fitted to the harmonic data over N = 12..30 (331);
 (b) enhancement for eps_k = 5, 6, 7, 8 at alpha = 20, alpha_k = 0.4 (h = a/4, N = 14..60).
Panel (a) reads cyclization_data.json (made by figure4.py, or here if missing); panel (b) takes
about 3 min."""
import numpy as np

from dwlc_core import HERE, closure, cyclization_curves, make_P, style

d = cyclization_curves()
N = np.array(d["harm"]["N"])
sel = (N >= 10) & (N <= 60)
x = 1.0 / N[sel]
F = {k: -np.log(np.array(d[k]["bond"])[sel]) for k in ("harm", "K1")}
fit = (N[sel] >= 12) & (N[sel] <= 30)
slope, icpt = np.polyfit(x[fit], F["harm"][fit], 1)
th = 2 * np.pi ** 2 * 20.0
# theoretical line: slope fixed at 2 pi^2 alpha; its additive constant is set by the harmonic
# value at the longest chain (N = 60, smallest 1/N), where the minimal-energy estimate applies best
off = F["harm"][np.argmin(x)] - th * x.min()
print("fitted slope %.0f (N=12..30), theoretical %.0f" % (slope, th))

Ns = list(range(14, 61))
Jh = closure(make_P(20.0)[0], Ns, 0.25)
fam = {}
for ek in (5.0, 6.0, 7.0, 8.0):
    P, parts = make_P(20.0, ek, 0.4)
    Jk = closure(P, Ns, 0.25)
    fam[ek] = (parts[0], np.array([Jk[n]["bond"] / Jh[n]["bond"] for n in Ns]))
    print("eps_k=%g: p_k=%.3f%%, enhancement at N=25 %.3g" % (ek, 100 * parts[0], fam[ek][1][Ns.index(25)]))

plt = style()
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.08, 2.9), layout="constrained")
axA.plot(x, F["harm"], color="#1f4ea1", lw=1.5, label="harmonic")
axA.plot(x, F["K1"], color="#c62828", lw=1.5, label="K1 kinkable")
xx = np.linspace(x.min(), x.max(), 50)
axA.plot(xx, th * xx + off, "k:", lw=1.2, label=r"slope $2\pi^2\alpha=%.0f$ (theory, not a fit)" % th)
axA.plot(xx, slope * xx + icpt, "--", color="0.5", lw=1.0, label="fitted slope = %.0f" % slope)
axA.set_xlabel("$1/N$")
axA.set_ylabel(r"$-\ln(Ja^2)$")
axA.set_title("(a) loop free energy", fontsize=9)
axA.legend(fontsize=7)
cols = {5.0: "#7b2cbf", 6.0: "#c62828", 7.0: "#e07b39", 8.0: "#7a8b00"}
for ek, (pk, e) in fam.items():
    axB.semilogy(Ns, e, color=cols[ek], lw=1.6, label=r"$\varepsilon_k=%g$  ($p_k=%.2f\%%$)" % (ek, 100 * pk))
axB.axhline(1, color="k", ls=":", lw=0.8)
axB.set_xlabel("$N$")
axB.set_ylabel(r"$J_{\rm kink}/J_{\rm harm}$")
axB.set_title(r"(b) tuning the defect energy ($\alpha=20$ fixed)", fontsize=9)
axB.legend(fontsize=7)
fig.savefig(HERE / "fig4.pdf")
print("wrote fig4.pdf")
