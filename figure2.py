#!/usr/bin/env python3
"""Figure 2 (fig2.pdf): validation of the propagator.
 (a) relative error against the exact freely-jointed ring-closure density, Eq. (11),
     J_FJC(N) = (2 pi)^-2 int_0^inf k J0(k)^N dk, for N = 8..25 at h = a/2, a/4, a/8;
 (b) grid convergence of J_bond(N=25) for the three models, normalised to h = a/16;
 (c) tangent correlation <cos(theta_{i+s} - theta_i)> = <cos gamma>^s, Eq. (5).
About 5 min on 4 cores (the h = a/16 runs dominate)."""
import numpy as np
from scipy.integrate import quad
from scipy.special import j0

from dwlc_core import COLORS, HERE, MODELS, closure, cos_n, lp_over_a, make_P, style


def j_fjc(N):
    """Exact 2D freely-jointed closure density (units a^-2). J0(k)^N decays like k^(-N/2), so the
    integral is summed zero-to-zero of J0 up to k = 400 and the tail is negligible for N >= 8."""
    from scipy.special import jn_zeros
    z = np.concatenate([[0.0], jn_zeros(0, 130)])
    s = sum(quad(lambda k: k * j0(k) ** N, z[i], z[i + 1], epsabs=1e-16, epsrel=1e-12, limit=200)[0]
            for i in range(len(z) - 1))
    return s / (2 * np.pi) ** 2


# (a) freely jointed chain: P = 1/2pi (alpha = 0); closing weight is then 1/2pi too
Ns = list(range(8, 26))
P_fjc = make_P(0.0)[0]
exact = np.array([j_fjc(N) for N in Ns])
err = {}
for h in (0.5, 0.25, 0.125):
    r = closure(P_fjc, Ns, h)
    err[h] = 100 * (np.array([r[N]["bond"] for N in Ns]) - exact) / exact
    print("FJC h=a/%d: error %.2f%% .. %.2f%%" % (round(1 / h), err[h].min(), err[h].max()))

# (b) grid convergence at N = 25
hs = [0.5, 0.25, 0.125, 0.0625]
conv = {}
for k, par in MODELS.items():
    P = make_P(*par)[0]
    conv[k] = np.array([closure(P, [25], h)[25]["bond"] for h in hs])
    print("%-4s J(25) at h=a/2..a/16:" % k, " ".join("%.5g" % v for v in conv[k]),
          " extrapolated %.4g" % ((4 * conv[k][3] - conv[k][2]) / 3))

# (c) tangent correlation
s = np.arange(0, 61)
plt = style()
fig, axs = plt.subplots(1, 3, figsize=(7.08, 2.3), layout="constrained")
for h, c in zip((0.5, 0.25, 0.125), ("#1f77b4", "#ff7f0e", "#2ca02c")):
    axs[0].plot(Ns, err[h], "o-", ms=3, color=c, label="$h=a/%d$" % round(1 / h))
axs[0].set_xlabel("$N$")
axs[0].set_ylabel("error in $J$ vs exact (%)")
axs[0].set_title("(a) freely-jointed benchmark", fontsize=9)
axs[0].legend(fontsize=7)
mk = {"harm": "o-", "K1": "s-", "K2": "^--"}
for k in MODELS:
    axs[1].plot(np.array(hs) ** 2, conv[k] / conv[k][-1], mk[k], ms=3, color=COLORS[k],
                label=r"$J_{\rm %s}$" % ("harm" if k == "harm" else k))
axs[1].axhline(1, color="k", ls="--", lw=0.8)
axs[1].set_xlabel("$(h/a)^2$")
axs[1].set_ylabel("$J(h)/J(a/16)$")
axs[1].set_title("(b) grid convergence, $N=25$", fontsize=9)
axs[1].legend(fontsize=7)
for k, ls in (("harm", "-"), ("K1", "-"), ("K2", "--")):
    P = make_P(*MODELS[k])[0]
    axs[2].semilogy(s, cos_n(P) ** s, color=COLORS[k], ls=ls,
                    label=r"%s, $l_p=%.1fa$" % ("harmonic" if k == "harm" else k, lp_over_a(P)))
axs[2].set_xlabel("$s$ (bonds)")
axs[2].set_ylabel(r"$\langle\cos(\theta_{i+s}-\theta_i)\rangle$")
axs[2].set_title("(c) tangent correlation", fontsize=9)
axs[2].legend(fontsize=7)
fig.savefig(HERE / "fig2.pdf")
print("wrote fig2.pdf")
