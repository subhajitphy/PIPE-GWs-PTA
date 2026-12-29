#!/usr/bin/env python
"""Fig. 1: relative orbit of an eccentric binary and its PTA timing residuals, computed with GWecc.jl.

Usage:
  python data/plot_orbit_residuals.py [--out DIR]

Source (Fig. 1 caption): M = 1e9 Msun, q = 1, P = 4 yr, e0 = 0.6, inclination = psi = gamma0 = l0 = 0, t_ref = 0,
sky position RA = 4h, Dec = -45 deg, residual amplitude S = 1e-8 s; pulsar PSR J1909-3744 (data/pulsar_info.csv);
25 yr, 10^4 samples.

Left panel, relative orbit:
  * orbital angle phi(t) = gamma + l + (1 + k)(v - l) and the evolving n(t), e(t), u(t), all from GWecc.jl
    (evolve_orbit, mikkola, angular_eccentricity, true_anomaly_diff, advance_of_periastron; as in generate.py);
  * separation r = a (1 - e cos u) with a = (GM/n^2)^(1/3), i.e. at Newtonian order: GWecc.jl does not return
    the separation (its residuals do not need it).
Right panel: GWecc.eccentric_pta_signal with the pulsar term (Earth + pulsar) and without it (Earth term only),
each mean-subtracted, exactly the call used by data/generate.py.
Outputs: pta_orbit_gwecc_2panel.{png,pdf} and the plotted arrays (_data.npz) in --out (default: current directory).
"""
import argparse
import math
import os

from juliacall import Main as jl          # load Julia before numpy/matplotlib (libgcc clash on macOS)
jl.seval("using GWecc")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
YR = 365.25 * 24 * 3600
MSUN_S = 4.925490947641267e-6             # G Msun / c^3 [s]

# ---------------------------------------------------------------- source and pulsar
M, Q, P_ORB, E0, INC, PSI, G0, L0, TREF, LOG10_A = 1e9, 1.0, 4 * YR, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, -8.0
RA_GW, DEC_GW = math.radians(4 * 15.0), math.radians(-45.0)
PSR = "J1909-3744"
TSPAN_YR, NT = 25.0, 10_000

JL_CODE = r"""
function orbit_track(log10_M, eta, log10_F, e0, l0, g0, toas, tref)
    mass = GWecc.mass_from_log10_mass(log10_M, eta)
    coeffs = GWecc.EvolvCoeffs(mass, GWecc.mean_motion_from_log10_freq(log10_F), GWecc.Eccentricity(e0))
    T = length(toas); n = zeros(T); e = zeros(T); u = zeros(T); ph = zeros(T)
    for (i, t) in enumerate(toas)
        nn, ee, l, g = GWecc.evolve_orbit(coeffs, GWecc.Angle(l0), GWecc.Angle(g0), GWecc.Time(t - tref))
        uu = GWecc.mikkola(ee, l)
        scu = GWecc.SinCos(uu)
        ephi = GWecc.angular_eccentricity(mass, nn, ee)
        k = GWecc.advance_of_periastron(mass, nn, ee).k
        n[i] = nn.n; e[i] = ee.e; u[i] = uu.θ
        ph[i] = g.θ + l.θ + (1 + k) * GWecc.true_anomaly_diff(ephi, scu).θ
    end
    return n, e, u, ph
end
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    psr = pd.read_csv(os.path.join(HERE, "pulsar_info.csv")).set_index("psrname").loc[PSR]
    toas = np.linspace(0.0, TSPAN_YR * YR, NT)
    eta = Q / (1 + Q) ** 2
    n0 = 2 * math.pi / P_ORB
    log10_F = math.log10(n0 / math.pi)                    # GWecc.jl takes F with n = pi F
    args = (float(psr["theta"]), float(psr["phi"]), float(psr["pdist"]), math.sin(DEC_GW), RA_GW, PSI, math.cos(INC),
            math.log10(M), eta, log10_F, E0, G0, 0.0, L0, 0.0, TREF, LOG10_A)

    jl.seval(JL_CODE)
    toas_jl = jl.seval("a -> Vector{Float64}(a)")(toas)
    to_np = lambda x: np.asarray(jl.seval("a -> Array{Float64}(a)")(x))
    sB = to_np(jl.GWecc.eccentric_pta_signal(toas_jl, *args, True, False))     # Earth + pulsar terms
    sE = to_np(jl.GWecc.eccentric_pta_signal(toas_jl, *args, False, False))    # Earth term only
    sP = sB - sE                                                               # pulsar term alone
    n, e, u, ph = (to_np(v) for v in jl.orbit_track(math.log10(M), eta, log10_F, E0, L0, G0, toas_jl, TREF))

    xpn = (M * MSUN_S * n) ** (2.0 / 3.0)                 # PN parameter (GMn/c^3)^(2/3)
    r = (1 - e * np.cos(u)) / xpn                         # separation in GM/c^2 (Newtonian a(1 - e cos u))
    x, y = r * np.cos(ph) / 100, r * np.sin(ph) / 100     # units of 100 GM/c^2
    np.savez(os.path.join(a.out, "pta_orbit_gwecc_2panel_data.npz"), t=toas, B=sB, E=sE, P=sP, x=x * 100, y=y * 100,
             n=n, e=e, u=u, phi=ph)
    print(f"{PSR}: pdist {float(psr['pdist'])} kpc | e {e[0]:.3f} -> {e[-1]:.3f} | n {n[0]:.4e} -> {n[-1]:.4e} rad/s | "
          f"orbits {(ph[-1] - ph[0]) / (2 * math.pi):.2f} | max |res| B {np.abs(sB).max() * 1e9:.1f} ns")

    # ------------------------------------------------------------ figure (paper style)
    INK, FACE, GRID = "#1F2933", "#F8FBFF", "#DCE3EA"
    ORB, BOTH, EARTH, BODY = "#0072B2", "#0072B2", "#D55E00", "#9B2226"
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "axes.edgecolor": INK, "axes.linewidth": 0.9,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "font.size": 14,
                         "axes.labelsize": 16, "legend.fontsize": 13})
    fig, (a1, a0) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw=dict(width_ratios=[1, 1.35]))
    for ax in (a1, a0):
        ax.set_facecolor(FACE); ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    a1.plot(x, y, color=ORB, lw=1.4)
    a1.scatter(0, 0, s=170, color=INK, zorder=5); a1.text(0, 0, r"  $M$", fontsize=16, va="bottom", color=INK)
    a1.scatter(x[-1], y[-1], s=110, color=BODY, zorder=6); a1.text(x[-1], y[-1], r"  $\mu$", fontsize=18, color=BODY)
    i0 = len(x) // 3; i1 = min(i0 + max(3, len(x) // 400), len(x) - 1)
    a1.annotate("", xy=(x[i1], y[i1]), xytext=(x[i0], y[i0]), arrowprops=dict(arrowstyle="-|>", color=BODY, lw=2))
    a1.set_aspect("equal"); a1.set_xlabel(r"$x$  [$100\,GM/c^2$]"); a1.set_ylabel(r"$y$  [$100\,GM/c^2$]")

    t = toas / YR
    a0.plot(t, (sB - sB.mean()) * 1e9, color=BOTH, lw=2.2, label="Earth + pulsar terms")
    a0.plot(t, (sE - sE.mean()) * 1e9, color=EARTH, lw=2.0, ls=(0, (5, 3)), label="Earth term only")
    a0.set_xlim(t[0], t[-1]); a0.set_xlabel("time [yr]"); a0.set_ylabel("timing residual [ns]")
    lo, hi = a0.get_ylim(); a0.set_ylim(lo, hi + 0.22 * (hi - lo))
    a0.legend(loc="upper left", ncol=2, frameon=False)
    a0.text(0.99, 0.02, f"PSR {PSR.replace('-', '$-$')}", transform=a0.transAxes, ha="right", va="bottom", color=INK)

    fig.tight_layout(w_pad=3)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"pta_orbit_gwecc_2panel.{ext}"), dpi=300, bbox_inches="tight")
    print("saved", os.path.join(os.path.abspath(a.out), "pta_orbit_gwecc_2panel.{png,pdf}"))


if __name__ == "__main__":
    main()
