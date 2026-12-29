# Signal model (GWecc.jl)

All simulated residuals (`data/generate.py`) and the Bayesian likelihood (`bayesian/ptmcmc_validx.py`) use the
eccentric PTA signal model of [GWecc.jl](https://github.com/abhisrkckl/GWecc.jl). Installing the Julia packages from
`Project.toml` gives the same GWecc.jl version as used in the paper.

The model follows Susobhanan et al. 2020 (Phys. Rev. D 101, 043022), as implemented in GWecc.jl. Its main
ingredients are:

| Ingredient | Order / form |
|---|---|
| Orbital evolution n(t), e(t) | **Radiation reaction at leading (2.5PN, quadrupole) order**: the scaled-time relation tau(e) and its coefficients (Susobhanan et al. 2020, Eqs. 20-22), from the initial mean motion n0 and eccentricity e0 |
| Mean anomaly l(t) | integrated along the radiation-reaction evolution (Eq. 30a) |
| Periastron angle gamma(t) | secular evolution with periastron-advance coefficients at **1PN, 2PN and 3PN** (Eqs. 26b, A7, A13) |
| Periastron advance per orbit k | **1PN + 2PN + 3PN** (conservative) |
| Angular eccentricity e_phi | to **3PN** (conservative) |
| Kepler equation | **Newtonian**, l = u - e sin u (solved with Mikkola's method); the 2PN and 3PN *periodic* terms of the post-Newtonian Kepler equation are **not** included |
| Orbital phase | phi = gamma + l + (1 + k)(v - l), with the true anomaly v from u and e_phi |
| Residual amplitudes | **quadrupolar** (leading-order) polarisation functions P, Q, R of u, e and 2 omega; antenna patterns for each pulsar |
| Pulsar term | included (`psrterm = true`): X_B = Earth + pulsar term (used for training and inference); X_E = Earth term only |

In short: **2.5PN radiation reaction; conservative 3PN corrections only in the secular periastron advance and
angular eccentricity; Newtonian Kepler equation; quadrupolar amplitudes.** "3PN conservative orbital dynamics"
should therefore be read as "secular 3PN periastron advance and angular eccentricity", not as a full 3PN
quasi-Keplerian parametrisation.

## Conventions used in this repository

* Parameters: sky position `cos_gwtheta`, `gwphi`; polarisation `psi`; inclination `cos_inc`; mean motion
  `log10_n` (rad/s); mass ratio `q` (eta = q / (1 + q)^2); initial eccentricity `e0`; total mass `log10_M` (solar
  masses); residual amplitude `log10_A` (s). GWecc.jl takes the GW frequency F with n = pi F, so
  `log10_F = log10_n - log10(pi)`.
* Reference time t_ref = 0 at the start of the data span.
* Zero-phase datasets (DVP2, DV4, DV5): gamma0 = l0 = 0, and the pulsar-term phases are tied to the Earth term.
  Free-phase datasets (DV1, DV3): gamma0 ~ U[0, pi), l0 ~ U[0, 2 pi) per source; pulsar-term phases gamma_p, l_p
  drawn independently for each pulsar from the same ranges.
* Pulsar distances: fixed (`data/pulsar_info.csv`) or sampled from a truncated normal per pulsar and source
  (`data/pulsar_info_psrdist.csv`).
* Time grid: 400 equally spaced TOAs over 12.5 yr; each pulsar's residuals are mean-subtracted.
* `phase_B` stored with each dataset is the Earth-term orbital phase phi(t) (unwrapped), the target of the phase
  networks PV2 / PV1.
* Noise: white Gaussian, added when training/evaluating (not stored in the dataset), with one SNR per realisation and
  sigma = ||s|| / SNR over all pulsars and TOAs. SNR ranges:
  - flow models (DNF / CNF): uniform in 20-30; the wider-SNR DNF of Sec. 8 uses 10-100 (log-uniform);
  - phase networks (PV2 / PV1): 10-100 (log-uniform).
