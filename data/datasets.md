# Datasets

All datasets are produced by `data/generate.py` (GWecc.jl, see `README.md` in this folder) from the configs in
`data/configs/`. Identical config + seed + pinned GWecc.jl commit give bit-identical files (verified for DV5).

| Tag | Config | Phases | Pulsar distances | N | Seed | Used for |
|---|---|---|---|---|---|---|
| DVP2 | `dvp2.yaml` | zero | fixed | 700 000 | 42 | training and validation data of the phase network PV2 (Figs. 4, 10) |
| DV4  | `dv4.yaml`  | zero | fixed | 400 000 | 7  | 8-target DNF (q marginalised) vs PTMCMC; coverage (Figs. 6–7, Sec. 7.4) |
| DV5  | `dv5.yaml`  | zero | fixed | 50 000  | 11 | 4-parameter DNF / CNF (Fig. 5, Table 4); DNF over SNR 10–100 (Sec. 8, Figs. 8–9) |
| DV1  | `dv1.yaml`  | free | sampled | 700 000 | 42 | training and validation data of the phase network PV1 (Fig. 10) |
| DV3  | `dv3.yaml`  | free | sampled | 50 000  | 11 | 4-parameter DNF with PV1 (Fig. 11, Sec. 9) |

```bash
python data/generate.py --config data/configs/dv5.yaml            # -> data/DV5.npz
python data/generate.py --config data/configs/dv5.yaml --n 200     # quick check (first 200 realisations)
```

## Priors (uniform, full sky)

| Parameter | Range | Note |
|---|---|---|
| `cos_gwtheta` | [-1, 1] | source sky position |
| `gwphi` | [0, 2 pi) | |
| `psi` | [0, pi) | polarisation angle |
| `cos_inc` | [-1, 1] | inclination |
| `log10_n` | [-8, -6.7] | mean motion n [rad/s] |
| `q` | [0.1, 1] | mass ratio |
| `e0` | [0.1, 0.8] | initial eccentricity |
| `log10_M` | [7, 10] | total mass [M_sun] |
| `log10_A` | [-8, -6] | residual amplitude [s] |
| `gamma0`, `l0` | [0, pi), [0, 2 pi) | free-phase datasets only (zero otherwise) |
| `gammap`, `lp` | [0, pi), [0, 2 pi) per pulsar | free-phase datasets only |

Fixed distances: `data/pulsar_info.csv` (10 pulsars). Sampled distances: D_p ~ N(mu_p, sigma_p^2) truncated to
D_p > 0, one draw per pulsar and source, with mu_p = `pdist`, sigma_p = `pdist_sigma` in
`data/pulsar_info_psrdist.csv` (kpc).

## File contents (`.npz`)

| Key | Shape | Content |
|---|---|---|
| `X_B` | (10, N, 400) float32 | residuals [s] per pulsar, Earth + pulsar term (used for training) |
| `X_E` | (10, N, 400) float32 | residuals [s] per pulsar, Earth term only |
| `phase_B` | (N, 400) float32 | Earth-term orbital phase phi(t), unwrapped (phase-network target) |
| `Y_by_pulsar` | (10, N, 10) float32 | parameters per pulsar and realisation, columns `param_cols` (first column: pulsar index) |
| `base_df` | (N,) structured float64 | the 9 source parameters (free-phase datasets also gamma0, l0) |
| `param_cols`, `meta` | | column names; generator settings |

Noise is not stored: white Gaussian noise is added during training and evaluation. The SNR is 20-30 for the flow models
(10-100 for the wider-SNR DNF of Sec. 8) and 10-100 for the phase networks; see `README.md` in this folder.
The original files are on Zenodo (DOI 10.5281/zenodo.22972338).
