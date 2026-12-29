#!/usr/bin/env python
"""
Generate simulated PTA timing residuals of eccentric SMBH binaries with GWecc.jl.

One script for every dataset in the paper. Two switches select the setup:

  --phases     zero    initial orbital phases gamma0 = l0 = 0, pulsar-term phases tied to the Earth term
               free    gamma0 ~ U[0, pi), l0 ~ U[0, 2pi) per source; pulsar-term phases gammap, lp drawn
                       independently for every pulsar from the same ranges
  --distances  fixed   pulsar distances from pulsar_info.csv (Table 1)
               sampled D_p ~ N(mu_p, sigma_p^2) truncated to D_p > 0, one draw per pulsar and source
                       (pulsar_info_psrdist.csv: pdist = mu, pdist_sigma = sigma, in kpc)

Datasets used in the paper (see data/configs/ and data/datasets.md):

  DVP2  zero  / fixed    N = 700 000, seed 42   training data of the phase network PV2   (Figs. 4, 10)
  DV4   zero  / fixed    N = 400 000, seed 7    8-target posterior comparison, coverage  (Figs. 6-7)
  DV5   zero  / fixed    N =  50 000, seed 11   4-parameter DNF / CNF                    (Fig. 5, Table 4)
  DV1   free  / sampled  N = 700 000, seed 42   training data of the phase network PV1   (Fig. 10)
  DV3   free  / sampled  N =  50 000, seed 11   4-parameter DNF, additional analysis    (Fig. 11)

Signal model (GWecc.jl, https://github.com/abhisrkckl/GWecc.jl; see data/README.md):
  * orbital evolution n(t), e(t), l(t), gamma(t) with leading-order (2.5PN) radiation reaction;
  * periastron advance k and angular eccentricity e_phi with conservative corrections to 3PN;
  * Kepler equation l = u - e sin u (Newtonian), quadrupolar residual amplitudes;
  * Earth and pulsar terms: X_E = Earth term only, X_B = Earth + pulsar terms (used for training);
  * phase_B = gamma + l + (1 + k)(v - l): Earth-term orbital phase phi(t) (unwrapped).
  GWecc.jl takes the GW frequency F with n = pi F, i.e. log10_F = log10_n - log10(pi).

Time grid: 400 uniformly spaced samples over 12.5 yr. Candidates for which GWecc.jl returns a non-finite
phase or signal are rejected and redrawn, in draw order.

Output (.npz):
  X_E, X_B     (10, N, 400) float32   Earth-term-only and Earth+pulsar-term residuals [s]
  phase_B      (N, 400)     float32   Earth-term orbital phase phi(t)
  Y_by_pulsar  (10, N, k)   float32   per-pulsar copy of the parameters, columns in param_cols
  param_cols, base_df, meta (+ pdist_mu, pdist_sigma, psrname for sampled distances)

Usage:
  python data/generate.py --config data/configs/dv5.yaml
  python data/generate.py --phases zero --distances fixed --n 200 --seed 1 --workers 4 --out test.npz

Requirements: juliacall (pip) and GWecc.jl (Julia; installed on first use, version pinned in Project.toml).
With a given seed, every setup reproduces the paper's dataset exactly: the random draws are made in the
same order as in the original generation scripts.
"""
import os
import math
import time
import argparse
# No numpy/pandas at module level: spawned workers re-import this file, and numpy must be
# imported after Julia (libgcc clash on macOS).

HERE = os.path.dirname(os.path.abspath(__file__))

T_STEP     = 400                       # samples per pulsar
TSPAN_YR   = 12.5                      # observation span
N_PSR      = 10
BATCH_DRAW = 2000                      # candidates drawn per iteration
YR         = 365.25 * 24 * 60 * 60
T_REF      = 0.0

# Source parameters, in the column order stored in Y_by_pulsar ...
SOURCE_PARAMS = ["cos_gwtheta", "gwphi", "psi", "cos_inc", "log10_n", "q", "e0", "log10_M", "log10_A"]
# ... and in the order they are DRAWN (fixes the random-number sequence; do not change).
DRAW_ORDER = ["log10_n", "e0", "log10_M", "log10_A", "cos_gwtheta", "gwphi", "q", "cos_inc", "psi"]

PRIOR = {                              # uniform priors (Table 2)
    "log10_n":     (-8.0, -6.7),       # mean motion n [rad/s]
    "e0":          (0.1, 0.8),         # initial eccentricity
    "log10_M":     (7.0, 10.0),        # total mass [M_sun]
    "log10_A":     (-8.0, -6.0),       # residual amplitude S [s]
    "cos_gwtheta": (-1.0, 1.0),        # full sky
    "gwphi":       (0.0, 2 * math.pi),
    "q":           (0.1, 1.0),         # mass ratio
    "cos_inc":     (-1.0, 1.0),
    "psi":         (0.0, math.pi),
    "gamma0":      (0.0, math.pi),     # free phases only
    "l0":          (0.0, 2 * math.pi), # free phases only
}
PSR_PHASE_PRIOR = {"gammap": (0.0, math.pi), "lp": (0.0, 2 * math.pi)}   # free phases, per pulsar

JL_CODE = r"""
function gwecc_orbital_phase(mass, coeffs, l0, g0, dt)
    n, e, l, g = GWecc.evolve_orbit(coeffs, GWecc.Angle(l0), GWecc.Angle(g0), GWecc.Time(dt))
    scu = GWecc.SinCos(GWecc.mikkola(e, l))
    ephi = GWecc.angular_eccentricity(mass, n, e)
    v_l = GWecc.true_anomaly_diff(ephi, scu).θ
    k = GWecc.advance_of_periastron(mass, n, e).k
    return g.θ + l.θ + (1 + k) * v_l          # phi = gamma + l + (1 + k)(v - l)
end

# P: (N, 11) = cos_gwtheta, gwphi, psi, cos_inc, log10_n, q, e0, log10_M, log10_A, gamma0, l0
# GP, LP, PD: (N, Np) pulsar-term phases gammap, lp and pulsar distances [kpc]
function gen_batch(P, GP, LP, PD, toas, theta, phi, tref)
    P = Matrix{Float64}(P); GP = Matrix{Float64}(GP); LP = Matrix{Float64}(LP); PD = Matrix{Float64}(PD)
    toas = Vector{Float64}(toas); theta = Vector{Float64}(theta); phi = Vector{Float64}(phi)
    N, T, Np = size(P, 1), length(toas), length(theta)
    XE = zeros(Float32, N, Np, T); XB = zeros(Float32, N, Np, T); PH = zeros(Float32, N, T)
    ok = fill(false, N)
    for i in 1:N
        cgt, gphi, psi, ci, log10_n, q, e0, log10_M, log10_A, g0, l0 = P[i, :]
        eta = q / (1 + q)^2
        log10_F = log10_n - log10(pi)
        try
            mass = GWecc.mass_from_log10_mass(log10_M, eta)
            coeffs = GWecc.EvolvCoeffs(mass, GWecc.mean_motion_from_log10_freq(log10_F), GWecc.Eccentricity(e0))
            ph = [gwecc_orbital_phase(mass, coeffs, l0, g0, t - tref) for t in toas]
            all(isfinite, ph) || continue
            for p in 1:Np
                gp, lp, dp = GP[i, p], LP[i, p], PD[i, p]
                sE = GWecc.eccentric_pta_signal(toas, theta[p], phi[p], dp, cgt, gphi, psi, ci,
                        log10_M, eta, log10_F, e0, g0, gp, l0, lp, tref, log10_A, false, false)
                sB = GWecc.eccentric_pta_signal(toas, theta[p], phi[p], dp, cgt, gphi, psi, ci,
                        log10_M, eta, log10_F, e0, g0, gp, l0, lp, tref, log10_A, true, false)
                (length(sE) == T && length(sB) == T && all(isfinite, sE) && all(isfinite, sB)) || error("bad signal")
                XE[i, p, :] .= sE
                XB[i, p, :] .= sB
            end
            PH[i, :] .= ph
            ok[i] = true
        catch
        end
    end
    return XE, XB, PH, ok
end
"""

# ===================== worker processes (Julia) =====================
_W = {}

def _worker_init(psr_csv):
    os.environ["PYTHON_JULIACALL_THREADS"] = "1"
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    from juliacall import Main as jl            # Julia first ...
    jl.seval("using GWecc")
    jl.seval(JL_CODE)
    global np
    import numpy as np                          # ... then numpy
    import pandas as pd
    psr = pd.read_csv(psr_csv).iloc[:N_PSR]
    conv = jl.seval("a -> Array{Float64}(a)")
    _W.update(jl=jl,
              toas=conv(np.linspace(0, TSPAN_YR * YR, T_STEP).astype(np.float64)),
              theta=conv(psr["theta"].to_numpy(np.float64)),
              phi=conv(psr["phi"].to_numpy(np.float64)))

def _gen_chunk(args):
    """(P (n,11), GP, LP, PD (n,10)) -> (XE (n,10,T), XB (n,10,T), PH (n,T), ok (n,))."""
    P, GP, LP, PD = args
    if len(P) == 0:
        return None
    f64 = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    XE, XB, PH, ok = _W["jl"].gen_batch(f64(P), f64(GP), f64(LP), f64(PD),
                                        _W["toas"], _W["theta"], _W["phi"], T_REF)
    return (np.array(XE, dtype=np.float32), np.array(XB, dtype=np.float32),
            np.array(PH, dtype=np.float32), np.array(ok, dtype=bool))

# ===================== random draws (main process) =====================
def draw_truncnorm_pos(rng, mu, sig, size):
    """D ~ N(mu, sig^2) truncated to D > 0 (rejection sampling)."""
    import numpy as np
    D = rng.normal(mu, sig, size=size)
    bad = D <= 0
    while bad.any():
        D[bad] = rng.normal(np.broadcast_to(mu, size)[bad], np.broadcast_to(sig, size)[bad])
        bad = D <= 0
    return D

def draw_candidates(rng, batch, free_phases, sampled_distances, pdist_mu, pdist_sigma):
    """Draw one batch of candidate sources.

    Order of random draws: source parameters (DRAW_ORDER) -> [free: gamma0, l0 -> gammap, lp per pulsar]
    -> [sampled: pulsar distances]. Returns a parameter table and the arrays passed to GWecc.jl.
    """
    import numpy as np
    import pandas as pd
    order = DRAW_ORDER + (["gamma0", "l0"] if free_phases else [])
    table = {k: rng.uniform(*PRIOR[k], size=batch) for k in order}
    if free_phases:
        GP = rng.uniform(*PSR_PHASE_PRIOR["gammap"], size=(batch, N_PSR))
        LP = rng.uniform(*PSR_PHASE_PRIOR["lp"], size=(batch, N_PSR))
        for p in range(N_PSR):
            table[f"gammap_{p}"] = GP[:, p]
        for p in range(N_PSR):
            table[f"lp_{p}"] = LP[:, p]
    else:
        GP = np.zeros((batch, N_PSR)); LP = np.zeros((batch, N_PSR))
    if sampled_distances:
        PD = draw_truncnorm_pos(rng, pdist_mu[None, :], pdist_sigma[None, :], (batch, N_PSR))
        for p in range(N_PSR):
            table[f"pdist_{p}"] = PD[:, p]
    else:
        PD = np.broadcast_to(pdist_mu[None, :], (batch, N_PSR)).copy()
    table = pd.DataFrame(table)
    G0L0 = table[["gamma0", "l0"]].to_numpy(np.float64) if free_phases else np.zeros((batch, 2))
    P = np.concatenate([table[SOURCE_PARAMS].to_numpy(np.float64), G0L0], axis=1)
    return table, P, GP, LP, PD

def output_columns(free_phases, sampled_distances):
    cols = ["pulsar_idx"] + SOURCE_PARAMS
    if free_phases:
        cols += ["gamma0", "l0", "gammap", "lp"]
    if sampled_distances:
        cols += ["pdist"]
    return cols

# ===================== main =====================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file with any of the options below (command line wins)")
    ap.add_argument("--phases", choices=["zero", "free"])
    ap.add_argument("--distances", choices=["fixed", "sampled"])
    ap.add_argument("--n", type=int, help="number of accepted sources")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--psr-csv", help="pulsar table (default: by --distances)")
    ap.add_argument("--out", help="output .npz")
    ap.add_argument("--workers", type=int, help="worker processes (default: all CPUs)")
    ap.add_argument("--batch", type=int, default=BATCH_DRAW, help="candidates drawn per iteration")
    a = ap.parse_args()
    cfg = {}
    if a.config:
        import yaml
        with open(a.config) as f:
            cfg = yaml.safe_load(f) or {}
    for k in ("phases", "distances", "n", "seed", "psr_csv", "out"):
        v = getattr(a, k)
        if v is None:
            v = cfg.get(k)
        setattr(a, k, v)
    for k in ("phases", "distances", "n", "seed", "out"):
        if getattr(a, k) is None:
            ap.error(f"--{k} is required (on the command line or in --config)")
    if a.psr_csv is None:
        a.psr_csv = os.path.join(HERE, "pulsar_info.csv" if a.distances == "fixed" else "pulsar_info_psrdist.csv")
    return a


if __name__ == "__main__":
    args = parse_args()
    FREE, SAMPLED = args.phases == "free", args.distances == "sampled"

    from juliacall import Main as jl            # load Julia first; install GWecc.jl if missing
    try:
        jl.seval("using GWecc")
    except Exception:
        jl.seval('import Pkg; Pkg.add(url="https://github.com/abhisrkckl/GWecc.jl.git", rev="d8073cc605252fe02a685fedc57cb1dfff3d4944")')   # pinned (Project.toml)
        jl.seval("using GWecc")
    import multiprocessing as mp
    import numpy as np
    import pandas as pd
    from tqdm import tqdm

    psr = pd.read_csv(args.psr_csv).iloc[:N_PSR]
    pdist_mu = psr["pdist"].to_numpy(np.float64)
    pdist_sigma = psr["pdist_sigma"].to_numpy(np.float64) if SAMPLED else np.zeros(N_PSR)
    n_target, batch = int(args.n), int(args.batch)
    n_workers = args.workers or int(os.environ.get("NCPUS", mp.cpu_count()))
    print(f"phases={args.phases} | distances={args.distances} | N={n_target} | seed={args.seed} | "
          f"workers={n_workers} | pulsars: {args.psr_csv}", flush=True)

    t0 = time.time()
    pool = mp.get_context("spawn").Pool(n_workers, initializer=_worker_init, initargs=(args.psr_csv,))

    param_cols = output_columns(FREE, SAMPLED)
    shared = SOURCE_PARAMS + (["gamma0", "l0"] if FREE else [])
    X_E = np.empty((N_PSR, n_target, T_STEP), dtype=np.float32)
    X_B = np.empty((N_PSR, n_target, T_STEP), dtype=np.float32)
    phase_B = np.empty((n_target, T_STEP), dtype=np.float32)
    Y_by_pulsar = np.empty((N_PSR, n_target, len(param_cols)), dtype=np.float32)
    rows_kept = []

    rng = np.random.default_rng(args.seed)
    filled, drawn = 0, 0
    pbar = tqdm(total=n_target, desc="accepted sources", ncols=100)
    while filled < n_target:
        table, P, GP, LP, PD = draw_candidates(rng, batch, FREE, SAMPLED, pdist_mu, pdist_sigma)
        drawn += batch
        idx = np.array_split(np.arange(batch), n_workers * 4)
        outs = [o for o in pool.map(_gen_chunk, [(P[s], GP[s], LP[s], PD[s]) for s in idx]) if o is not None]
        XE, XB, PH, ok = (np.concatenate([o[k] for o in outs]) for k in range(4))

        for i in np.flatnonzero(ok):              # accept valid candidates in draw order
            j = filled
            X_E[:, j], X_B[:, j] = XE[i], XB[i]
            phase_B[j] = np.unwrap(PH[i].astype(np.float64)).astype(np.float32)
            row = table.iloc[i]
            rows_kept.append(row.to_dict())
            Y_by_pulsar[:, j, 0] = np.arange(N_PSR, dtype=np.float32)
            Y_by_pulsar[:, j, 1:1 + len(shared)] = np.array([float(row[k]) for k in shared], dtype=np.float32)
            c = 1 + len(shared)
            if FREE:
                Y_by_pulsar[:, j, c], Y_by_pulsar[:, j, c + 1] = GP[i], LP[i]
                c += 2
            if SAMPLED:
                Y_by_pulsar[:, j, c] = PD[i]
            filled += 1
            pbar.update(1)
            if filled >= n_target:
                break
        pbar.set_postfix_str(f"accept rate {filled / drawn:.2f}")
    pbar.close(); pool.close(); pool.join()

    assert np.isfinite(X_E).all() and np.isfinite(X_B).all()
    assert np.isfinite(phase_B).all() and np.isfinite(Y_by_pulsar).all()
    print(f"done in {(time.time() - t0) / 60:.1f} min | accept rate {filled / drawn:.3f}")

    meta = [f"N_TARGET={n_target}", f"t_step={T_STEP}", f"tspan_yr={TSPAN_YR}", f"seed={args.seed}",
            f"phases={args.phases}", f"distances={args.distances}",
            "model=GWecc.jl: RR 2.5PN, conservative 3PN secular (k, e_phi), Newtonian Kepler eq., quadrupolar amplitude",
            "phase_B = gamma + l + (1+k)(v-l) (Earth term)", "pdist in kpc", "log10_F = log10_n - log10(pi)"]
    extra = dict(pdist_mu=pdist_mu, pdist_sigma=pdist_sigma, psrname=psr["psrname"].to_numpy(dtype=object)) if SAMPLED else {}
    np.savez(args.out, X_E=X_E, X_B=X_B, phase_B=phase_B, Y_by_pulsar=Y_by_pulsar,
             base_df=pd.DataFrame(rows_kept).to_records(index=False),
             param_cols=np.array(param_cols, dtype=object), meta=np.array(meta, dtype=object), **extra)
    print("saved:", args.out)
