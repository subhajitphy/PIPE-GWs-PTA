#!/usr/bin/env python
"""
Parallel-tempering MCMC (PTMCMCSampler) on ONE validation realisation, with the GWecc.jl likelihood -- the Bayesian
reference posterior compared with the DNF in the paper (DV4, 8 targets + noise level).

Data     bayesian/make_input_npz.py extracts one row of a validation_set.npz (written by training/train_flow.py) into a small
         input file: the noisy residuals the DNF saw (X_va_noisy), the clean signal, the noise sigma and the float64 truth.
         Nothing is re-simulated.
Model    GWecc.jl eccentric_pta_signal, Earth + pulsar term, l0 = gamma0 = 0 (zero-phase datasets), 400 TOAs over
         12.5 yr, per-pulsar mean subtracted -- the same call as data/generate.py --phases zero --distances fixed.
         Start-up checks: model(truth) reproduces the stored clean signal, and the vectorised model equals a direct
         per-pulsar GWecc.jl call.
Params   cos_gwtheta, gwphi, psi, cos_inc, log10_n, q, e0, log10_M, log10_A (the 9 generator parameters) + log10_sigma.
Priors   uniform over the generator ranges (data/configs/dv4.yaml): cos_gwtheta (-1,1), gwphi (0,2pi), psi (0,pi),
         cos_inc (-1,1), log10_n (-8,-6.7), q (0.1,1), e0 (0.1,0.8), log10_M (7,10), log10_A (-8,-6);
         log10_sigma (-12,-4). gwphi and psi are periodic (wrapped).
Likelihood  Gaussian white noise with free sigma, including the normalisation.
Sampler  (paper settings = defaults) 8 replicas x 8 temperatures = 64 MPI ranks; PTMCMCSampler's geometric ladder
         (Tmax ~ 13.3 for 10 parameters); swaps every 100 iterations; SCAM 30 / AM 20 / DE 50 + single-parameter prior
         draws 5; every chain STARTS at an independent prior draw (--start prior, seed 301) with a diagonal initial
         proposal covariance of 1-sigma = 1 % of each prior width (--init-cov prior), so no information about the
         injected parameters enters the sampler; thin 10. The paper run was made in chunks of 50,000 iterations
         (bayesian/run_ptmcmc_chunked.sh) and stopped at the first convergence check passed: 500,000 iterations per chain.
         --init-cov fisher (local Fisher matrix at the injection) reproduces the earlier 400k-iteration run; both give
         the same posterior (median shifts <= 0.07 sigma, width ratios 0.98-1.04).
Analysis pooled T = 1 chains, 25 % burn-in; integrated autocorrelation time (emcee), split-Rhat across replicas, ESS.
         Converged if (i) chain length after burn-in > 50 tau_max, (ii) max split-Rhat < 1.01 and (iii) the best lnL found
         is within 5 of lnL(truth) or above it. Outputs: run_info.json, summary.txt, posterior.npz, corner.png, trace.png.

  python bayesian/make_input_npz.py --val-npz runs/dnf_dv4_8t/pred_phase/validation_set.npz --idx 5336 --out inputs/validx05336_input.npz
  mpirun -np 64 python -u bayesian/ptmcmc_validx.py --input inputs/validx05336_input.npz --out-dir ptmcmc/validx05336
  IN=inputs/validx05336_input.npz OUT=ptmcmc/validx05336 bash bayesian/run_ptmcmc_chunked.sh     # as in the paper
  python bayesian/ptmcmc_validx.py --input inputs/validx05336_input.npz --out-dir ptmcmc/validx05336 --analyze-only

Long runs can be split into chunks: rerun with --resume and a larger --niter (the chain files are appended).
Requirements: mpi4py, PTMCMCSampler, juliacall + GWecc.jl, emcee, corner, matplotlib, pandas.
"""
import os
import sys
import json
import time
import glob
import math
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

PARAMS = ["cos_gwtheta", "gwphi", "psi", "cos_inc", "log10_n", "q", "e0", "log10_M", "log10_A"]
BOUNDS = {"cos_gwtheta": (-1.0, 1.0), "gwphi": (0.0, 2 * math.pi), "psi": (0.0, math.pi), "cos_inc": (-1.0, 1.0),
          "log10_n": (-8.0, -6.7), "q": (0.1, 1.0), "e0": (0.1, 0.8), "log10_M": (7.0, 10.0), "log10_A": (-8.0, -6.0),
          "log10_sigma": (-12.0, -4.0)}
PERIODS = {"gwphi": 2 * math.pi, "psi": math.pi}
LABELS = {"cos_gwtheta": r"$\cos\theta_{\mathrm{gw}}$", "gwphi": r"$\phi_{\mathrm{gw}}$", "psi": r"$\psi$",
          "cos_inc": r"$\cos i$", "log10_n": r"$\log_{10}n_0$", "q": r"$q$", "e0": r"$e_0$",
          "log10_M": r"$\log_{10}M$", "log10_A": r"$\log_{10}A$", "log10_sigma": r"$\log_{10}\sigma$"}
TSPAN_YR = 12.5
MODEL_ORDER = ["log10_n", "e0", "log10_M", "log10_A", "cos_gwtheta", "gwphi", "psi", "cos_inc"]   # gw_model argument order

# GWecc.jl signal for all pulsars, per-pulsar mean subtracted (as in data/generate.py)
JL_CODE = r"""
function gw_model(x, l0, g0, toas, theta, phi, pdist, eta, psrterm)
    log10_n, e0, log10_M, log10_A, cgt, gphi, psi, ci = x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8]
    S = zeros(length(theta), length(toas))
    for p in eachindex(theta)
        s = GWecc.eccentric_pta_signal(toas, theta[p], phi[p], pdist[p], cgt, gphi, psi, ci,
                log10_M, eta, log10_n - log10(pi), e0, g0, g0, l0, l0, 0.0, log10_A, psrterm, false)
        S[p, :] .= s .- sum(s) / length(s)
    end
    return S
end
"""


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="validx<IDX>_input.npz from bayesian/make_input_npz.py")
    ap.add_argument("--psr-csv", default=os.path.join(REPO, "data", "pulsar_info.csv"), help="pulsar sky positions / distances")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=301)
    ap.add_argument("--ntemps", type=int, default=8, help="temperatures per replica (MPI ranks = replicas x ntemps)")
    ap.add_argument("--tmax", type=float, default=None, help="highest temperature (default: PTMCMCSampler's ladder)")
    ap.add_argument("--niter", type=int, default=500_000, help="iterations per chain")
    ap.add_argument("--thin", type=int, default=10)
    ap.add_argument("--start", choices=("prior", "fisher"), default="prior",
                    help="prior: independent prior draw per chain (paper); fisher: Gaussian around the injection (tests)")
    ap.add_argument("--init-cov", choices=("fisher", "prior"), default="prior",
                    help="initial proposal covariance: prior = diagonal, (--prior-cov-frac x prior width)^2, uses no knowledge "
                         "of the truth (fully blind, paper); fisher = local Fisher matrix at the injection")
    ap.add_argument("--prior-cov-frac", type=float, default=0.01)
    ap.add_argument("--resume", action="store_true", help="continue existing chains up to --niter")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--burn-frac", type=float, default=0.25)
    ap.add_argument("--tau-factor", type=float, default=50.0)
    ap.add_argument("--rhat-max", type=float, default=1.01)
    ap.add_argument("--stuck-dlnl", type=float, default=20.0, help="drop replicas with mean lnL < median - this")
    return ap.parse_args()


def log(*a):
    print(*a, flush=True)


# ============================ data + likelihood ============================
def build(args):
    os.environ.setdefault("PYTHON_JULIACALL_THREADS", "1")
    from juliacall import Main as jl                      # Julia before numpy (libgcc clash on some systems)
    jl.seval("using GWecc")
    jl.seval(JL_CODE)
    import numpy as np
    import pandas as pd

    I = np.load(args.input, allow_pickle=True)
    data = np.array(I["data"], dtype=np.float64)          # (P, L) noisy residuals, exactly what the DNF saw
    x_clean = np.array(I["x_clean"], dtype=np.float64)
    sigma = float(I["sigma"]); snr = float(I["snr"])
    truth = {str(k): float(v) for k, v in zip(I["truth_names"], I["truth"])}
    P, L = data.shape
    toas = np.linspace(0.0, TSPAN_YR * 365.25 * 86400.0, L)
    psr = pd.read_csv(args.psr_csv)
    th = psr["theta"].to_numpy(np.float64)[:P]; ph = psr["phi"].to_numpy(np.float64)[:P]
    pdk = psr["pdist"].to_numpy(np.float64)[:P]          # kpc
    conv = jl.seval("a -> Array{Float64}(a)")
    J = dict(toas=conv(toas), th=conv(th), ph=conv(ph), pdk=conv(pdk))

    def model(d):
        x8 = np.array([d[k] for k in MODEL_ORDER])
        eta = d["q"] / (1.0 + d["q"]) ** 2
        try:
            S = np.asarray(jl.gw_model(x8, 0.0, 0.0, J["toas"], J["th"], J["ph"], J["pdk"], eta, True))
        except Exception:
            return None
        return S if np.all(np.isfinite(S)) else None

    clean = model(truth)
    if clean is None:
        sys.exit("GWecc.jl model is not finite at the true parameters")
    dev_store = float(np.abs(clean - x_clean).max() / np.abs(x_clean).max())   # float32 storage -> ~1e-6
    if dev_store > 1e-4:
        sys.exit(f"model(truth) differs from the stored clean signal by {dev_store:.2e} (wrong pulsars / time grid?)")
    ref = []                                              # vectorised model vs direct per-pulsar GWecc.jl call
    eta0 = truth["q"] / (1 + truth["q"]) ** 2
    for p in range(P):
        s = np.asarray(jl.GWecc.eccentric_pta_signal(
            J["toas"], th[p], ph[p], pdk[p], truth["cos_gwtheta"], truth["gwphi"], truth["psi"], truth["cos_inc"],
            truth["log10_M"], eta0, truth["log10_n"] - math.log10(math.pi), truth["e0"], 0.0, 0.0, 0.0, 0.0, 0.0,
            truth["log10_A"], True, False))
        ref.append(s - s.mean())
    dev = float(np.abs(clean - np.array(ref)).max() / np.abs(np.array(ref)).max())

    names = PARAMS + ["log10_sigma"]
    truth["log10_sigma"] = math.log10(sigma)
    x_true = np.array([truth[k] for k in names])
    lo = np.array([BOUNDS[k][0] for k in names]); hi = np.array([BOUNDS[k][1] for k in names])
    per = np.array([PERIODS.get(k, 0.0) for k in names]); pm = per > 0
    LOG_2PI = math.log(2 * math.pi)
    lnp_const = -float(np.sum(np.log(hi - lo)))

    def wrap(x):
        x = np.array(x, dtype=float, copy=True)
        x[..., pm] = lo[pm] + np.mod(x[..., pm] - lo[pm], per[pm])
        return x

    def lnlike(x):
        d = dict(zip(names, (float(v) for v in wrap(x))))
        sig = 10.0 ** d["log10_sigma"]
        S = model(d)
        if S is None:
            return -np.inf
        r = data - S
        ll = -0.5 * (float(np.sum(r * r)) / sig ** 2 + r.size * (LOG_2PI + 2.0 * math.log(sig)))
        return ll if np.isfinite(ll) else -np.inf

    def lnprior(x):          # periodic angles flat on R, capped at |x| < 1e6 (prevents numerical runaway)
        x = np.asarray(x)
        ok = np.all((x[~pm] >= lo[~pm]) & (x[~pm] <= hi[~pm])) and np.all(np.abs(x[pm]) < 1e6)
        return lnp_const if ok else -np.inf

    return dict(np=np, names=names, x_true=x_true, lo=lo, hi=hi, pm=pm, lnlike=lnlike, lnprior=lnprior, sigma=sigma,
                snr=snr, dev=dev, dev_store=dev_store, val_index=int(I["val_index"]), real_id=int(I["real_id"]))


# ============================ sampling ============================
def run(args):
    from mpi4py import MPI
    world = MPI.COMM_WORLD
    wr, ws = world.Get_rank(), world.Get_size()
    if ws % args.ntemps:
        sys.exit(f"MPI world size {ws} is not a multiple of --ntemps {args.ntemps}")
    nrep = ws // args.ntemps
    rep, ti = wr // args.ntemps, wr % args.ntemps
    comm = world.Split(color=rep, key=ti)
    B = build(args)
    np = B["np"]
    from PTMCMCSampler.PTMCMCSampler import PTSampler
    names, x_true, lo, hi, pm = B["names"], B["x_true"], B["lo"], B["hi"], B["pm"]
    lnlike, lnprior, ndim = B["lnlike"], B["lnprior"], len(names)
    assert B["dev"] < 1e-9, "vectorised GWecc.jl model differs from the direct call"
    os.makedirs(args.out_dir, exist_ok=True)

    lnl_true = lnlike(x_true)
    t0 = time.time()
    for _ in range(50):
        lnlike(x_true)
    dt = (time.time() - t0) / 50

    C = None
    if wr == 0:
        log(f"input {args.input} | validation row {B['val_index']} (realisation {B['real_id']}) | SNR {B['snr']:.2f} | "
            f"sigma {B['sigma']:.4e} s | model(truth) vs stored clean signal {B['dev_store']:.2e} | "
            f"vectorised vs direct GWecc.jl {B['dev']:.2e}")
        log(f"params ({ndim}): {names}")
        log(f"MPI ranks {ws} = {nrep} replicas x {args.ntemps} temperatures | lnL(truth) = {lnl_true:.3f} | "
            f"{1e3 * dt:.2f} ms per lnL | {args.niter} iterations per chain | start {args.start}")
    if wr == 0 and args.init_cov == "prior":
        # fully blind: proposal scale from the prior widths only; adaptive AM/SCAM/DE proposals learn the rest
        C = np.diag((args.prior_cov_frac * (hi - lo)) ** 2)
        log(f"initial proposal covariance: diagonal, 1-sigma = {args.prior_cov_frac} x prior width (no truth information)")
    elif wr == 0:
        # initial proposal covariance: local Fisher matrix at the injection (finite differences); diagonal fallback
        np.seterr(divide="ignore", invalid="ignore")
        E, s = np.eye(ndim), 1e-5 * (hi - lo)
        f = np.array([lnlike(x_true + E[i] * s[i]) for i in range(ndim)] + [lnlike(x_true - E[i] * s[i]) for i in range(ndim)])
        d2 = (f[:ndim] + f[ndim:] - 2 * lnl_true) / s ** 2
        try:
            h = np.where(np.isfinite(d2) & (d2 < 0), 0.5 / np.sqrt(np.abs(d2)), s)
            h = np.minimum(h, 0.01 * (hi - lo))
            ff = np.array([[[lnlike(x_true + a * h[i] * E[i] + b * h[j] * E[j]) for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
                            for j in range(ndim)] for i in range(ndim)])
            H = (ff[..., 0] - ff[..., 1] - ff[..., 2] + ff[..., 3]) / (4 * np.outer(h, h))
            C = np.linalg.inv(-0.5 * (H + H.T))
            np.linalg.cholesky(C)
            log("Fisher 1-sigma:", "  ".join(f"{k}={v:.2e}" for k, v in zip(names, np.sqrt(np.diag(C)))))
        except Exception as e:
            sd = np.where(np.isfinite(d2) & (d2 < 0), 1 / np.sqrt(np.abs(d2)), 1e-3 * (hi - lo))
            sd = np.minimum(sd, 0.05 * (hi - lo))
            C = np.diag(sd ** 2)
            log(f"Fisher matrix failed ({e}); diagonal proposal covariance, 1-sigma:", "  ".join(f"{k}={v:.2e}" for k, v in zip(names, sd)))
    if wr == 0:
        with open(os.path.join(args.out_dir, "run_info.json"), "w") as fo:
            json.dump(dict(names=names, x_true=x_true.tolist(), lnl_true=lnl_true, sigma=B["sigma"], snr=B["snr"],
                           val_index=B["val_index"], realisation=B["real_id"], nrep=nrep, ntemps=args.ntemps,
                           niter=args.niter, thin=args.thin, tmax=args.tmax, start=args.start, seed=args.seed,
                           init_cov_mode=args.init_cov, prior_cov_frac=args.prior_cov_frac,
                           init_cov=C.tolist(), ms_per_lnl=1e3 * dt, input=os.path.abspath(args.input),
                           model="GWecc.jl eccentric_pta_signal, Earth + pulsar term, mean-subtracted, l0 = gamma0 = 0, 12.5 yr"),
                      fo, indent=1)
    C = world.bcast(C, root=0)

    rng = np.random.default_rng([args.seed, 1 + rep, 1 + ti])
    x0 = x_true.copy()
    for _ in range(200):
        if args.start == "prior":
            x = rng.uniform(lo, hi)
        else:
            x = rng.multivariate_normal(x_true, C)
            x[~pm] = np.clip(x[~pm], lo[~pm] + 1e-12, hi[~pm] - 1e-12)
        if np.isfinite(lnprior(x)) and np.isfinite(lnlike(x)):
            x0 = x
            break

    rep_dir = os.path.join(args.out_dir, f"rep{rep}")
    os.makedirs(rep_dir, exist_ok=True)
    sampler = PTSampler(ndim, lnlike, lnprior, np.array(C, dtype=float), comm=comm, outDir=rep_dir,
                        resume=args.resume, verbose=(wr == 0))
    prng = np.random.default_rng([args.seed, 7, 1 + rep, 1 + ti])

    def prior_draw(x, it, beta):                          # redraw one parameter from its prior
        q = np.array(x, dtype=float, copy=True)
        j = int(prng.choice(np.arange(ndim)))
        q[j] = prng.uniform(lo[j], hi[j])
        return q, 0.0
    sampler.addProposalToCycle(prior_draw, 5)
    t0 = time.time()
    sampler.sample(x0, args.niter, Tmax=args.tmax, Tskip=100, isave=1000, covUpdate=1000,
                   SCAMweight=30, AMweight=20, DEweight=50, NUTSweight=0, MALAweight=0, HMCweight=0,
                   burn=10000, thin=args.thin, writeHotChains=True)
    if ti == 0:
        log(f"[replica {rep}] done in {(time.time() - t0) / 60:.1f} min | ladder {np.round(sampler.ladder, 3).tolist()}")
    world.barrier()
    return wr == 0


# ============================ convergence + outputs ============================
def analyze(args):
    import numpy as np
    import emcee
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import corner

    info = json.load(open(os.path.join(args.out_dir, "run_info.json")))
    names, x_true = info["names"], np.array(info["x_true"])
    ndim, thin_it = len(names), int(info["thin"])
    per = np.array([PERIODS.get(k, 0.0) for k in names]); pm = per > 0
    lo = np.array([BOUNDS[k][0] for k in names])

    def centre(X):           # wrap as the likelihood does, then centre periodic parameters on the truth
        X = np.array(X, dtype=float, copy=True)
        X[..., pm] = lo[pm] + np.mod(X[..., pm] - lo[pm], per[pm])
        X[..., pm] = x_true[pm] + np.mod(X[..., pm] - x_true[pm] + per[pm] / 2, per[pm]) - per[pm] / 2
        return X

    files = sorted(glob.glob(os.path.join(args.out_dir, "rep*", "chain_1.0.txt")),
                   key=lambda p: int(os.path.basename(os.path.dirname(p))[3:]))
    if not files:
        sys.exit("no rep*/chain_1.0.txt in " + args.out_dir)
    raw = [np.loadtxt(f, ndmin=2) for f in files]
    n = min(len(r) for r in raw)
    raw = [r[:n] for r in raw]
    burn = int(args.burn_frac * n)
    ch = centre(np.stack([r[:, :ndim] for r in raw], axis=1))           # (n, replicas, ndim)
    lnl = np.stack([r[:, ndim + 1] for r in raw], axis=1)
    acc = np.array([r[-1, ndim + 2] for r in raw]); pt_acc = np.array([r[-1, ndim + 3] for r in raw])
    R = ch.shape[1]
    mlnl = lnl[burn:].mean(0)
    keep = mlnl > np.median(mlnl) - args.stuck_dlnl
    post = ch[burn:, keep]
    M = post.shape[0]
    tau = emcee.autocorr.integrated_time(post, tol=0)
    tau = np.where(np.isfinite(tau), tau, float(M))   # parameter that never moved (short chains): treat as unconverged

    def split_rhat(c):
        h = c.shape[0] // 2
        c = np.concatenate([c[:h], c[h:2 * h]], axis=1)
        m, v = c.mean(0), c.var(0, ddof=1)
        W, Bv = v.mean(0), h * m.var(0, ddof=1)
        return np.sqrt(((h - 1) / h * W + Bv / h) / W)
    rhat = split_rhat(post)
    ess = M * keep.sum() / tau.max()
    ok_len = M > args.tau_factor * tau.max()
    ok_rhat = rhat.max() < args.rhat_max
    ok_mode = lnl.max() - info["lnl_true"] > -5
    converged = bool(ok_len and ok_rhat and ok_mode)
    th = max(1, int(0.5 * tau.min()))
    flat = post[::th].reshape(-1, ndim)
    lflat = lnl[burn:, keep][::th].reshape(-1)

    pt_lines = []
    for f in sorted(glob.glob(os.path.join(os.path.dirname(files[0]), "chain_*.txt")),
                    key=lambda p: float(os.path.basename(p)[6:-4])):
        try:
            last = np.loadtxt(f, ndmin=2)[-1]
            pt_lines.append(f"{os.path.basename(f)[6:-4]}: acc {last[ndim + 2]:.2f} swap {last[ndim + 3]:.2f}")
        except Exception:
            pass

    q16, q50, q84 = np.percentile(flat, [16, 50, 84], axis=0)
    q025, q975 = np.percentile(flat, [2.5, 97.5], axis=0)
    lines = [f"PTMCMC | GWecc.jl Earth + pulsar term | validation row {info['val_index']} | SNR {info['snr']} | "
             f"lnL(truth) {info['lnl_true']:.3f} | max lnL {lnl.max():.3f}",
             f"replicas {R} (kept {int(keep.sum())}) x {info['ntemps']} temps | iterations/chain {(n - 1) * thin_it} | "
             f"burn {burn * thin_it} it | thin {th * thin_it} it | samples {len(flat)} | ESS ~ {ess:.0f}",
             f"T=1 acceptance per replica: {np.round(acc, 2).tolist()} | PT swap acc: {np.round(pt_acc, 2).tolist()}",
             "replica 0 temperatures (T: acc, swap): " + " | ".join(pt_lines),
             "",
             "CONVERGENCE CHECKS",
             f"  [{'PASS' if ok_len else 'FAIL'}] chain length after burn {M * thin_it} it > {args.tau_factor:.0f} x tau_max "
             f"({args.tau_factor * tau.max() * thin_it:.0f} it)",
             f"  [{'PASS' if ok_rhat else 'FAIL'}] split-Rhat across replicas max {rhat.max():.4f} < {args.rhat_max}",
             f"  [{'PASS' if ok_mode else 'FAIL'}] mode: max lnL {lnl.max():.2f} vs lnL(truth) {info['lnl_true']:.2f} "
             f"(diff {lnl.max() - info['lnl_true']:+.2f})",
             f"  => converged: {converged}",
             "",
             "param          truth        median      -err       +err   tau[it]   Rhat   in95%  |bias|/sigma"]
    for j, k in enumerate(names):
        s = 0.5 * (q84[j] - q16[j])
        inside = q025[j] <= x_true[j] <= q975[j]
        lines.append(f"{k:12s} {x_true[j]: .6f} {q50[j]: .6f} {q50[j]-q16[j]: .2e} {q84[j]-q50[j]: .2e} "
                     f"{tau[j] * thin_it:8.0f} {rhat[j]:7.4f} {'yes' if inside else 'NO ':>5s} "
                     f"{abs(q50[j]-x_true[j]) / s if s > 0 else float('nan'):6.2f}")
    if (~keep).any():
        lines.append(f"excluded replicas (mean lnL < median - {args.stuck_dlnl}): {np.flatnonzero(~keep).tolist()}")
    if not converged:
        lines.append("NOT converged: rerun with --resume and a larger --niter")
    summary = "\n".join(lines)
    log(summary)
    with open(os.path.join(args.out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    np.savez(os.path.join(args.out_dir, "posterior.npz"), points=flat, log_l=lflat, names=np.array(names),
             truth=x_true, tau_iter=tau * thin_it, rhat=rhat, acc=acc, pt_acc=pt_acc, keep=keep,
             burn_iter=burn * thin_it, thin_iter=th * thin_it, n_iter=(n - 1) * thin_it, converged=converged)

    labels = [LABELS[k] for k in names]
    try:
        fig = corner.corner(flat, labels=labels, truths=x_true, bins=40, smooth=1.0, color="k", levels=(0.68, 0.95),
                            plot_datapoints=False, fill_contours=True, quantiles=[0.16, 0.5, 0.84],
                            show_titles=True, title_fmt=".4f")
        fig.suptitle(f"PTMCMC | validation row {info['val_index']} | SNR {info['snr']:.0f}", y=1.02)
        fig.savefig(os.path.join(args.out_dir, "corner.png"), dpi=150, bbox_inches="tight"); plt.close("all")
        it = np.arange(n) * thin_it
        fig, axes = plt.subplots(ndim + 1, 1, figsize=(12, 1.8 * (ndim + 1)), sharex=True)
        for j, ax in enumerate(axes[:-1]):
            ax.plot(it, ch[:, :, j], lw=0.3, alpha=0.5)
            ax.axhline(x_true[j], color="k", ls="--", lw=1); ax.axvline(burn * thin_it, color="r", ls=":", lw=1)
            ax.set_ylabel(labels[j])
        axes[-1].plot(it, lnl, lw=0.3, alpha=0.5); axes[-1].axhline(info["lnl_true"], color="k", ls="--", lw=1)
        axes[-1].set_ylim(np.percentile(lnl[burn:], 0.5) - 5, lnl.max() + 2)
        axes[-1].set_ylabel(r"$\ln L$"); axes[-1].set_xlabel("iteration (T = 1 chains, one colour per replica)")
        plt.tight_layout(); fig.savefig(os.path.join(args.out_dir, "trace.png"), dpi=110); plt.close("all")
    except Exception as e:
        log(f"WARNING: plots failed ({e})")
    log(f"done | outputs in {args.out_dir}/")


def main():
    args = parse()
    if args.analyze_only:
        analyze(args)
        return
    if run(args):
        analyze(args)


if __name__ == "__main__":
    main()
