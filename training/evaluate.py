#!/usr/bin/env python
"""
Evaluate trained posterior estimators on their validation set: log posterior density at the truth and coverage.

Inputs
  --val-dir    folder holding validation_set.npz, the validation set exactly as the trained models saw it
               (standardised residuals, standardised true parameters, predicted phases, SNRs). It is written by
               training/train_flow.py for every --phase pred run, and the paper's validation sets are on Zenodo.
  --ckpt-no    best.pt of the no-phase model           } at least one of the two; both give the
  --ckpt-pred  best.pt of the predicted-phase model    } with / without comparison of the paper
  The no-phase and predicted-phase runs of one config use the same realisations, noise and standardisation, so one
  validation_set.npz serves both (this is checked: the checkpoint statistics must match the file's).
  The phase network is not needed: the predicted phases stored in validation_set.npz are used.

What is computed (per model)
  LPD     mean log posterior density at the injected parameters, log q(theta* | x), in the standardised parameter
          space (Table 4; Sec. 8), overall and per SNR bin (Fig. 8);
  coverage  for each target and nominal level a in {68%, 95%, 99.7%}: fraction of validation realisations whose true
          value lies in the central a-credible interval of S posterior samples (Fig. 7). Intervals are taken in the
          standardised space; the map to physical units is monotone per target, so coverage is the same in both.
          Also stored: the rank u = P(theta < theta* | x) per realisation and target (full coverage curve C(a)).

Outputs (--out): summary.txt, metrics.json, evaluation_results.npz and, with --plot, coverage_bar.png, lpd_by_snr.png.

Examples
  # Fig. 7: DV4, 8 targets
  python training/evaluate.py --val-dir runs/dnf_dv4_8t/pred_phase \\
      --ckpt-no runs/dnf_dv4_8t/none_phase/best.pt --ckpt-pred runs/dnf_dv4_8t/pred_phase/best.pt --out eval/dv4_8t --plot
  # Table 4: DV5, 4 targets (LPD only, no sampling)
  python training/evaluate.py --val-dir runs/dnf_dv5_4t/pred_phase \\
      --ckpt-no runs/dnf_dv5_4t/none_phase/best.pt --ckpt-pred runs/dnf_dv5_4t/pred_phase/best.pt --ns 0 --out eval/dv5_dnf
  # Fig. 8: DV5, SNR 10-100, LPD per SNR bin
  python training/evaluate.py --val-dir runs/dnf_dv5_4t_snr10_100/pred_phase \\
      --ckpt-no runs/dnf_dv5_4t_snr10_100/none_phase/best.pt --ckpt-pred runs/dnf_dv5_4t_snr10_100/pred_phase/best.pt \\
      --ns 0 --out eval/dv5_snr10_100 --plot
"""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(REPO, "models"))

LEVELS = [(0.68, 0.16, 0.84), (0.95, 0.025, 0.975), (0.997, 0.0015, 0.9985)]   # nominal level, lower / upper quantile
LABELS = {"log10_n": r"$\log_{10}n$", "e0": r"$e_0$", "log10_M": r"$\log_{10}M$", "log10_A": r"$\log_{10}\mathcal{S}$",
          "cos_gwtheta": r"$\cos\theta$", "gwphi": r"$\phi_{\rm GW}$", "psi": r"$\psi$", "cos_inc": r"$\cos\iota$",
          "q": r"$q$", "log10_Mc": r"$\log_{10}\mathcal{M}$"}


def load_model(path, device):
    """Rebuild the PosteriorNet of training/train_flow.py from its checkpoint (no phase network attached)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state"]
    # flow type and phase use: train_flow.py checkpoints store both; the original run scripts' checkpoints (as used
    # for the paper) store flow_type / use_phase only for the CNF, so for those they are read from the weights
    flow = ck.get("flow_type") or ("cnf" if "cnf" in str(ck.get("model_module", "")) else "dnf")
    if "phase" in ck:
        use_phase = ck["phase"] == "pred"
    elif ck.get("use_phase") is not None:
        use_phase = bool(ck["use_phase"])
    else:
        use_phase = any(k.endswith("w_phase") for k in sd)
    mdl = importlib.import_module("hierarchical_cnf" if flow == "cnf" else "hierarchical_dnf")
    mdl.THETA_DIM = int(ck["THETA_DIM"])
    kw = dict(seq_len=int(ck["L"]), n_pulsars=int(ck["P"]), use_phase=use_phase, phase_provider=None,
              x_mean=ck["X_mean"], x_std=ck["X_std"], target_names=list(ck["target_names"]),
              phase_target_names=list(ck["phase_target_names"]), ctx_dim=int(ck["CTX_DIM"]))
    if flow == "cnf":
        kw.update(cnf_hidden=ck["cnf_hidden"], atol=ck["cnf_atol"], rtol=ck["cnf_rtol"], method=ck["cnf_method"],
                  step_size=ck["cnf_step_size"])
    model = mdl.PosteriorNet(**kw)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in list(missing) + list(unexpected) if "phase_provider" not in k]
    if bad:
        raise RuntimeError(f"{path}: checkpoint does not match the model ({bad[:5]} ...)")
    return model.to(device).eval(), ck, flow, use_phase


def contexts(model, flow, x, phase):
    out = model._contexts(x, phase)
    return (out[0], out[1], out[2]) if flow == "dnf" else (out[0], out[1], None)


def sample(model, flow, hb, hd, ga, S, gen):
    """S posterior samples for each of the B realisations -> (B, S, D)."""
    B = hb.size(0)
    rep = lambda h: None if h is None else h.repeat_interleave(S, 0)
    if flow == "dnf":
        z = torch.randn(B * S, model.flow.D, device=hb.device, generator=gen)
        th = model.flow.inv_from_z(z, rep(hb), h_delta=rep(hd), gate=rep(ga))[0]
    else:
        torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=gen, device=hb.device)))
        th = model.flow.sample(B * S, rep(hb), h_delta=rep(hd))
    return th.view(B, S, -1)


def evaluate(model, ck, flow, use_phase, V, args, device):
    X, Y, PH = V["X_va_std"], V["y_va_std"], V.get("phi_pred_va")
    N = X.shape[0] if args.n <= 0 else min(args.n, X.shape[0])
    D = Y.shape[1]
    if use_phase and PH is None:
        raise SystemExit("validation_set.npz has no phi_pred_va (it must come from a --phase pred run)")
    lp = np.zeros(N)
    inside = np.zeros((N, len(LEVELS), D), bool) if args.ns > 0 else None
    u = np.zeros((N, D), np.float32) if args.ns > 0 else None
    qs = torch.tensor([q for _, lo, hi in LEVELS for q in (lo, hi)], device=device)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    t0 = time.time()
    bs = args.bs if args.ns > 0 else 256
    for a in range(0, N, bs):
        b = min(N, a + bs)
        x = torch.as_tensor(X[a:b], dtype=torch.float32, device=device)
        y = torch.as_tensor(Y[a:b], dtype=torch.float32, device=device)
        ph = torch.as_tensor(PH[a:b], dtype=torch.float32, device=device) if use_phase else None
        with torch.no_grad():
            hb, hd, ga = contexts(model, flow, x, ph)
            lp[a:b] = (model.flow.log_prob(y, hb, h_delta=hd, gate=ga) if flow == "dnf"
                       else model.flow.log_prob(y, hb, h_delta=hd)).double().cpu().numpy()
            if args.ns > 0:
                th = sample(model, flow, hb, hd, ga, args.ns, gen)
                q = torch.quantile(th, qs, dim=1)                                    # (2 * levels, B, D)
                inside[a:b] = torch.stack([(q[2 * k] <= y) & (y <= q[2 * k + 1]) for k in range(len(LEVELS))], 1).cpu().numpy()
                u[a:b] = (th < y[:, None, :]).float().mean(1).cpu().numpy()
        if args.ns > 0 and (a // bs) % 50 == 0:
            el = time.time() - t0
            print(f"    {b}/{N} | {el / 60:.1f} min | ETA {el / b * (N - b) / 60:.1f} min", flush=True)
    return dict(lpd=lp, inside=inside, u=u, N=N)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-dir", required=True, help="folder with validation_set.npz (training output or Zenodo)")
    ap.add_argument("--ckpt-no", help="best.pt of the no-phase model")
    ap.add_argument("--ckpt-pred", help="best.pt of the predicted-phase model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ns", type=int, default=4000, help="posterior samples per realisation for coverage (0: LPD only)")
    ap.add_argument("--bs", type=int, default=32, help="realisations per batch when sampling")
    ap.add_argument("--n", type=int, default=0, help="first N validation realisations only (0: all)")
    ap.add_argument("--snr-bins", type=float, nargs="+", default=[10, 15, 20, 30, 50, 75, 100],
                    help="SNR bin edges for the LPD (default: those of Fig. 8; the last bin includes its upper edge)")
    ap.add_argument("--seed", type=int, default=1041)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    if not (args.ckpt_no or args.ckpt_pred):
        ap.error("give --ckpt-no and/or --ckpt-pred")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(args.out, exist_ok=True)

    vpath = os.path.join(args.val_dir, "validation_set.npz") if os.path.isdir(args.val_dir) else args.val_dir
    V = dict(np.load(vpath, allow_pickle=True))
    names = [str(s) for s in V["target_names"]]
    snr = np.asarray(V["snr_va"], float)
    print(f"validation set: {vpath} | {V['X_va_std'].shape[0]} realisations | targets {names} | device {device}")

    R, meta = {}, {}
    for tag, path in (("no_phase", args.ckpt_no), ("pred_phase", args.ckpt_pred)):
        if not path:
            continue
        model, ck, flow, use_phase = load_model(path, device)
        if [str(s) for s in ck["target_names"]] != names:
            raise SystemExit(f"{path}: targets {list(ck['target_names'])} differ from the validation set's {names}")
        for k in ("y_mean", "y_std", "X_mean", "X_std"):   # same realisations, noise and standardisation
            if not np.allclose(np.asarray(ck[k]).ravel(), np.asarray(V[k]).ravel(), rtol=1e-5, atol=1e-6):
                raise SystemExit(f"{path}: {k} differs from validation_set.npz; this checkpoint was trained on other data")
        print(f"{tag}: {flow.upper()} | epoch {ck['epoch']} | {path}", flush=True)
        R[tag] = evaluate(model, ck, flow, use_phase, V, args, device)
        meta[tag] = dict(ckpt=path, flow=flow, epoch=int(ck["epoch"]))
    N = min(r["N"] for r in R.values())
    snr = snr[:N]

    # ------------------------------------------------------------------------------------------- summary
    M = dict(validation_set=vpath, n_realisations=N, targets=names, models=meta, levels=[l for l, _, _ in LEVELS],
             snr_bins=args.snr_bins, n_samples=args.ns)
    L = [f"validation set {vpath} | N = {N} | targets {names}"]
    edges = np.asarray(args.snr_bins, float)
    for tag, r in R.items():
        lp = r["lpd"][:N]
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (snr >= lo) & (snr < hi) if hi < edges[-1] else (snr >= lo) & (snr <= hi)
            bins.append(dict(lo=float(lo), hi=float(hi), n=int(s.sum()),
                             lpd=float(lp[s].mean()) if s.any() else float("nan"),
                             sem=float(lp[s].std(ddof=1) / np.sqrt(s.sum())) if s.sum() > 1 else float("nan")))
        M[tag] = dict(lpd_mean=float(lp.mean()), lpd_sem=float(lp.std(ddof=1) / np.sqrt(N)), lpd_by_snr=bins)
        L.append(f"{tag:10s}: mean LPD {lp.mean():.3f} +- {lp.std(ddof=1) / np.sqrt(N):.3f} (standardised space)")
        if r["inside"] is not None:
            cov = r["inside"][:N].mean(0)
            M[tag]["coverage"] = {n: {f"{100 * l:g}%": float(cov[k, j]) for k, (l, _, _) in enumerate(LEVELS)}
                                  for j, n in enumerate(names)}
    if len(R) == 2:
        g = R["pred_phase"]["lpd"][:N] - R["no_phase"]["lpd"][:N]
        M["lpd_gain"] = dict(mean=float(g.mean()), sem=float(g.std(ddof=1) / np.sqrt(N)), frac_improved=float((g > 0).mean()))
        L.append(f"LPD gain (pred - no): {g.mean():.3f} +- {g.std(ddof=1) / np.sqrt(N):.3f} | "
                 f"improved for {100 * (g > 0).mean():.0f}% of realisations")
        gb = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (snr >= lo) & (snr < hi) if hi < edges[-1] else (snr >= lo) & (snr <= hi)
            gb.append(dict(lo=float(lo), hi=float(hi), n=int(s.sum()),
                           gain=float(g[s].mean()) if s.any() else float("nan"),
                           sem=float(g[s].std(ddof=1) / np.sqrt(s.sum())) if s.sum() > 1 else float("nan"),
                           frac_improved=float((g[s] > 0).mean()) if s.any() else float("nan")))
        M["lpd_gain"]["by_snr"] = gb
    L.append("")
    L.append("LPD per SNR bin: " + " | ".join(f"[{b['lo']:g},{b['hi']:g}) n={b['n']}" for b in M[next(iter(R))]["lpd_by_snr"]))
    for tag in R:
        L.append(f"  {tag:10s} " + " | ".join(f"{b['lpd']:8.3f}" for b in M[tag]["lpd_by_snr"]))
    if "lpd_gain" in M:
        L.append(f"  {'gain':10s} " + " | ".join(f"{b['gain']:8.3f}" for b in M["lpd_gain"]["by_snr"]))
    if args.ns > 0:
        L.append("")
        L.append(f"coverage (central intervals, S = {args.ns}); binomial 1-sigma error: "
                 + ", ".join(f"{100 * np.sqrt(l * (1 - l) / N):.2f}% at {100 * l:g}%" for l, _, _ in LEVELS))
        L.append(f"{'target':12s} | " + " | ".join(f"{100 * l:5.1f}%: " + "  ".join(f"{t[:4]:>6s}" for t in R)
                                                   for l, _, _ in LEVELS))
        for j, n in enumerate(names):
            L.append(f"{n:12s} | " + " | ".join(
                "        " + "  ".join(f"{100 * R[t]['inside'][:N, k, j].mean():6.2f}" for t in R)
                for k in range(len(LEVELS))))
    txt = "\n".join(L)
    print("\n" + txt)
    open(os.path.join(args.out, "summary.txt"), "w").write(txt + "\n")
    json.dump(M, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    save = dict(target_names=np.array(names), levels=np.array([l for l, _, _ in LEVELS]), snr=snr,
                snr_bins=edges, n_samples=args.ns)
    for tag, r in R.items():
        save[f"lpd_{tag}"] = r["lpd"][:N]
        if r["inside"] is not None:
            save[f"inside_{tag}"] = r["inside"][:N]; save[f"u_{tag}"] = r["u"][:N]
    np.savez_compressed(os.path.join(args.out, "evaluation_results.npz"), **save)
    if args.plot:
        plots(args.out, names, R, M, N, args.ns)
    print("outputs in", args.out)


def plots(out, names, R, M, N, ns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    col = {"no_phase": "#d9776e", "pred_phase": "#4a90d9"}
    lab = {"no_phase": r"no $\phi$", "pred_phase": r"pred $\phi$"}
    if ns > 0:
        x = np.arange(len(names)); tags = list(R); w = 0.8 / (len(LEVELS) * len(tags))
        fig, ax = plt.subplots(figsize=(1.6 * len(names) + 2, 4.6))
        for k, (l, _, _) in enumerate(LEVELS):
            for i, t in enumerate(tags):
                c = R[t]["inside"][:N, k].mean(0)
                ax.bar(x + (k * len(tags) + i - (len(LEVELS) * len(tags) - 1) / 2) * w, 100 * c, w, color=col[t],
                       alpha=[1.0, 0.7, 0.45][k], edgecolor="#555555", lw=0.5, yerr=100 * np.sqrt(c * (1 - c) / N),
                       error_kw=dict(lw=0.6, capsize=1.5), label=f"{lab[t]} ({100 * l:g}%)")
            ax.axhline(100 * l, ls="--", color="#666666", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([LABELS.get(n, n) for n in names], fontsize=13)
        ax.set_ylabel("coverage (%)"); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=0.25)
        ax.legend(ncol=len(LEVELS) * len(tags), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(out, "coverage_bar.png"), dpi=180, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for t in R:
        b = M[t]["lpd_by_snr"]; xc = [np.sqrt(v["lo"] * v["hi"]) for v in b]
        ax.errorbar(xc, [v["lpd"] for v in b], yerr=[v["sem"] for v in b], marker="o", color=col[t], label=lab[t],
                    mfc="white" if t == "no_phase" else col[t], capsize=2)
    ax.set_xscale("log"); ax.set_xlabel("SNR"); ax.set_ylabel("mean LPD at the truth"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "lpd_by_snr.png"), dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
