#!/usr/bin/env python
"""
Train a posterior estimator q(theta | x) for eccentric-binary source parameters from simulated PTA residuals.

One script for all posterior models in the paper:
  * flow: discrete (RealNVP, "dnf") or continuous normalizing flow ("cnf");
  * conditioning: hierarchical self-attention Transformer over the 10 pulsars' residuals;
  * --phase none  no-phase baseline
    --phase pred  predicted-phase conditioning: a frozen phase network (PV2 or PV1) predicts the Earth-term
                  orbital phase phi(t) from the same noisy residuals; it enters the Transformer through the
                  physics-informed phase encoding (PIPE) and acts on the phase-sensitive targets only.

Each experiment is a YAML file in training/configs/:
  dnf_dv5_4t.yaml   DNF, DV5, 4 targets               (Fig. 5, Table 4)
  cnf_dv5_4t.yaml   CNF, DV5, 4 targets               (Fig. 5, Table 4)
  dnf_dv4_8t.yaml   DNF, DV4, 8 targets               (Figs. 6-7, Sec. 7.4)
  dnf_dv5_4t_snr10_100.yaml  DNF, DV5, 4 targets, SNR 10-100 log-uniform   (Sec. 8, Figs. 8-9)
  dnf_dv3_4t.yaml   DNF, DV3 (sampled distances, random phases), 4 targets, phase net PV1   (Fig. 11)

Usage:
  python training/train_flow.py --config training/configs/dnf_dv5_4t.yaml --phase none
  python training/train_flow.py --config training/configs/dnf_dv5_4t.yaml --phase pred
  (--data, --phase-ckpt, --out, --epochs override the config)

Procedure (identical for every configuration):
  1. load X_B (Earth + pulsar terms), subtract each pulsar's mean;
  2. add white Gaussian noise: SNR rho ~ U[snr_lo, snr_hi] per realisation (log10 rho uniform if
     snr_sampling: log_uniform), sigma = ||s|| / rho, one fixed draw;
  3. split realisations 90/10 into training and validation;
  4. standardise inputs (per pulsar and time sample) and targets with training-set statistics;
  5. train with AdamW, gradient clipping 0.5, ReduceLROnPlateau, early stopping on the validation NLL
     (mean over the best 99.9% of validation realisations; the plain mean is logged as val_nll_all).

Outputs in --out (default runs/<config name>/<phase>/): best.pt, last.pt, loss_log.csv, training_curves.png,
validation_set.npz (predicted-phase runs, unless save_validation is false).
"""
import os
import sys
import csv
import math
import random
import argparse
import platform

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import TensorDataset, DataLoader

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(REPO, "models"))
from phase_predictor import PhaseProvider  # noqa: E402

SEED = 42                     # training seed (split, noise, initialisation); independent of the dataset seed
DEFAULTS = dict(
    flow="dnf",
    data=None,                                   # .npz from data/generate.py
    targets=["log10_n", "e0", "log10_M", "log10_A"],
    phase_targets=["log10_n", "e0", "log10_M"],  # parameters that set phi(t); receive the phase contribution
    phase_ckpt=None,                             # phase network for --phase pred
    ctx_dim=64,
    snr=[20, 30],
    snr_sampling="uniform",                     # uniform | log_uniform (log10 SNR ~ U[log10 lo, log10 hi])
    val_split=0.10,
    batch_size=128,
    lr=1e-4,
    weight_decay=1e-4,
    grad_clip=0.5,
    epochs=300,
    patience=15,                                 # early stopping
    lr_patience=4,                               # ReduceLROnPlateau
    lr_factor=0.5,
    lr_min=1e-6,
    min_delta=1e-3,
    val_trim=0.001,                              # robust validation NLL: drop the worst 0.1%
    phase_unwrap=True,                           # phase tokens: average the unwrapped phase, then wrap
    save_validation=None,                        # default: True for --phase pred
    cnf=dict(hidden=192, method="rk4", step_size=0.1, atol=1e-3, rtol=1e-3),
    overrides={},                                # per-phase overrides, e.g. {pred: {patience: 30}}
)


# ----------------------------------------------------------------------------------------------- config
def load_config():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", choices=["none", "pred"], required=True)
    ap.add_argument("--data")
    ap.add_argument("--phase-ckpt")
    ap.add_argument("--out")
    ap.add_argument("--epochs", type=int)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = {**DEFAULTS, **(yaml.safe_load(f) or {})}
    cfg["cnf"] = {**DEFAULTS["cnf"], **cfg.get("cnf", {})}
    cfg.update((cfg.get("overrides") or {}).get(a.phase, {}))
    resolve = lambda p: p if (p is None or os.path.isabs(p)) else os.path.normpath(os.path.join(REPO, p))
    cfg["data"] = resolve(a.data or cfg["data"])
    cfg["phase_ckpt"] = resolve(a.phase_ckpt or cfg["phase_ckpt"])
    if a.epochs:
        cfg["epochs"] = a.epochs
    name = os.path.splitext(os.path.basename(a.config))[0]
    cfg["out"] = a.out or os.path.join(REPO, "runs", name, f"{a.phase}_phase")
    cfg["phase"] = a.phase
    if cfg["save_validation"] is None:
        cfg["save_validation"] = a.phase == "pred"
    if a.phase == "pred" and not cfg["phase_ckpt"]:
        ap.error("--phase pred needs phase_ckpt (config) or --phase-ckpt")
    return cfg


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ------------------------------------------------------------------------------------------------- data
def add_noise(X, snr_lo, snr_hi, seed, sampling="uniform"):
    """White Gaussian noise with SNR ~ U[snr_lo, snr_hi] (or log-uniform) per realisation; X: (R, P*L)."""
    rg = np.random.default_rng(seed)
    if sampling == "log_uniform":
        snr = 10.0 ** rg.uniform(np.log10(snr_lo), np.log10(snr_hi), size=X.shape[0])
    elif sampling == "uniform":
        snr = rg.uniform(snr_lo, snr_hi, size=X.shape[0])
    else:
        raise ValueError(f"snr_sampling must be uniform or log_uniform, not {sampling!r}")
    sigma = np.sqrt(np.sum(X ** 2, axis=1)).clip(min=1e-12) / snr
    return X + rg.normal(0.0, sigma[:, None], size=X.shape), snr, sigma


def split(R, val_split, seed):
    idx = np.arange(R)
    np.random.default_rng(seed).shuffle(idx)
    n_val = int(round(val_split * R))
    return np.sort(idx[n_val:]), np.sort(idx[:n_val])


def standardise(a_tr, a_va):
    mean = a_tr.mean(dim=0, keepdim=True)
    std = a_tr.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-12)
    return (a_tr - mean) / std, (a_va - mean) / std, mean, std


def load_data(cfg):
    d = np.load(cfg["data"], allow_pickle=True)
    X_B, Y, phase_B, cols = d["X_B"], d["Y_by_pulsar"], d["phase_B"], list(d["param_cols"])
    P, R, L = X_B.shape
    if "log10_Mc" not in cols:                       # chirp mass, available as an optional target
        eta = Y[:, :, cols.index("q")] / (1.0 + Y[:, :, cols.index("q")]) ** 2
        Y = np.concatenate([Y, np.log10(10.0 ** Y[:, :, cols.index("log10_M")] * eta ** 0.6)[..., None]], axis=2)
        cols.append("log10_Mc")
    tidx = [cols.index(n) for n in cfg["targets"]]

    X_clean = np.transpose(X_B - X_B.mean(axis=2, keepdims=True), (1, 0, 2))           # (R, P, L)
    X_flat, snr, sigma = add_noise(X_clean.reshape(R, P * L), *cfg["snr"], seed=SEED + 12345,
                                  sampling=cfg["snr_sampling"])
    X = X_flat.reshape(R, P, L)
    tr, va = split(R, cfg["val_split"], SEED)

    X_tr, X_va, X_mean, X_std = standardise(torch.as_tensor(X[tr].reshape(len(tr), -1), dtype=torch.float32),
                                            torch.as_tensor(X[va].reshape(len(va), -1), dtype=torch.float32))
    y_tr, y_va, y_mean, y_std = standardise(torch.as_tensor(Y[0, tr][:, tidx], dtype=torch.float32),
                                            torch.as_tensor(Y[0, va][:, tidx], dtype=torch.float32))
    return dict(P=P, L=L, R=R, cols=cols, tidx=tidx, tr=tr, va=va, phase_B=phase_B, Y=Y,
                X_clean=X_clean, X=X, snr=snr, sigma=sigma,
                X_tr=X_tr.reshape(len(tr), P, L), X_va=X_va.reshape(len(va), P, L), y_tr=y_tr, y_va=y_va,
                X_mean=X_mean, X_std=X_std, y_mean=y_mean, y_std=y_std)


# ------------------------------------------------------------------------------------------------ model
def build_model(cfg, D, device):
    if cfg["flow"] == "cnf":
        import hierarchical_cnf as mdl
    else:
        import hierarchical_dnf as mdl
    mdl.THETA_DIM = len(cfg["targets"])               # module-level dimension used by the flow builders

    provider = None
    if cfg["phase"] == "pred":
        provider = PhaseProvider(phase_ckpt_path=cfg["phase_ckpt"], device=device, base_len=D["L"],
                                 unwrap=cfg["phase_unwrap"])
    kw = dict(seq_len=D["L"], n_pulsars=D["P"], use_phase=provider is not None, phase_provider=provider,
              x_mean=D["X_mean"], x_std=D["X_std"], target_names=cfg["targets"],
              phase_target_names=cfg["phase_targets"], ctx_dim=cfg["ctx_dim"])
    if cfg["flow"] == "cnf":
        c = cfg["cnf"]
        kw.update(cnf_hidden=c["hidden"], atol=c["atol"], rtol=c["rtol"], method=c["method"], step_size=c["step_size"])
    return mdl.PosteriorNet(**kw).to(device), provider


def phase_weights(model):
    """Learned weights of the positional and phase encodings (logged)."""
    try:
        get = lambda m, n: float(getattr(m, n).detach().cpu()) if hasattr(m, n) else float("nan")
        return (get(model.cond_base.net.temporal, "w_pos"), get(model.cond_phase.net.temporal, "w_pos"),
                get(model.cond_phase.net.temporal, "w_phase"))
    except Exception:
        return (float("nan"),) * 3


# --------------------------------------------------------------------------------------------- training
def run_epoch(model, loader, device, opt=None, clip=None, val_trim=0.0):
    """Training pass (opt given) -> mean NLL; validation pass -> (robust NLL, plain mean NLL)."""
    if opt is not None:
        model.train()
        total, n, skipped = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            nll = -model.log_prob(yb, xb, None).mean()
            if not torch.isfinite(nll):
                skipped += 1; opt.zero_grad(set_to_none=True); continue
            nll.backward()
            if not torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(), clip)):
                skipped += 1; opt.zero_grad(set_to_none=True); continue
            opt.step()
            total += float(nll.item()) * xb.size(0); n += xb.size(0)
        if skipped:
            print(f"  skipped {skipped} non-finite batches")
        return total / max(n, 1)

    model.eval()
    with torch.no_grad():
        per = torch.cat([(-model.log_prob(yb.to(device), xb.to(device), None)).double().cpu() for xb, yb in loader])
    per = torch.where(torch.isfinite(per), per, torch.full_like(per, float("inf")))
    k = max(1, int(math.ceil(len(per) * (1.0 - val_trim))))
    return float(torch.sort(per).values[:k].mean()), float(per.mean())


def checkpoint(cfg, D, model, opt, sched, ep, best_val, no_improve, weights):
    ck = dict(epoch=ep, best_val=best_val, epochs_no_improve=no_improve,
              model_state=model.state_dict(), opt_state=opt.state_dict(), scheduler_state=sched.state_dict(),
              target_names=cfg["targets"], phase_target_names=cfg["phase_targets"],
              phase_target_idx=[cfg["targets"].index(n) for n in cfg["phase_targets"]],
              THETA_DIM=len(cfg["targets"]), attention_type="self_attention", P=D["P"], L=D["L"],
              CTX_DIM=cfg["ctx_dim"], X_mean=D["X_mean"], X_std=D["X_std"], y_mean=D["y_mean"], y_std=D["y_std"],
              base_w_pos=weights[0], phase_w_pos=weights[1], phase_w_phase=weights[2],
              flow_type=cfg["flow"], phase=cfg["phase"], phase_ckpt=cfg["phase_ckpt"], data=cfg["data"])
    if cfg["flow"] == "cnf":
        c = cfg["cnf"]
        ck.update(model_module="hierarchical_cnf", architecture_version="cnf_hierarchical_self_attention_exact_v1",
                  cnf_divergence="exact", phase_gate="explicit", cnf_atol=c["atol"], cnf_rtol=c["rtol"],
                  cnf_method=c["method"], cnf_step_size=c["step_size"], cnf_hidden=c["hidden"])
    return ck


def plot_curves(path, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [r[0] for r in log]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ep, [r[1] for r in log], label="train NLL")
    ax.plot(ep, [r[2] for r in log], label="validation NLL (used for selection)")
    ax.plot(ep, [r[3] for r in log], ":", color="gray", label="validation NLL, plain mean")
    ax.set_xlabel("epoch"); ax.set_ylabel("NLL"); ax.grid(ls="--", alpha=0.4); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def save_validation(cfg, D, provider, device, path, best_path):
    """Validation set as seen by the trained model (for posterior plots and coverage tests)."""
    va = D["va"]
    out = dict(X_va_std=D["X_va"].numpy().astype(np.float32), y_va_std=D["y_va"].numpy().astype(np.float32),
               X_va_clean=D["X_clean"][va].astype(np.float32), X_va_noisy=D["X"][va].astype(np.float32),
               y_va_targets=D["Y"][0, va][:, D["tidx"]].astype(np.float32), y_va_full=D["Y"][0, va].astype(np.float32),
               phi_va=D["phase_B"][va].astype(np.float32),
               X_mean=D["X_mean"].numpy(), X_std=D["X_std"].numpy(), y_mean=D["y_mean"].numpy(), y_std=D["y_std"].numpy(),
               snr_va=D["snr"][va], sigma_va=D["sigma"][va], log10_sigma_va=np.log10(np.clip(D["sigma"][va], 1e-300, None)),
               val_r=va, train_r=D["tr"], param_cols=np.array(D["cols"]), target_names=np.array(cfg["targets"]),
               phase_target_names=np.array(cfg["phase_targets"]), tidx=np.array(D["tidx"], dtype=np.int64),
               seed=np.array(SEED), snr_lo=np.array(cfg["snr"][0]), snr_hi=np.array(cfg["snr"][1]),
               data_file=np.array(cfg["data"]), best_ckpt=np.array(best_path), ctx_dim=np.array(cfg["ctx_dim"]),
               add_noise=np.array(True), snr_sampling=np.array(cfg["snr_sampling"]), use_true_phase=np.array(False),
               use_phase_provider=np.array(provider is not None), use_phase=np.array(provider is not None))
    if provider is not None:
        provider.x_mean, provider.x_std = D["X_mean"].to(device), D["X_std"].to(device)
        phis, lks = [], []
        with torch.no_grad():
            for i in range(0, len(D["X_va"]), 1024):
                phis.append(provider(D["X_va"][i:i + 1024].to(device))[:, 0].cpu())
                if getattr(provider, "last_log10_kappa", None) is not None:
                    lks.append(provider.last_log10_kappa.cpu())
        out["phi_pred_va"] = torch.cat(phis).numpy().astype(np.float32)
        rel = bool(getattr(provider, "phase_rel", False))         # PV1 predicts phi(t) - phi(0)
        ref = D["phase_B"][va]
        out["phi_va_ref"] = (ref - ref[:, :1] if rel else ref).astype(np.float32)
        out["phase_rel"] = np.array(rel)
        out["phase_ckpt"] = np.array(cfg["phase_ckpt"])
        if lks:
            out["log10_kappa_va"] = torch.cat(lks).numpy().astype(np.float32)
    np.savez(path, **out)


def main():
    cfg = load_config()
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() and platform.system() == "Darwin"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(cfg["out"], exist_ok=True)
    print(f"config: flow={cfg['flow']} phase={cfg['phase']} targets={cfg['targets']} ctx={cfg['ctx_dim']} "
          f"lr={cfg['lr']} batch={cfg['batch_size']} patience={cfg['patience']}/{cfg['lr_patience']} device={device}")
    print("data:", cfg["data"])

    D = load_data(cfg)
    print(f"realisations: {D['R']} (train {len(D['tr'])}, validation {len(D['va'])}) | pulsars {D['P']} | samples {D['L']}")
    train_loader = DataLoader(TensorDataset(D["X_tr"], D["y_tr"]), batch_size=cfg["batch_size"], shuffle=True,
                              pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(TensorDataset(D["X_va"], D["y_va"]), batch_size=cfg["batch_size"], shuffle=False,
                            pin_memory=device.type == "cuda")

    model, provider = build_model(cfg, D, device)
    print(f"trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=cfg["lr_factor"],
                                                       patience=cfg["lr_patience"], threshold=cfg["min_delta"],
                                                       threshold_mode="abs", min_lr=cfg["lr_min"])

    best_path, last_path = os.path.join(cfg["out"], "best.pt"), os.path.join(cfg["out"], "last.pt")
    csv_path = os.path.join(cfg["out"], "loss_log.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_nll", "val_nll", "val_nll_all", "lr",
                                "base_w_pos", "phase_w_pos", "phase_w_phase", "epochs_no_improve"])
    best_val, no_improve, log = float("inf"), 0, []
    for ep in range(1, cfg["epochs"] + 1):
        tr = run_epoch(model, train_loader, device, opt=opt, clip=cfg["grad_clip"])
        va, va_all = run_epoch(model, val_loader, device, val_trim=cfg["val_trim"])
        if not np.isfinite(va):
            print(f"non-finite validation NLL at epoch {ep}; stopping (best checkpoint kept)")
            break
        weights = phase_weights(model)
        sched.step(va)
        improved = va < best_val - cfg["min_delta"]
        best_val, no_improve = (va, 0) if improved else (best_val, no_improve + 1)
        lr = opt.param_groups[0]["lr"]
        log.append((ep, tr, va, va_all))
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, tr, va, va_all, lr, *weights, no_improve])
        ck = checkpoint(cfg, D, model, opt, sched, ep, best_val, no_improve, weights)
        torch.save(ck, last_path)
        if improved:
            torch.save(ck, best_path)
        print(f"[{ep:03d}] train {tr:.5f}  val {va:.5f}  val_all {va_all:.4g}  lr {lr:.2e}  "
              f"no_improve {no_improve}/{cfg['patience']}  best {best_val:.5f}", flush=True)
        if no_improve >= cfg["patience"]:
            print(f"early stopping at epoch {ep}")
            break
    plot_curves(os.path.join(cfg["out"], "training_curves.png"), log)
    if cfg["save_validation"]:
        save_validation(cfg, D, provider, device, os.path.join(cfg["out"], "validation_set.npz"), best_path)
    print("best checkpoint:", best_path)


if __name__ == "__main__":
    main()
