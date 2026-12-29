#!/usr/bin/env python
"""
Phase network: predicts the shared Earth-term orbital phase phi(t) (as cos/sin at all 400 samples) and the
realisation SNR from the noisy residuals of all pulsars. Normally launched through train_phase.py with a config:

  phase_prediction/configs/pv2.yaml   PV2: absolute phase phi(t), trained on DVP2 (fixed distances, zero phases)   Fig. 4
  phase_prediction/configs/pv1.yaml   PV1: relative phase phi(t) - phi(0) + per-realisation von Mises concentration
                           (kappa head, gradients detached), trained on DV1 (sampled distances, random phases)  Fig. 10

Settings (environment variables, set by train_phase.py from the config):
  DATA_PATH, NPZ_NAME  dataset (from data/generate.py)
  OUT_DIR              output directory
  FRESH_NOISE=1        new noise and log-uniform SNR in [10, 100] for every training batch (validation noise fixed)
  FULLRES=1            cos/sin predicted at all 400 samples (tokens repeated x4 + full-rate input skip)
  L_INC=0              weight of the optional increment loss (0 in the paper)
  PHASE_REL            1: target phi(t) - phi(0) (PV1); 0: absolute phi(t) (PV2)
  KAPPA_HEAD           1: auxiliary von Mises concentration head (PV1); 0: none (PV2)
  EPOCHS=300           maximum; early stopping on the validation phase error
  N_SUB                >0: quick test on the first N_SUB realisations

Training: AdamW (lr 2e-4), batch 256, 5-epoch warm-up then cosine decay, AMP on CUDA; split 90/10 by
realisation with seed 42. The best checkpoint (lowest validation circular phase error) is used by the flows.
"""
import os, math, time, random, platform, csv
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================================
# Reproducibility
# ==========================================================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

if torch.backends.cudnn.is_available():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

print(f"Global seed set to: {SEED}")


# ==========================================================
# Device
# ==========================================================
device = torch.device(
    "mps" if torch.backends.mps.is_available() and platform.system() == "Darwin"
    else ("cuda" if torch.cuda.is_available() else "cpu")
)

AMP_ENABLED = device.type == "cuda"
amp_device_type = "cuda" if device.type == "cuda" else ("mps" if device.type == "mps" else "cpu")

print("Device:", device, "| AMP:", AMP_ENABLED)

scaler = torch.amp.GradScaler("cuda", enabled=AMP_ENABLED)  # non-deprecated API


# ==========================================================
# Config
# ==========================================================
# dataset (set by phase_prediction/train_phase.py from the config)
DATA_PATH = os.environ["DATA_PATH"]
NPZ_NAME  = os.environ["NPZ_NAME"]

# switches (environment variables, set by train_phase.py)
FRESH_NOISE = bool(int(os.environ.get("FRESH_NOISE", 1)))
FULLRES     = bool(int(os.environ.get("FULLRES", 1)))
L_INC       = float(os.environ.get("L_INC", 2.0))
INC_LAGS    = (1, 4, 16)
PHASE_REL   = bool(int(os.environ.get("PHASE_REL", 1)))
KAPPA_HEAD  = bool(int(os.environ.get("KAPPA_HEAD", 1)))
KAPPA_DETACH = bool(int(os.environ.get("KAPPA_DETACH", 1)))
L_KAPPA     = float(os.environ.get("L_KAPPA", 0.05))
LOG10_KAPPA_RANGE = (-1.0, 3.5)                              # kappa in [0.1, ~3200]
N_SUB       = int(os.environ.get("N_SUB", 0))        # >0: smoke test on first N_SUB realisations
WARMUP_EPOCHS = 5
PLOT_EVERY  = 5

# early stop when the best full-val angMAE improves by < ES_REL (relative) over the last ES_WINDOW epochs
ES_WINDOW     = int(os.environ.get("ES_WINDOW", 25))
ES_REL        = float(os.environ.get("ES_REL", 0.005))
ES_MIN_EPOCHS = int(os.environ.get("ES_MIN_EPOCHS", 60))

TAG = f"fn{int(FRESH_NOISE)}_fr{int(FULLRES)}_inc{L_INC:g}_rel{int(PHASE_REL)}_kap{int(KAPPA_HEAD)}" + (f"_N{N_SUB}" if N_SUB else "")
SAVE_DIR = os.environ.get("OUT_DIR", f"./checkpoints_v3_{TAG}")
os.makedirs(SAVE_DIR, exist_ok=True)

VAL_SPLIT  = 0.10
BATCH_SIZE = 256
EPOCHS     = int(os.environ.get("EPOCHS", 300))  # fresh noise every batch, so long training does not memorise the noise

ADD_NOISE = True

# Broad realisation-level SNR range
SNR_MIN = 10.0
SNR_MAX = 100.0
SNR_SAMPLING = "log_uniform"

# For binned validation diagnostics
SNR_BINS = [
    (10.0, 20.0),
    (20.0, 30.0),
    (30.0, 50.0),
    (50.0, 100.0),
]

LR   = 2e-4
WD   = 1e-4
CLIP = 1.0

KAPPA    = 8.0
L_SMOOTH = 0.0 if L_INC > 0 else 0.10   # replaced by the increment loss when L_INC > 0
L_SPECT  = 0.05
L_SNR    = 0.05

USE_FAST  = True
DS_STRIDE = 4
D_MODEL   = 128
DEPTH     = 4
HEADS     = 4
D_FF      = 512
P_DROP    = 0.1


# ==========================================================
# Helpers
# ==========================================================
def split_realizations(R, val_split=0.15, seed=42):
    rg = np.random.default_rng(seed)
    idx = np.arange(R)
    rg.shuffle(idx)

    n_val = int(round(val_split * R))
    val_r = idx[:n_val]
    trn_r = idx[n_val:]

    return np.sort(trn_r), np.sort(val_r)


def sample_snr_log_uniform(n, snr_min=10.0, snr_max=100.0, seed=0):
    """
    Sample realisation-level SNR over one decade or more:

        log10(SNR_r) ~ Uniform(log10(snr_min), log10(snr_max))
    """
    rg = np.random.default_rng(seed)

    log_lo = math.log10(snr_min)
    log_hi = math.log10(snr_max)

    log_snr = rg.uniform(log_lo, log_hi, size=n)
    snr = 10.0 ** log_snr

    return snr.astype(np.float32)


def add_noise_snr_flat_return_snr(
    X_flat,
    snr_min=10.0,
    snr_max=100.0,
    seed=0,
    sampling="log_uniform",
):
    """
    X_flat: (N, P*L)

    Adds Gaussian noise using one realisation-level SNR per sample.

    Realisation SNR definition:
        SNR_r^2 = ||s_r||^2 / sigma_r^2

    Therefore:
        sigma_r = ||s_r|| / SNR_r
    """
    rg = np.random.default_rng(seed)

    if sampling == "log_uniform":
        snrs = sample_snr_log_uniform(
            X_flat.shape[0],
            snr_min=snr_min,
            snr_max=snr_max,
            seed=seed,
        )
    elif sampling == "uniform":
        snrs = rg.uniform(snr_min, snr_max, size=X_flat.shape[0]).astype(np.float32)
    else:
        raise ValueError(f"Unknown SNR sampling: {sampling}")

    signal_norm = np.sqrt(np.sum(X_flat**2, axis=1)).clip(min=1e-12)
    noise_std = (signal_norm / snrs)[:, None]

    X_noisy = X_flat + rg.normal(0.0, noise_std, size=X_flat.shape)

    return X_noisy.astype(np.float32), snrs.astype(np.float32)


def save_pred_plot(epoch, phi_true, y_pred_unit, out_dir, tag="val0"):
    ang_pred = np.arctan2(y_pred_unit[:, 1], y_pred_unit[:, 0])
    ang_true = phi_true

    ang_pred_u = np.unwrap(ang_pred)
    ang_pred_u = ang_pred_u + 2 * np.pi * np.round((np.unwrap(ang_true)[0] - ang_pred_u[0]) / (2 * np.pi))  # same 2pi branch
    ang_true_u = np.unwrap(ang_true)

    plt.figure(figsize=(10, 4))
    plt.plot(ang_true_u, label="true phi")
    plt.plot(ang_pred_u, label="predicted phi", alpha=0.85)
    plt.legend()
    plt.xlabel("t index")
    plt.ylabel("phi [rad, unwrapped]")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, f"phi_epoch_{epoch:04d}_{tag}.png"), dpi=150)
    plt.close()


def save_snr_scatter(epoch, snr_true, snr_pred, out_dir, tag="val_batch0"):
    snr_true = np.asarray(snr_true)
    snr_pred = np.asarray(snr_pred)

    plt.figure(figsize=(5, 5))
    plt.scatter(snr_true, snr_pred, s=12, alpha=0.6)

    lo = min(snr_true.min(), snr_pred.min(), SNR_MIN)
    hi = max(snr_true.max(), snr_pred.max(), SNR_MAX)

    plt.plot([lo, hi], [lo, hi], "k--", lw=1)

    plt.xscale("log")
    plt.yscale("log")

    plt.xlabel("true realisation SNR")
    plt.ylabel("predicted realisation SNR")
    plt.title(f"SNR prediction, epoch {epoch}")
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, f"snr_epoch_{epoch:04d}_{tag}.png"), dpi=150)
    plt.close()


# ==========================================================
# Load data
# ==========================================================
npz_path = os.path.join(DATA_PATH, NPZ_NAME)
print("Loading data from:", npz_path)

data = np.load(npz_path, allow_pickle=True)

X_B     = data["X_B"]       # (P, R, L)
phase_B = data["phase_B"]   # (R, L)
if N_SUB:
    X_B, phase_B = X_B[:, :N_SUB], phase_B[:N_SUB]

P, R, L = X_B.shape

print("Shapes:")
print("  X_B    :", X_B.shape)
print("  phase_B:", phase_B.shape)

assert phase_B.shape == (R, L)

if USE_FAST:
    assert L % DS_STRIDE == 0, "L must be divisible by DS_STRIDE."

# Center each pulsar time series
X_centered = X_B - X_B.mean(axis=2, keepdims=True)

train_r, val_r = split_realizations(R, VAL_SPLIT, seed=SEED)
print(f"Realisations: total={R}, train={len(train_r)}, val={len(val_r)}")

X_tr = np.transpose(X_centered[:, train_r, :], (1, 0, 2)).astype(np.float32)
X_va = np.transpose(X_centered[:, val_r, :], (1, 0, 2)).astype(np.float32)

X_tr_clean = X_tr.copy()
X_va_clean = X_va.copy()

phi_tr = phase_B[train_r].astype(np.float32)
phi_va = phase_B[val_r].astype(np.float32)
if PHASE_REL:  # phi(t) - phi(0): independent of gamma0
    phi_tr = (phi_tr - phi_tr[:, :1]).astype(np.float32)
    phi_va = (phi_va - phi_va[:, :1]).astype(np.float32)
    print("PHASE_REL=1: target = phi(t) - phi(0)")


# ==========================================================
# Add log-uniform realisation-level SNR noise
# ==========================================================
if ADD_NOISE:
    Rtr, Pn, Ln = X_tr.shape
    Rva, _, _ = X_va.shape

    X_tr_flat = X_tr.reshape(Rtr, Pn * Ln)
    X_va_flat = X_va.reshape(Rva, Pn * Ln)

    X_tr_flat, snr_tr_np = add_noise_snr_flat_return_snr(
        X_tr_flat,
        snr_min=SNR_MIN,
        snr_max=SNR_MAX,
        seed=123,
        sampling=SNR_SAMPLING,
    )

    X_va_flat, snr_va_np = add_noise_snr_flat_return_snr(
        X_va_flat,
        snr_min=SNR_MIN,
        snr_max=SNR_MAX,
        seed=456,
        sampling=SNR_SAMPLING,
    )

    X_tr = X_tr_flat.reshape(Rtr, Pn, Ln)
    X_va = X_va_flat.reshape(Rva, Pn, Ln)

else:
    snr_tr_np = np.ones(X_tr.shape[0], dtype=np.float32)
    snr_va_np = np.ones(X_va.shape[0], dtype=np.float32)

print("Final samples:")
print("  X_tr:", X_tr.shape)
print("  X_va:", X_va.shape)
print(
    f"SNR train range: [{snr_tr_np.min():.3f}, {snr_tr_np.max():.3f}] | "
    f"SNR val range: [{snr_va_np.min():.3f}, {snr_va_np.max():.3f}]"
)


# ==========================================================
# Standardize inputs
# ==========================================================
X_tr_flat_t = torch.from_numpy(
    np.ascontiguousarray(X_tr.reshape(X_tr.shape[0], -1))
).float()

X_va_flat_t = torch.from_numpy(
    np.ascontiguousarray(X_va.reshape(X_va.shape[0], -1))
).float()

mu_x = X_tr_flat_t.mean(dim=0, keepdim=True)
std_x = X_tr_flat_t.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)

X_tr_t = ((X_tr_flat_t - mu_x) / std_x).reshape(X_tr.shape[0], P, L)
X_va_t = ((X_va_flat_t - mu_x) / std_x).reshape(X_va.shape[0], P, L)

# fresh-noise training: clean training signals; noise is added per batch and standardised with mu_x, std_x
X_tr_clean_t = torch.from_numpy(np.ascontiguousarray(X_tr_clean)).float()
mu_x_d, std_x_d = mu_x.to(device), std_x.to(device)
noise_gen = torch.Generator(device=device).manual_seed(SEED)
LOG_SNR_MIN, LOG_SNR_MAX = math.log10(SNR_MIN), math.log10(SNR_MAX)


@torch.no_grad()
def fresh_noise_standardise(x_clean):
    """x_clean (B,P,L) on device -> standardised noisy x, snr (B,1). Same SNR definition as the fixed validation noise."""
    B = x_clean.shape[0]
    u = torch.rand(B, device=x_clean.device, generator=noise_gen)
    snr = 10.0 ** (LOG_SNR_MIN + u * (LOG_SNR_MAX - LOG_SNR_MIN))
    sigma = x_clean.flatten(1).norm(dim=1).clamp_min(1e-30) / snr
    x = x_clean + torch.randn(x_clean.shape, device=x_clean.device, generator=noise_gen) * sigma[:, None, None]
    x = ((x.flatten(1) - mu_x_d) / std_x_d).reshape(B, P, L)
    return x, snr[:, None]

PHI_tr = torch.from_numpy(np.ascontiguousarray(phi_tr)).float()
PHI_va = torch.from_numpy(np.ascontiguousarray(phi_va)).float()

Y_tr = torch.stack([torch.cos(PHI_tr), torch.sin(PHI_tr)], dim=-1)
Y_va = torch.stack([torch.cos(PHI_va), torch.sin(PHI_va)], dim=-1)

snr_tr = torch.from_numpy(snr_tr_np.astype(np.float32))
snr_va = torch.from_numpy(snr_va_np.astype(np.float32))


# ==========================================================
# Save validation data
# ==========================================================
save_dict = {
    "X_va_t": X_va_t.cpu(),
    "X_va_clean": torch.from_numpy(X_va_clean).float(),
    "X_va_noisy": torch.from_numpy(X_va).float(),
    "PHI_va": PHI_va.cpu(),
    "Y_va": Y_va.cpu(),
    "snr_va": snr_va.cpu(),
    "mu_x": mu_x.cpu(),
    "std_x": std_x.cpu(),
    "P": P,
    "L": L,
    "SNR_MIN": SNR_MIN,
    "SNR_MAX": SNR_MAX,
    "SNR_SAMPLING": SNR_SAMPLING,
}

VAL_SAVE_PATH = os.path.join(SAVE_DIR, "val_phase_snr_data_10_100.pt")
torch.save(save_dict, VAL_SAVE_PATH)

print(f"[OK] Saved validation phase+SNR data to: {VAL_SAVE_PATH}")


# ==========================================================
# Dataset
# ==========================================================
class RealisationDataset(Dataset):
    def __init__(self, X_rpl, Y_phase, PHI_phase, snr):
        self.X = X_rpl
        self.Y = Y_phase
        self.PHI = PHI_phase
        self.snr = snr

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.Y[i], self.PHI[i], self.snr[i:i+1]


pin = device.type == "cuda"
gen = torch.Generator().manual_seed(SEED)

train_loader = DataLoader(
    RealisationDataset(X_tr_clean_t if FRESH_NOISE else X_tr_t, Y_tr, PHI_tr, snr_tr),
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=pin,
    generator=gen,
    num_workers=0,
)

val_loader = DataLoader(
    RealisationDataset(X_va_t, Y_va, PHI_va, snr_va),
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=pin,
    num_workers=0,
)

print("Train batches:", len(train_loader), "| Val batches:", len(val_loader))


# ==========================================================
# Model
# ==========================================================
class SinusoidalPE(nn.Module):
    def __init__(self, seq_len, d_model):
        super().__init__()

        pe = torch.zeros(seq_len, d_model)
        pos = torch.arange(seq_len).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


def _normalize_unit(y, eps=1e-7):
    return y / torch.clamp(torch.linalg.norm(y, dim=-1, keepdim=True), min=eps)


class PhaseTransformerRealisation(nn.Module):
    def __init__(self, P, L, d_model=128, depth=4, heads=4, d_ff=512, p_drop=0.1):
        super().__init__()

        self.in_proj = nn.Linear(P, d_model)
        self.pe = SinusoidalPE(L, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_ff,
            dropout=p_drop,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)

        self.phase_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

        self.snr_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(-1)

        x = x.permute(0, 2, 1).contiguous()  # (B,L,P)

        z = self.in_proj(x)
        z = self.pe(z)
        z = self.encoder(z)

        y_phase = self.phase_head(z)

        z_pool = z.mean(dim=1)
        snr_log10_pred = self.snr_head(z_pool).squeeze(-1)

        return y_phase, snr_log10_pred


class PhaseTransformerRealisationFast(nn.Module):
    def __init__(
        self,
        P,
        L,
        d_model=128,
        depth=4,
        heads=4,
        d_ff=512,
        p_drop=0.1,
        ds_stride=4,
        fullres=False,
        kappa_head=False,
    ):
        super().__init__()
        self.fullres = fullres

        assert L % ds_stride == 0

        self.P = P
        self.L = L
        self.S = ds_stride
        self.Ls = L // ds_stride

        self.in_proj = nn.Linear(P, d_model)

        self.ds_conv = nn.Sequential(
            nn.Conv1d(
                d_model,
                d_model,
                kernel_size=7,
                stride=ds_stride,
                padding=3,
                bias=False,
            ),
            nn.GELU(),
            nn.Conv1d(
                d_model,
                d_model,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GELU(),
        )

        self.post_ds_norm = nn.LayerNorm(d_model)
        self.pe = SinusoidalPE(self.Ls, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_ff,
            dropout=p_drop,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)

        self.phase_head_lowrate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

        self.upsampler = nn.Upsample(size=L, mode="linear", align_corners=False)

        if fullres:  # full-rate skip from the input features
            self.skip = nn.Sequential(
                nn.Conv1d(d_model, d_model, 5, padding=2), nn.GELU(),
                nn.Conv1d(d_model, d_model, 5, padding=2), nn.GELU(),
            )
            self.fuse_norm = nn.LayerNorm(d_model)

        self.snr_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        self.has_kappa = kappa_head
        if kappa_head:
            self.kappa_head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))

    def forward(self, x, return_kappa=False):
        if x.dim() == 4:
            x = x.squeeze(-1)

        x = x.permute(0, 2, 1).contiguous()  # (B,L,P)

        z0 = self.in_proj(x)          # keep full-rate features
        z = z0.transpose(1, 2)
        z = self.ds_conv(z)
        z = z.transpose(1, 2)

        z = self.post_ds_norm(z)
        z = self.pe(z)
        z = self.encoder(z)

        if self.fullres:  # predict cos/sin at every step
            h = z.repeat_interleave(self.S, dim=1) + self.skip(z0.transpose(1, 2)).transpose(1, 2)
            y_phase = self.phase_head_lowrate(self.fuse_norm(h))
        else:
            y_low = self.phase_head_lowrate(z)
            y_phase = self.upsampler(y_low.transpose(1, 2)).transpose(1, 2)

        z_pool = z.mean(dim=1)
        snr_log10_pred = self.snr_head(z_pool).squeeze(-1)

        if return_kappa:  # log10(kappa), soft-bounded to LOG10_KAPPA_RANGE
            zk = z_pool.detach() if KAPPA_DETACH else z_pool
            lo, hi = LOG10_KAPPA_RANGE
            log10_kappa = lo + (hi - lo) * torch.sigmoid(self.kappa_head(zk).squeeze(-1))
            return y_phase, snr_log10_pred, log10_kappa
        return y_phase, snr_log10_pred


model = (
    PhaseTransformerRealisationFast(
        P,
        L,
        d_model=D_MODEL,
        depth=DEPTH,
        heads=HEADS,
        d_ff=D_FF,
        p_drop=P_DROP,
        ds_stride=DS_STRIDE,
        fullres=FULLRES,
        kappa_head=KAPPA_HEAD,
    )
    if USE_FAST
    else PhaseTransformerRealisation(
        P,
        L,
        d_model=D_MODEL,
        depth=DEPTH,
        heads=HEADS,
        d_ff=D_FF,
        p_drop=P_DROP,
    )
).to(device)

print("Model params: %.3fM" % (sum(p.numel() for p in model.parameters()) / 1e6))


# ==========================================================
# Losses and metrics
# ==========================================================
def von_mises_nll(y_pred, y_true, kappa=KAPPA):
    yp = _normalize_unit(y_pred)
    yt = _normalize_unit(y_true)
    cosd = torch.sum(yp * yt, dim=-1)
    return torch.mean(-kappa * cosd)


def circular_smoothness_loss(y):
    y = _normalize_unit(y)

    a = torch.atan2(y[..., 1], y[..., 0])
    d = a[:, 1:] - a[:, :-1]
    d = (d + math.pi) % (2 * math.pi) - math.pi

    return torch.mean(d**2)


def spectral_unit_loss(y_pred, y_true):
    yp = _normalize_unit(y_pred)
    yt = _normalize_unit(y_true)

    zp = torch.complex(yp[..., 0], yp[..., 1])
    zt = torch.complex(yt[..., 0], yt[..., 1])

    with torch.autocast(device_type=amp_device_type, enabled=False):
        Pp = torch.fft.fft(zp, dim=-1)
        Pt = torch.fft.fft(zt, dim=-1)

        Pm = Pp.abs()
        Tm = Pt.abs()

        Pm = Pm / (Pm.norm(dim=-1, keepdim=True) + 1e-8)
        Tm = Tm / (Tm.norm(dim=-1, keepdim=True) + 1e-8)

        return F.mse_loss(Pm, Tm)


def increment_loss(y_pred, y_true, lags=INC_LAGS):
    """mean over lags k of 1 - cos(dphi_pred(k) - dphi_true(k)); local, no accumulation."""
    with torch.autocast(device_type=amp_device_type, enabled=False):
        yp = _normalize_unit(y_pred.float())
        yt = _normalize_unit(y_true.float())
        zp = torch.complex(yp[..., 0], yp[..., 1])
        zt = torch.complex(yt[..., 0], yt[..., 1])
        tot = 0.0
        for k in lags:
            dp = zp[:, k:] * zp[:, :-k].conj()
            dt = zt[:, k:] * zt[:, :-k].conj()
            tot = tot + (1.0 - (dp * dt.conj()).real).mean()
        return tot / len(lags)


def total_loss(y_pred, y_true, snr_log10_pred=None, snr_true=None):
    lv = von_mises_nll(y_pred, y_true)
    ls = circular_smoothness_loss(y_pred)
    lp = spectral_unit_loss(y_pred, y_true)

    li = increment_loss(y_pred, y_true) if L_INC > 0 else torch.zeros((), device=y_pred.device)
    phase_loss = lv + L_SMOOTH * ls + L_SPECT * lp + L_INC * li

    if (snr_log10_pred is not None) and (snr_true is not None):
        snr_true_log10 = torch.log10(torch.clamp(snr_true.squeeze(-1), min=1e-3))
        snr_loss = F.mse_loss(snr_log10_pred, snr_true_log10)
    else:
        snr_loss = torch.zeros((), device=y_pred.device)

    total = phase_loss + L_SNR * snr_loss

    return total, dict(
        total=total.item(),
        phase=phase_loss.item(),
        snr=snr_loss.item(),
        von_mises=lv.item(),
        smooth=ls.item(),
        spectral=lp.item(),
        inc=li.item(),
    )


def kappa_nll(log10_kappa, y_pred, y_true):
    """mean_t von Mises NLL with one kappa per sample; phase error detached (kappa learns reliability only)."""
    with torch.autocast(device_type=amp_device_type, enabled=False):
        k = torch.pow(10.0, log10_kappa.float())
        c = (_normalize_unit(y_pred.detach().float()) * _normalize_unit(y_true.float())).sum(-1).mean(1)  # <cos dphi>_t
        return (-k * c + torch.log(torch.special.i0e(k)) + k).mean()


@torch.no_grad()
def kappa_mean_cos(log10_kappa):
    """A(kappa) = I1/I0 = E[cos dphi] under von Mises(kappa)."""
    k = torch.pow(10.0, log10_kappa.float())
    return torch.special.i1e(k) / torch.special.i0e(k)


@torch.no_grad()
def angular_mae_deg_per_sample(y_pred, y_true):
    yp = _normalize_unit(y_pred)
    yt = _normalize_unit(y_true)

    ap = torch.atan2(yp[..., 1], yp[..., 0])
    at = torch.atan2(yt[..., 1], yt[..., 0])

    d = (ap - at + math.pi) % (2 * math.pi) - math.pi

    return d.abs().mean(dim=1).mul(180.0 / math.pi)


@torch.no_grad()
def angular_mae_deg(y_pred, y_true):
    return angular_mae_deg_per_sample(y_pred, y_true).mean().item()


@torch.no_grad()
def snr_mae_metrics(snr_log10_pred, snr_true):
    snr_pred = torch.pow(10.0, snr_log10_pred)
    snr_true = snr_true.squeeze(-1)

    mae = torch.mean(torch.abs(snr_pred - snr_true)).item()
    rmse = torch.sqrt(torch.mean((snr_pred - snr_true) ** 2)).item()

    return mae, rmse


# ==========================================================
# Optimizer
# ==========================================================
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
def _lr_lambda(ep):  # linear warmup, then cosine to 0
    if ep < WARMUP_EPOCHS:
        return (ep + 1) / WARMUP_EPOCHS
    return 0.5 * (1 + math.cos(math.pi * (ep - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)))


sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)


# ==========================================================
# Output files
# ==========================================================
best_path = os.path.join(SAVE_DIR, "best_fast.pt" if USE_FAST else "best_slow.pt")
last_path = os.path.join(SAVE_DIR, "last_fast.pt" if USE_FAST else "last_slow.pt")

csv_path = os.path.join(SAVE_DIR, "loss_log.csv")
png_path = os.path.join(SAVE_DIR, "loss_curves.png")
component_png_path = os.path.join(SAVE_DIR, "loss_components.png")
bin_csv_path = os.path.join(SAVE_DIR, "validation_snr_bins.csv")

PLOT_DIR = os.path.join(SAVE_DIR, "epoch_phase_plots")
SNR_PLOT_DIR = os.path.join(SAVE_DIR, "epoch_snr_plots")

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(SNR_PLOT_DIR, exist_ok=True)

if not os.path.exists(csv_path):
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "epoch",
            "train_total", "train_phase", "train_snr",
            "train_vm", "train_sm", "train_sp",
            "val_total", "val_phase", "val_snr",
            "val_vm", "val_sm", "val_sp",
            "val_angMAE_deg",
            "val_snr_MAE", "val_snr_RMSE",
            "lr", "epoch_time_s",
            "train_kappa_nll", "val_kappa_nll",
        ])


epochs_hist = []
train_hist = []
val_hist = []
best_val = float("inf")
best_hist = []   # running best per epoch


def save_loss_plot():
    if len(epochs_hist) == 0:
        return

    plt.figure(figsize=(6, 4))
    plt.plot(epochs_hist, train_hist, label="train", marker="o")
    plt.plot(epochs_hist, val_hist, label="val", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Total loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()


def save_component_loss_plot():
    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)

    if len(df) == 0:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(df["epoch"], df["train_total"], label="train")
    axes[0].plot(df["epoch"], df["val_total"], label="val")
    axes[0].set_title("Total loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["epoch"], df["train_phase"], label="train")
    axes[1].plot(df["epoch"], df["val_phase"], label="val")
    axes[1].set_title("Phase loss")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)

    axes[2].plot(df["epoch"], df["train_snr"], label="train")
    axes[2].plot(df["epoch"], df["val_snr"], label="val")
    axes[2].set_title("SNR loss")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.legend()

    plt.tight_layout()
    plt.savefig(component_png_path, dpi=150)
    plt.close()


def run_epoch(loader, train=True):
    model.train(train)

    n = 0

    logs = {
        "total": 0.0,
        "phase": 0.0,
        "snr": 0.0,
        "von_mises": 0.0,
        "smooth": 0.0,
        "spectral": 0.0,
        "kappa": 0.0,
    }

    for xb, yb, phib, snb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        snb = snb.to(device)

        if train and FRESH_NOISE:
            xb, snb = fresh_noise_standardise(xb)

        if train:
            opt.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=amp_device_type,
            dtype=torch.float16,
            enabled=AMP_ENABLED,
        ):
            if KAPPA_HEAD:
                y_pred, snr_log10_pred, log10_k = model(xb, return_kappa=True)
            else:
                y_pred, snr_log10_pred = model(xb)
            loss, parts = total_loss(y_pred, yb, snr_log10_pred, snb)
            if KAPPA_HEAD:
                lk = kappa_nll(log10_k, y_pred, yb)
                loss = loss + L_KAPPA * lk
                parts["kappa"] = lk.item()
                parts["total"] = loss.item()
            else:
                parts["kappa"] = 0.0

        if train:
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                opt.step()

        bs = xb.size(0)
        n += bs

        for k in logs:
            logs[k] += parts[k] * bs

    for k in logs:
        logs[k] /= max(1, n)

    return logs["total"], logs


# ==========================================================
# Validation collection and binned diagnostics
# ==========================================================
@torch.no_grad()
def collect_validation_predictions():
    model.eval()

    all_phase_err = []
    all_snr_true = []
    all_snr_pred = []

    example = None

    for xb, yb, phib, snb in val_loader:
        xb = xb.to(device)
        yb = yb.to(device)
        snb_dev = snb.to(device)

        y_pred, snr_log10_pred = model(xb)

        phase_err = angular_mae_deg_per_sample(y_pred, yb)
        snr_pred = torch.pow(10.0, snr_log10_pred)

        all_phase_err.append(phase_err.cpu())
        all_snr_true.append(snb.squeeze(-1).cpu())
        all_snr_pred.append(snr_pred.cpu())

        if example is None:
            yp0 = _normalize_unit(y_pred[0]).detach().cpu().numpy()
            example = (
                xb[0].detach().cpu().numpy(),
                phib[0].detach().cpu().numpy(),
                yp0,
                snb[0].item(),
                snr_pred[0].item(),
            )

    phase_err = torch.cat(all_phase_err).numpy()
    snr_true = torch.cat(all_snr_true).numpy()
    snr_pred = torch.cat(all_snr_pred).numpy()

    return phase_err, snr_true, snr_pred, example


def compute_binned_metrics(phase_err, snr_true, snr_pred, bins=SNR_BINS):
    rows = []

    for lo, hi in bins:
        mask = (snr_true >= lo) & (snr_true < hi)

        if not np.any(mask):
            rows.append({
                "snr_lo": lo,
                "snr_hi": hi,
                "n": 0,
                "phase_mae_deg": np.nan,
                "snr_mae": np.nan,
                "snr_rmse": np.nan,
                "snr_bias": np.nan,
            })
            continue

        err_snr = snr_pred[mask] - snr_true[mask]

        rows.append({
            "snr_lo": lo,
            "snr_hi": hi,
            "n": int(mask.sum()),
            "phase_mae_deg": float(np.mean(phase_err[mask])),
            "snr_mae": float(np.mean(np.abs(err_snr))),
            "snr_rmse": float(np.sqrt(np.mean(err_snr**2))),
            "snr_bias": float(np.mean(err_snr)),
        })

    return rows


def save_binned_metrics_csv(rows, path):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[OK] Saved binned validation metrics: {path}")
    print(df)


def save_binned_metrics_plot(rows, save_path):
    df = pd.DataFrame(rows)
    df = df[df["n"] > 0].copy()

    if len(df) == 0:
        return

    labels = [f"{r.snr_lo:.0f}-{r.snr_hi:.0f}" for _, r in df.iterrows()]
    x = np.arange(len(labels))

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))

    ax1.plot(x, df["phase_mae_deg"], marker="o", label="phase MAE [deg]")
    ax1.set_ylabel("phase MAE [deg]")
    ax1.set_xlabel("true SNR bin")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, df["snr_mae"], marker="s", linestyle="--", label="SNR MAE")
    ax2.set_ylabel("SNR MAE")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.title("Validation performance by realisation-SNR bin")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()

    print(f"[OK] Saved binned metrics plot: {save_path}")


# ==========================================================
# Four-panel paper-style validation plot
# ==========================================================
@torch.no_grad()
def make_phase_snr_summary_plot(save_name="phase_alignment_snr_10_100_loguniform.png"):
    phase_err, snr_true, snr_pred, example = collect_validation_predictions()

    x_ex_std, phi_true, y_pred_unit, snr_t_ex, snr_p_ex = example

    phi_pred = np.arctan2(y_pred_unit[:, 1], y_pred_unit[:, 0])

    phi_true_u = np.unwrap(phi_true)
    phi_pred_u = np.unwrap(phi_pred)
    phi_pred_u = phi_pred_u + 2 * np.pi * np.round((phi_true_u[0] - phi_pred_u[0]) / (2 * np.pi))  # same 2pi branch

    dphi_wrapped = (phi_pred - phi_true + np.pi) % (2 * np.pi) - np.pi
    dphi_ex_deg = np.mean(np.abs(dphi_wrapped)) * 180.0 / np.pi

    # use first validation realisation and first pulsar for clean/noisy signal panel
    x_clean_ex = X_va_clean[0, 0]
    x_noisy_ex = X_va[0, 0]

    t = np.linspace(0, 12, L)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))

    # 1. Phase-error histogram
    ax = axes[0]
    ax.hist(phase_err, bins=50, density=True, alpha=0.65)
    ax.axvline(
        np.mean(phase_err),
        color="r",
        ls="--",
        lw=1,
        label=rf"mean = {np.mean(phase_err):.2f}$^\circ$",
    )
    ax.axvline(
        np.median(phase_err),
        color="k",
        ls=":",
        lw=1,
        label=rf"median = {np.median(phase_err):.2f}$^\circ$",
    )
    ax.set_title("Phase alignment over validation set")
    ax.set_xlabel(r"$\langle|\Delta\phi|\rangle$ [deg]")
    ax.set_ylabel("PDF")
    ax.legend(fontsize=8)

    # 2. SNR prediction
    ax = axes[1]
    ax.scatter(snr_true, snr_pred, s=4, alpha=0.18, label="predicted SNR")
    ax.plot([SNR_MIN, SNR_MAX], [SNR_MIN, SNR_MAX], "k--", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("SNR prediction")
    ax.set_xlabel("true SNR")
    ax.set_ylabel("predicted SNR")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    # 3. Clean vs noisy signal
    ax = axes[2]
    ax.plot(t, x_clean_ex, lw=1.2, alpha=0.7, label="clean signal")
    ax.scatter(t, x_noisy_ex, s=5, alpha=0.45, label="noisy signal")
    ax.set_title("Clean vs noisy signal")
    ax.set_xlabel("time [yr]")
    ax.set_ylabel("signal")
    ax.legend(fontsize=8)

    # 4. Phase recovery
    ax = axes[3]
    ax.plot(t, phi_true_u, lw=1.5, label=r"true $\phi(t)$")
    ax.plot(t, phi_pred_u, lw=1.5, alpha=0.85, label=r"predicted $\phi(t)$")
    ax.set_title(
        rf"$\Delta\phi={dphi_ex_deg:.2f}^\circ$, "
        rf"SNR={snr_t_ex:.1f}$\rightarrow${snr_p_ex:.1f}"
    )
    ax.set_xlabel("time [yr]")
    ax.set_ylabel(r"$\phi(t)$")
    ax.legend(fontsize=8)

    plt.tight_layout()

    out_path = os.path.join(SAVE_DIR, save_name)
    plt.savefig(out_path, dpi=220)
    plt.close()

    print(f"[OK] Saved summary plot: {out_path}")


# ==========================================================
# Training loop
# ==========================================================
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()

    tr, trp = run_epoch(train_loader, train=True)
    va, vap = run_epoch(val_loader, train=False)

    sched.step()
    lr = sched.get_last_lr()[0]

    with torch.no_grad():
        xb, yb, phib, snb = next(iter(val_loader))

        xb = xb.to(device)
        yb = yb.to(device)
        snb = snb.to(device)

        y_pred, snr_log10_pred = model(xb)

        ang_mae = angular_mae_deg(y_pred, yb)
        snr_mae, snr_rmse = snr_mae_metrics(snr_log10_pred, snb)

        y0 = _normalize_unit(y_pred[0]).detach().cpu().numpy()
        phi0 = phib[0].numpy()

        if epoch == 1 or epoch % PLOT_EVERY == 0:
            save_pred_plot(epoch, phi0, y0, PLOT_DIR, tag="val0")

        snr_pred_np = torch.pow(10.0, snr_log10_pred).detach().cpu().numpy()
        snr_true_np = snb.squeeze(-1).detach().cpu().numpy()

        if epoch == 1 or epoch % PLOT_EVERY == 0:
            save_snr_scatter(epoch, snr_true_np, snr_pred_np, SNR_PLOT_DIR, tag="val_batch0")

    # metrics on the full validation set
    _pe, _st, _sp, _ = collect_validation_predictions()
    ang_mae = float(np.mean(_pe))
    ang_med = float(np.median(_pe))
    snr_mae = float(np.mean(np.abs(_sp - _st)))
    snr_rmse = float(np.sqrt(np.mean((_sp - _st) ** 2)))

    dt = time.time() - t0

    print(
        f"[{epoch:03d}/{EPOCHS:03d}] "
        f"train {tr:.6f} | val {va:.6f} | "
        f"angMAE {ang_mae:.3f} (med {ang_med:.3f}) deg | "
        f"SNR_MAE {snr_mae:.3f} | SNR_RMSE {snr_rmse:.3f} | "
        f"lr {lr:.3e} | {dt:.1f}s"
        + (f" | kNLL {vap['kappa']:.3f}" if KAPPA_HEAD else "")
    )

    epochs_hist.append(epoch)
    train_hist.append(tr)
    val_hist.append(va)

    save_loss_plot()

    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            epoch,
            trp["total"], trp["phase"], trp["snr"],
            trp["von_mises"], trp["smooth"], trp["spectral"],
            vap["total"], vap["phase"], vap["snr"],
            vap["von_mises"], vap["smooth"], vap["spectral"],
            ang_mae,
            snr_mae,
            snr_rmse,
            lr,
            dt,
            trp["kappa"], vap["kappa"],
        ])

    save_component_loss_plot()

    ckpt = {
        "epoch": epoch,
        "best_val": best_val,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": sched.state_dict(),
        "mu_x": mu_x.cpu(),
        "std_x": std_x.cpu(),
        "P": P,
        "L": L,
        "USE_FAST": USE_FAST,
        "DS_STRIDE": DS_STRIDE,
        "D_MODEL": D_MODEL,
        "DEPTH": DEPTH,
        "HEADS": HEADS,
        "D_FF": D_FF,
        "P_DROP": P_DROP,
        "ADD_NOISE": ADD_NOISE,
        "SNR_MIN": SNR_MIN,
        "SNR_MAX": SNR_MAX,
        "SNR_SAMPLING": SNR_SAMPLING,
        "L_SNR": L_SNR,
        "predicts_snr": True,
        "snr_target": "realisation_log10_snr",
        "PHASE_REL": PHASE_REL,          # target = phi(t) - phi(0)
        "KAPPA_HEAD": KAPPA_HEAD,        # model(x, return_kappa=True) -> log10 kappa
        "LOG10_KAPPA_RANGE": LOG10_KAPPA_RANGE,
    }

    if ang_mae < best_val:  # select on the full-validation phase MAE (best_val in degrees)
        best_val = ang_mae
        ckpt["best_val"] = best_val
        torch.save(ckpt, best_path)

    ckpt["best_val"] = best_val
    torch.save(ckpt, last_path)

    # convergence check on the running best
    best_hist.append(best_val)
    if epoch >= ES_MIN_EPOCHS and len(best_hist) > ES_WINDOW:
        ref = best_hist[-ES_WINDOW - 1]
        rel_gain = (ref - best_val) / ref
        if rel_gain < ES_REL:
            print(f"converged at epoch {epoch}: best angMAE {ref:.3f} -> {best_val:.3f} deg over the last "
                  f"{ES_WINDOW} epochs (rel. gain {rel_gain:.4f} < {ES_REL}); stopping.")
            break


print("Training complete. Best full-val angMAE %.3f deg" % best_val)
print("Best checkpoint:", best_path)
print("Last checkpoint:", last_path)
print("Loss curve PNG:", png_path)
print("Loss components PNG:", component_png_path)
print("Per-epoch phase plots:", PLOT_DIR)
print("Per-epoch SNR plots:", SNR_PLOT_DIR)


# ==========================================================
# Final validation summary
# ==========================================================
@torch.no_grad()
def final_validation_summary():
    phase_err, snr_true, snr_pred, _ = collect_validation_predictions()

    snr_mae = np.mean(np.abs(snr_pred - snr_true))
    snr_rmse = np.sqrt(np.mean((snr_pred - snr_true) ** 2))

    print("\nFinal validation summary")
    print("------------------------")
    print(f"Phase MAE [deg] : {np.mean(phase_err):.4f}")
    print(f"SNR MAE         : {snr_mae:.4f}")
    print(f"SNR RMSE        : {snr_rmse:.4f}")

    rows = compute_binned_metrics(phase_err, snr_true, snr_pred, SNR_BINS)

    save_binned_metrics_csv(rows, bin_csv_path)
    save_binned_metrics_plot(
        rows,
        os.path.join(SAVE_DIR, "validation_snr_bin_metrics.png"),
    )

    plt.figure(figsize=(5, 5))
    plt.scatter(snr_true, snr_pred, s=8, alpha=0.30)
    plt.plot([SNR_MIN, SNR_MAX], [SNR_MIN, SNR_MAX], "k--", lw=1)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("true realisation SNR")
    plt.ylabel("predicted realisation SNR")
    plt.title("Final validation SNR prediction")
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "final_snr_scatter_10_100.png"), dpi=180)
    plt.close()


# evaluate the best checkpoint
model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model_state_dict"])
print("Loaded best checkpoint:", best_path)

final_validation_summary()
make_phase_snr_summary_plot()



# per-realisation phase errors of the best checkpoint on the validation set
with torch.no_grad():
    model.eval()
    _err_full = []
    for xb, yb, phib, snb in val_loader:
        y_pred, _ = model(xb.to(device))
        yp = _normalize_unit(y_pred.float())
        d = torch.atan2(yp[..., 1], yp[..., 0]) - phib.to(device)
        d = (d + math.pi) % (2 * math.pi) - math.pi
        _err_full.append((d.abs() * 180.0 / math.pi).cpu())
    phase_err_deg = torch.cat(_err_full).numpy()                 # (Nval, L)

phase_mae_per_sample, snr_true_all, snr_pred_all, _ = collect_validation_predictions()
mean_phase = float(np.mean(phase_mae_per_sample))
median_phase = float(np.median(phase_mae_per_sample))

# kappa calibration: predicted A(kappa) = E[cos dphi] vs observed <cos dphi>_t, in kappa-quantile bins
_kappa_out = {}
if KAPPA_HEAD:
    with torch.no_grad():
        model.eval()
        _lk, _mc = [], []
        for xb, yb, phib, snb in val_loader:
            y_pred, _, lk = model(xb.to(device), return_kappa=True)
            _lk.append(lk.float().cpu())
            _mc.append((_normalize_unit(y_pred.float()) * _normalize_unit(yb.to(device).float())).sum(-1).mean(1).cpu())
        LK, MC = torch.cat(_lk), torch.cat(_mc)
    A_pred = kappa_mean_cos(LK).numpy(); LK, MC = LK.numpy(), MC.numpy()
    _kappa_out = dict(log10_kappa=LK, mean_cos_obs=MC)
    rows = []
    qs = np.quantile(LK, np.linspace(0, 1, 11))
    print("\nkappa calibration (deciles of predicted kappa): kappa_med | A_pred | <cos dphi>_obs | phase MAE")
    for a, b in zip(qs[:-1], qs[1:]):
        m = (LK >= a) & (LK <= b)
        rows.append(dict(kappa_lo=10 ** a, kappa_hi=10 ** b, n=int(m.sum()), A_pred=float(A_pred[m].mean()),
                         cos_obs=float(MC[m].mean()), phase_mae_deg=float(phase_mae_per_sample[m].mean())))
        print(f"  {10 ** np.median(LK[m]):9.2f} | {A_pred[m].mean():.3f} | {MC[m].mean():.3f} | {phase_mae_per_sample[m].mean():6.2f}")
    pd.DataFrame(rows).to_csv(os.path.join(SAVE_DIR, "kappa_calibration.csv"), index=False)
    rho = pd.Series(LK).corr(pd.Series(phase_mae_per_sample), method="spearman")
    print(f"Spearman(log kappa, phase MAE) = {rho:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].plot([r["A_pred"] for r in rows], [r["cos_obs"] for r in rows], "o-")
    ax[0].set(xlabel=r"predicted $A(\kappa)=E[\cos\Delta\phi]$", ylabel=r"observed $\langle\cos\Delta\phi\rangle$",
              title="kappa calibration (deciles)")
    ax[1].hexbin(LK, phase_mae_per_sample, gridsize=60, bins="log", yscale="log")
    ax[1].set(xlabel=r"$\log_{10}\kappa$", ylabel="phase MAE [deg]", title=f"Spearman {rho:.2f}")
    plt.tight_layout(); plt.savefig(os.path.join(SAVE_DIR, "kappa_calibration.png"), dpi=150); plt.close()

OUT_NPZ = os.path.join(SAVE_DIR, "phase_histogram_data.npz")
np.savez(
    OUT_NPZ,
    phase_mae_per_sample=phase_mae_per_sample,   # (Nval,)
    phase_err_full=phase_err_deg,                # (Nval, L)
    snr_true=snr_true_all,                       # (Nval,)
    snr_pred=snr_pred_all,                       # (Nval,)
    mean_phase=mean_phase,
    median_phase=median_phase,
    **_kappa_out,                                # log10_kappa, mean_cos_obs (Nval,)
)
print("Saved histogram NPZ:")
print(OUT_NPZ)

# extra figure: phase-error histogram per SNR bin (log x)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
_bins = np.logspace(np.log10(max(phase_mae_per_sample.min(), 0.05)), np.log10(180), 50)
for lo, hi in SNR_BINS:
    m = (snr_true_all >= lo) & (snr_true_all < hi)
    if m.any():
        ax.hist(phase_mae_per_sample[m], bins=_bins, histtype="step", lw=1.5, density=True,
                label=f"SNR {lo:.0f}-{hi:.0f}: mean {phase_mae_per_sample[m].mean():.1f}$^\\circ$, "
                      f"med {np.median(phase_mae_per_sample[m]):.1f}$^\\circ$")
ax.set_xscale("log")
ax.set_xlabel(r"$\langle|\Delta\phi|\rangle$ [deg]")
ax.set_ylabel("PDF")
ax.set_title("Phase error by SNR bin (best checkpoint)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "phase_hist_by_snr_bin.png"), dpi=180)
plt.close()
print("[OK] Saved per-bin histogram:", os.path.join(SAVE_DIR, "phase_hist_by_snr_bin.png"))
