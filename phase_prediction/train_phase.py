#!/usr/bin/env python
"""
Train the phase network (PV2 or PV1) from a config file.

  python phase_prediction/train_phase.py --config phase_prediction/configs/pv2.yaml
  python phase_prediction/train_phase.py --config phase_prediction/configs/pv1.yaml --data data/DV1.npz --out runs/PV1

The trained network (OUT/best_fast.pt) is the phase_ckpt used by training/train_flow.py --phase pred.
"""
import os
import sys
import runpy
import argparse
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", required=True)
ap.add_argument("--data", help="dataset .npz (overrides the config)")
ap.add_argument("--out", help="output directory (default runs/<config name>)")
ap.add_argument("--epochs", type=int)
ap.add_argument("--n-sub", type=int, default=0, help="quick test on the first N realisations")
a = ap.parse_args()
with open(a.config) as f:
    cfg = yaml.safe_load(f)

data = a.data or cfg["data"]
data = data if os.path.isabs(data) else os.path.join(REPO, data)
out = os.path.abspath(a.out or os.path.join(REPO, "runs", os.path.splitext(os.path.basename(a.config))[0]))
os.makedirs(out, exist_ok=True)
env = dict(DATA_PATH=os.path.dirname(os.path.abspath(data)) + os.sep, NPZ_NAME=os.path.basename(data), OUT_DIR=out,
           FRESH_NOISE=int(cfg.get("fresh_noise", 1)), FULLRES=int(cfg.get("fullres", 1)), L_INC=cfg.get("l_inc", 0),
           PHASE_REL=int(cfg["phase_rel"]), KAPPA_HEAD=int(cfg["kappa_head"]),
           EPOCHS=a.epochs or cfg.get("epochs", 300), N_SUB=a.n_sub)
os.environ.update({k: str(v) for k, v in env.items()})
print("phase network:", {k: v for k, v in env.items()})
os.chdir(out)
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase_trainer.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
