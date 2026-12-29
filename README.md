# PIPE-GWs-PTA

[![arXiv](https://img.shields.io/badge/arXiv-2607.03904-b31b1b.svg)](https://arxiv.org/abs/2607.03904)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22972337.svg)](https://doi.org/10.5281/zenodo.22972337)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code for "Physics-Informed Transformer Encodings and Simulation-Based Inference for Parameter Estimation of
Eccentric Binary Black Holes in Pulsar Timing Arrays" ([arXiv:2607.03904](https://arxiv.org/abs/2607.03904)):
simulation of PTA residuals with GWecc.jl, phase-prediction networks, discrete and continuous normalizing-flow
posterior estimators, PTMCMC reference posteriors and evaluation. The paper map below gives the config and command
for each dataset, trained model and evaluation result in the paper.

## Highlights

- **Physics-informed phase encoding.** A Transformer phase network predicts the gravitational-wave phase φ(t)
  directly from the multi-pulsar residuals (median error 4.6°). Conditioning the posterior networks on it raises
  the mean log posterior density at the true parameters by 2.2 (discrete flow) and 1.5 (continuous flow).
- **Fast amortized neural posterior inference.** Once trained, the networks draw 10⁴ posterior samples in a few milliseconds on one
  GPU; the PTMCMC reference for a single realisation takes about 290 core-hours.
- **Checked against Bayesian inference.** For an 8-parameter eccentric-binary signal, the phase-conditioned
  posterior (blue) is narrower than the baseline without phase (orange) and closer to the PTMCMC posterior (dark)
  for most parameters.

<p align="center"><img src="docs/fig6_dnf_vs_ptmcmc.png" width="620" alt="DNF posteriors with and without predicted phase compared with PTMCMC"></p>

## Layout

```text
data/                 GWecc.jl simulator (generate.py), Fig. 1 script, pulsar tables, configs/ (one YAML per dataset);
                      generated datasets (*.npz) are written here; see data/datasets.md and data/README.md
models/               Transformer encoder, phase predictor, hierarchical DNF / CNF
phase_prediction/     phase networks PV2 / PV1 (train_phase.py), configs/
training/             DNF / CNF posteriors (train_flow.py), evaluation (evaluate.py), configs/ (one YAML per experiment)
bayesian/             PTMCMC reference posterior for one validation realisation (ptmcmc_validx.py, make_input_npz.py)
docs/                 README figure
Project.toml, Manifest.toml   Julia environment, GWecc.jl pinned
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Julia + GWecc.jl (only for data/generate.py and bayesian/): juliacall installs Julia on first use
export PYTHON_JULIAPKG_PROJECT=$PWD          # use Project.toml / Manifest.toml of this repo
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Data and trained checkpoints are not in git. Download the datasets and checkpoints from Zenodo
([10.5281/zenodo.22972337](https://doi.org/10.5281/zenodo.22972337)) into `data/` and `checkpoints/`, or regenerate the data.

## Paper map

| Result | Data | Command |
|---|---|---|
| Fig. 1: orbit and residuals (GWecc.jl) | — | `python data/plot_orbit_residuals.py --out figs/` |
| Fig. 4: phase network PV2 | DVP2 | `python phase_prediction/train_phase.py --config phase_prediction/configs/pv2.yaml` |
| Fig. 5, Table 4: DNF, 4 targets | DV5 | `python training/train_flow.py --config training/configs/dnf_dv5_4t.yaml --phase none` (and `--phase pred`) |
| Fig. 5, Table 4: CNF, 4 targets | DV5 | `python training/train_flow.py --config training/configs/cnf_dv5_4t.yaml --phase none` (and `--phase pred`) |
| Sec. 8, Figs. 8–9: DNF, 4 targets, SNR 10–100 | DV5 | `python training/train_flow.py --config training/configs/dnf_dv5_4t_snr10_100.yaml --phase none` (and `--phase pred`) |
| Figs. 6–7: DNF, 8 targets | DV4 | `python training/train_flow.py --config training/configs/dnf_dv4_8t.yaml --phase none` (and `--phase pred`) |
| Fig. 6, Sec. 7.4: PTMCMC reference | DV4 | `bayesian/make_input_npz.py`, then `bayesian/ptmcmc_validx.py` (below) |
| Table 4, Fig. 7, Fig. 8: LPD at the truth, coverage, LPD per SNR bin | validation sets | `python training/evaluate.py` (see Evaluation below) |
| Fig. 10: phase network PV1 (compared with PV2) | DV1 | `python phase_prediction/train_phase.py --config phase_prediction/configs/pv1.yaml` |
| Fig. 11: DNF with PV1 | DV3 | `python training/train_flow.py --config training/configs/dnf_dv3_4t.yaml --phase pred` |

Datasets: `python data/generate.py --config data/configs/<dvp2|dv4|dv5|dv1|dv3>.yaml` (see `data/datasets.md`).
DV5 is also on Zenodo (`PIPE-GWs-PTA_dataset_DV5.zip`, unzips to `data/DV5.npz`), so the 4-target models can be
retrained without installing Julia.
Predicted-phase runs read the phase network from `phase_ckpt` in the config (`checkpoints/PV2.pt` or `PV1.pt`, the
`best_fast.pt` written by `train_phase.py`). Outputs go to `runs/<config>/<phase>/`: `best.pt`, `loss_log.csv`,
`training_curves.png` and, for predicted-phase runs, `validation_set.npz` (the noisy validation residuals, noise
levels, parameters and predicted phases, used for the evaluation, the posterior plots and the PTMCMC comparison).

## Evaluation: LPD and coverage (Table 4, Figs. 7–8)

`training/evaluate.py` reads the validation set from a folder holding `validation_set.npz` and evaluates the trained
no-phase and predicted-phase models on it. Both runs of a config share the same realisations, noise and
standardisation, so one file serves both (the script checks this). The predicted phases are stored in the file, so
the phase network is not needed.

```bash
# Table 4 (DNF; same for cnf_dv5_4t): mean LPD at the truth, no sampling
python training/evaluate.py --val-dir runs/dnf_dv5_4t/pred_phase --ckpt-no runs/dnf_dv5_4t/none_phase/best.pt \
       --ckpt-pred runs/dnf_dv5_4t/pred_phase/best.pt --ns 0 --out eval/dnf_dv5_4t
# Fig. 7: marginal coverage at 68 / 95 / 99.7 %, 8 targets, 4000 posterior samples per realisation (GPU)
python training/evaluate.py --val-dir runs/dnf_dv4_8t/pred_phase --ckpt-no runs/dnf_dv4_8t/none_phase/best.pt \
       --ckpt-pred runs/dnf_dv4_8t/pred_phase/best.pt --ns 4000 --out eval/dnf_dv4_8t --plot
# Fig. 8: LPD and its gain per SNR bin (bins of Fig. 8 by default), SNR 10-100
python training/evaluate.py --val-dir runs/dnf_dv5_4t_snr10_100/pred_phase \
       --ckpt-no runs/dnf_dv5_4t_snr10_100/none_phase/best.pt --ckpt-pred runs/dnf_dv5_4t_snr10_100/pred_phase/best.pt \
       --ns 0 --out eval/dnf_dv5_4t_snr10_100 --plot
```

Outputs: `summary.txt`, `metrics.json` and `evaluation_results.npz` (per-realisation LPD, coverage indicators and
truth ranks). LPD is computed in the standardised parameter space, as in the paper. The validation sets of the paper
(`validation_set.npz`) and the trained checkpoints are on Zenodo
([10.5281/zenodo.22972337](https://doi.org/10.5281/zenodo.22972337)); point `--val-dir`, `--ckpt-no` and
`--ckpt-pred` at the downloaded files to evaluate without retraining.

## PTMCMC reference posterior

```bash
python bayesian/make_input_npz.py --val-npz runs/dnf_dv4_8t/pred_phase/validation_set.npz --idx 5336 \
       --data data/DV4_params.npz --out inputs/validx05336_input.npz
IN=inputs/validx05336_input.npz OUT=ptmcmc/validx05336 bash bayesian/run_ptmcmc_chunked.sh
```

The sampler analyses the same noisy residuals as the DNF. The defaults are the paper settings: 8 replicas x 8
temperatures, chains started from the prior with no information about the injection, and blocks of 50 000
iterations per chain until convergence (chain length > 50 autocorrelation times, split-Rhat < 1.01). The DNF and
PTMCMC posterior samples shown in Fig. 6 are in the Zenodo archive `PIPE-GWs-PTA_fig6_posteriors.zip` (unzip in the
repo root).

## Citation

See `CITATION.cff`. Signal model: GWecc.jl (Susobhanan et al. 2020); please cite it as well.

## Contributors

Subhajit Dandapat and Alvin J. K. Chua (see `CITATION.cff`).

## AI usage

Claude (Anthropic) assisted with code development, testing and documentation. The authors reviewed the code and are
responsible for it.
