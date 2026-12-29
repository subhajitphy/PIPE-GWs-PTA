# Phase prediction

A neural network that predicts the Earth-term orbital phase phi(t) and the SNR from the noisy residuals of all
pulsars. The flow models in `training/` can then use the predicted phase.

| Network | Predicts | Trained on | Pulsar distances | Initial phases | Paper |
|---|---|---|---|---|---|
| PV2 (fixed setup) | absolute phase phi(t) | DVP2 | fixed | zero | Figs. 4, 10 |
| PV1 (free setup) | relative phase phi(t) - phi(0), with an uncertainty estimate (von Mises concentration) | DV1 | sampled | random | Fig. 10, Sec. 9 |

Both networks are trained with white Gaussian noise at SNR 10-100 (log-uniform), drawn anew for every training batch.

## Train

```bash
python phase_prediction/train_phase.py --config phase_prediction/configs/pv2.yaml
python phase_prediction/train_phase.py --config phase_prediction/configs/pv1.yaml
```

The datasets are described in [`data/datasets.md`](../data/datasets.md). Results go to `runs/pv2` or `runs/pv1`
(change this with `--out`). For a quick test on the first N realisations, add `--n-sub N`.

The best network is saved as `best_fast.pt`. To use it, set `phase_ckpt` in the flow config to this file and run
`training/train_flow.py` with `--phase pred`.

## Files

- `train_phase.py`: start here; reads a config and runs the training
- `phase_trainer.py`: the network and the training code
- `configs/`: settings for PV1 and PV2
