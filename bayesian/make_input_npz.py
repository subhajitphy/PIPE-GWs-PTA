#!/usr/bin/env python
"""
Extract ONE validation realisation into a small input file for bayesian/ptmcmc_validx.py.

Reads row IDX of a validation_set.npz (format of training/train_flow.py, predicted-phase run): the noisy residuals the
flow saw (X_va_noisy), the clean signal (X_va_clean), the noise sigma and SNR, the realisation index, and the full
parameter row. The truth is taken in float64 from the generator's base_df (the data file recorded in the snapshot,
or --data) and checked against the stored float32 row.

  python bayesian/make_input_npz.py --val-npz runs/dnf_dv4_8t/pred_phase/validation_set.npz --idx 5336 \
      --data data/DV4_params.npz --out inputs/validx05336_input.npz

Large arrays are read with a memory map, so the full validation set is never loaded.
"""
import os
import argparse
import zipfile
import numpy as np

PARAMS = ["cos_gwtheta", "gwphi", "psi", "cos_inc", "log10_n", "q", "e0", "log10_M", "log10_A"]


def member(path, name):
    """One array of an .npz: memory-mapped if stored uncompressed, else loaded."""
    z = zipfile.ZipFile(path)
    info = z.getinfo(name + ".npy")
    if info.compress_type != zipfile.ZIP_STORED:
        return np.load(path, allow_pickle=True)[name]
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        h = f.read(30)
        off = info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little")
        f.seek(off)
        ver = np.lib.format.read_magic(f)
        rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = rd(f)
        start = f.tell()
    if dtype.hasobject:
        return np.load(path, allow_pickle=True)[name]
    return np.memmap(path, dtype=dtype, mode="r", offset=start, shape=shape, order="F" if fortran else "C")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-npz", required=True, help="validation_set.npz of the flow run")
    ap.add_argument("--idx", type=int, required=True, help="row of the validation set")
    ap.add_argument("--data", help="generator .npz with base_df (default: data_file recorded in the snapshot)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cols = [str(c) for c in member(a.val_npz, "param_cols")]
    data_file = a.data or str(member(a.val_npz, "data_file"))
    i = a.idx
    real_id = int(member(a.val_npz, "val_r")[i])
    row = np.array(member(a.val_npz, "y_va_full")[i], dtype=np.float64)
    base = member(data_file, "base_df")[real_id]
    truth = np.array([float(base[k]) for k in PARAMS])
    bad = [k for k, t in zip(PARAMS, truth) if abs(t - row[cols.index(k)]) > 1e-5 * max(1.0, abs(t))]
    if bad:
        raise SystemExit(f"base_df row {real_id} of {data_file} does not match the snapshot row {i} ({bad}): wrong --data?")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    snr = float(member(a.val_npz, "snr_va")[i])
    np.savez(a.out, data=np.array(member(a.val_npz, "X_va_noisy")[i], dtype=np.float64),
             x_clean=np.array(member(a.val_npz, "X_va_clean")[i], dtype=np.float64),
             sigma=float(member(a.val_npz, "sigma_va")[i]), snr=snr, real_id=real_id, val_index=i,
             truth_names=np.array(PARAMS), truth=truth, y_va_full=row, param_cols=np.array(cols),
             source_val_npz=os.path.abspath(a.val_npz), source_data_file=os.path.abspath(data_file))
    print(f"wrote {a.out} | validation row {i} | realisation {real_id} | SNR {snr:.2f} | truth {dict(zip(PARAMS, (round(float(t), 5) for t in truth)))}")


if __name__ == "__main__":
    main()
