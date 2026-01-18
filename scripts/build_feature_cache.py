#!/usr/bin/env python
"""Build a cached feature dataset from an mdCATH subset.

Inputs:
  A folder containing mdCATH per-domain HDF5 files downloaded by:
    scripts/download_mdcath_subset.py

Outputs (npz):
  - X_static: (N, 20+1)  [AA composition + length]
  - X_dynamic: (N, D)
  - X_fusion: (N, 20+1+D)
  - y: (N,) stability proxy T50 (K)
  - ids: (N,)
  - seqs: (N, ) python objects (strings)

Example:
  python scripts/build_feature_cache.py \
    --raw data/raw/mdcath \
    --out data/processed/features_demo.npz \
    --max_frames 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=str, default="data/raw/mdcath", help="Folder containing mdCATH H5 files")
    p.add_argument("--out", type=str, default="data/processed/features_demo.npz")
    p.add_argument("--max_frames", type=int, default=None, help="Optional max frames per replica")
    p.add_argument("--last_k", type=int, default=20, help="Tail window for summary features")
    p.add_argument("--max_domains", type=int, default=None, help="Optional cap on number of domains")
    args = p.parse_args()

    raw_dir = Path(args.raw)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h5_files = sorted([p for p in raw_dir.glob("**/*.h5") if p.name.startswith("mdcath_dataset_")])

    if len(h5_files) == 0:
        raise FileNotFoundError(
            f"No mdCATH domain H5 files found under {raw_dir}. "
            "Run scripts/download_mdcath_subset.py first."
        )

    if args.max_domains is not None:
        h5_files = h5_files[: int(args.max_domains)]

    from dyntm.features import extract_features_for_domain

    Xs = []
    Xd = []
    ya = []
    ids = []
    seqs = []

    for fp in tqdm(h5_files, desc="Extracting features"):
        dom_id = fp.stem.replace("mdcath_dataset_", "")
        try:
            feat = extract_features_for_domain(str(fp), max_frames=args.max_frames, last_k=args.last_k)
            Xs.append(feat["x_static"])
            Xd.append(feat["x_dyn"])
            ya.append(feat["y"])
            ids.append(dom_id)
            seqs.append(feat["sequence"])
        except Exception:
            continue

    if len(ya) == 0:
        raise RuntimeError("No valid domains parsed. Try increasing max_domains or re-downloading.")

    Xs = np.stack(Xs, axis=0).astype(np.float32)
    Xd = np.stack(Xd, axis=0).astype(np.float32)
    Xf = np.concatenate([Xs, Xd], axis=1).astype(np.float32)
    y = np.asarray(ya, dtype=np.float32)
    ids = np.asarray(ids)
    seqs = np.asarray(seqs, dtype=object)

    np.savez_compressed(out_path, X_static=Xs, X_dynamic=Xd, X_fusion=Xf, y=y, ids=ids, seqs=seqs)
    print(f"Saved: {out_path} | N={len(y)} | D_static={Xs.shape[1]} | D_dyn={Xd.shape[1]}")


if __name__ == "__main__":
    main()
