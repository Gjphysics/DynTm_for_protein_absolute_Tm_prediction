#!/usr/bin/env python
"""Compute and cache ESM2 embeddings for the current dataset.

This is the main GPU-accelerated stage of the demo.

Input:
  - NPZ file produced by scripts/build_feature_cache.py
    (must contain `ids` and `seqs`)

Output:
  - NPZ with:
      X_esm2: (N, D) float32
      ids: (N,)
      model_name: str
      emb_dim: int

Example:
  python scripts/build_esm2_cache.py \
    --features data/processed/features_demo.npz \
    --out data/processed/esm2_demo.npz \
    --model_name esm2_t12_35M_UR50D \
    --device cuda
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=str, default="data/processed/features_demo.npz")
    p.add_argument("--out", type=str, default="data/processed/esm2_demo.npz")
    p.add_argument("--model_name", type=str, default="esm2_t12_35M_UR50D")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--no_fp16", action="store_true")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.load(args.features, allow_pickle=True)
    ids = [str(x) for x in data["ids"]]
    seqs = [str(x) for x in data["seqs"]]

    if len(ids) == 0:
        raise RuntimeError("Empty dataset")

    use_fp16 = True
    if args.no_fp16:
        use_fp16 = False
    if args.fp16:
        use_fp16 = True

    from dyntm.esm2 import embed_sequences

    X = embed_sequences(
        ids=ids,
        seqs=seqs,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        fp16=use_fp16,
    )

    np.savez_compressed(
        out_path,
        X_esm2=X.astype(np.float32),
        ids=np.asarray(ids),
        model_name=np.asarray(args.model_name),
        emb_dim=np.asarray(X.shape[1], dtype=np.int32),
    )
    print(f"Saved: {out_path} | N={len(ids)} | D_esm2={X.shape[1]} | model={args.model_name}")


if __name__ == "__main__":
    main()
