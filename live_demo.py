#!/usr/bin/env python
"""A 60-second live demo script.

Run this during your showcase:
  - loads cached features (+ optional ESM2 cache)
  - trains a small model
  - predicts on held-out domains
  - prints error summary + saves a scatter plot

Example (recommended):
  python live_demo.py \
    --features data/processed/features_demo.npz \
    --esm2 data/processed/esm2_demo.npz \
    --mode esm2+dyn \
    --model mlp_torch
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=str, default="data/processed/features_demo.npz")
    p.add_argument("--esm2", type=str, default=None)
    p.add_argument(
        "--mode",
        type=str,
        default="esm2+dyn",
        choices=["aa+dyn", "aa_static", "dyn", "esm2", "esm2+dyn"],
    )
    p.add_argument("--model", type=str, default="mlp_torch", choices=["ridge", "mlp_sklearn", "mlp_torch"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="outputs/live")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fdat = np.load(args.features, allow_pickle=True)
    ids = [str(x) for x in fdat["ids"]]
    y = fdat["y"].astype(np.float32)

    X_static = fdat["X_static"].astype(np.float32)
    X_dynamic = fdat["X_dynamic"].astype(np.float32)
    X_fusion = fdat["X_fusion"].astype(np.float32)

    X_esm2 = None
    if args.esm2 is not None:
        edat = np.load(args.esm2, allow_pickle=True)
        esm_ids = [str(x) for x in edat["ids"]]
        X_esm2 = edat["X_esm2"].astype(np.float32)
        if esm_ids != ids:
            id_to_idx = {k: i for i, k in enumerate(esm_ids)}
            take = [id_to_idx[i] for i in ids if i in id_to_idx]
            if len(take) != len(ids):
                raise RuntimeError("ESM2 cache IDs do not match feature IDs. Rebuild esm2 cache.")
            X_esm2 = X_esm2[take]

    # Select input
    if args.mode == "aa_static":
        X = X_static
    elif args.mode == "dyn":
        X = X_dynamic
    elif args.mode == "aa+dyn":
        X = X_fusion
    elif args.mode == "esm2":
        if X_esm2 is None:
            raise ValueError("--esm2 is required for mode=esm2")
        X = X_esm2
    elif args.mode == "esm2+dyn":
        if X_esm2 is None:
            raise ValueError("--esm2 is required for mode=esm2+dyn")
        X = np.concatenate([X_esm2, X_dynamic], axis=1).astype(np.float32)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    from sklearn.model_selection import train_test_split
    from dyntm.models import make_model
    from sklearn.metrics import mean_absolute_error

    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=args.seed)

    model = make_model(args.model, X[train_idx], y[train_idx])
    y_pred = model.predict(X[test_idx])

    mae = mean_absolute_error(y[test_idx], y_pred)
    print(f"[LiveDemo] Mode={args.mode} | Model={args.model} | N_train={len(train_idx)} N_test={len(test_idx)}")
    print(f"[LiveDemo] MAE(T50 proxy) = {mae:.2f} K")

    # Show a few test cases
    random.seed(args.seed)
    picks = random.sample(list(range(len(test_idx))), k=min(6, len(test_idx)))
    print("\nExamples (held-out):")
    print("id\ttrue_T50\tpred_T50\tabs_err")
    for k in picks:
        i = test_idx[k]
        t = float(y[i])
        p_ = float(y_pred[k])
        print(f"{ids[i]}\t{t:.1f}\t{p_:.1f}\t{abs(t-p_):.1f}")

    # Plot
    import matplotlib.pyplot as plt

    plt.figure()
    plt.scatter(y[test_idx], y_pred, s=12)
    plt.xlabel("True T50 proxy (K)")
    plt.ylabel("Predicted T50 proxy (K)")
    plt.title(f"DynTm Live Demo ({args.mode} | {args.model})")
    lo = float(min(y[test_idx].min(), y_pred.min()))
    hi = float(max(y[test_idx].max(), y_pred.max()))
    plt.plot([lo, hi], [lo, hi])
    fig_path = out_dir / f"scatter_{args.mode}.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved: {fig_path}")


if __name__ == "__main__":
    main()
