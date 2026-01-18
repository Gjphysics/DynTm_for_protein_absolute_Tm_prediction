#!/usr/bin/env python
"""Train and evaluate DynTm demo models.

Pipeline:
  1) Extract MD-derived dynamic fingerprints + stability proxy labels (T50)
  2) Compute ESM2 sequence embeddings (GPU accelerated)
  3) Compare models:
       - ESM2 only (baseline)
       - ESM2 + dynamic fingerprint (proposed)
     (Optionally also report AA-composition baselines.)

Example:
  python train.py \
    --features data/processed/features_demo.npz \
    --esm2 data/processed/esm2_demo.npz \
    --model mlp_torch
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=str, default="data/processed/features_demo.npz")
    p.add_argument("--esm2", type=str, default=None, help="NPZ produced by scripts/build_esm2_cache.py")
    p.add_argument("--out", type=str, default="outputs")
    p.add_argument("--model", type=str, default="mlp_torch", choices=["ridge", "mlp_sklearn", "mlp_torch"])
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--compare",
        type=str,
        default="esm2,esm2+dyn,aa_static,dyn,aa+dyn",
        help="Comma-separated modes to compare",
    )
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fdat = np.load(args.features, allow_pickle=True)
    X_static = fdat["X_static"].astype(np.float32)
    X_dynamic = fdat["X_dynamic"].astype(np.float32)
    X_fusion = fdat["X_fusion"].astype(np.float32)
    y = fdat["y"].astype(np.float32)
    ids = [str(x) for x in fdat["ids"]]

    X_esm2 = None
    if args.esm2 is not None:
        edat = np.load(args.esm2, allow_pickle=True)
        esm_ids = [str(x) for x in edat["ids"]]
        X_esm2 = edat["X_esm2"].astype(np.float32)

        # Align order to feature ids
        if esm_ids != ids:
            id_to_idx = {k: i for i, k in enumerate(esm_ids)}
            take = [id_to_idx[i] for i in ids if i in id_to_idx]
            if len(take) != len(ids):
                raise RuntimeError("ESM2 cache IDs do not match feature IDs. Rebuild esm2 cache.")
            X_esm2 = X_esm2[take]

    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=args.test_size, random_state=args.seed)

    # Candidate inputs
    candidates = {
        "aa_static": X_static,
        "dyn": X_dynamic,
        "aa+dyn": X_fusion,
    }
    if X_esm2 is not None:
        candidates["esm2"] = X_esm2
        candidates["esm2+dyn"] = np.concatenate([X_esm2, X_dynamic], axis=1).astype(np.float32)

    compare_modes = [m.strip() for m in args.compare.split(",") if m.strip()]
    for m in compare_modes:
        if m not in candidates:
            raise ValueError(
                f"Unknown/unsupported mode '{m}'. Available: {sorted(candidates.keys())}. "
                "(Did you forget --esm2?)"
            )

    from dyntm.models import make_model

    results = []
    preds_by_mode = {}

    for mode in compare_modes:
        X = candidates[mode]
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        model = make_model(args.model, X_train, y_train)
        y_pred = model.predict(X_test)

        m = metrics(y_test, y_pred)
        results.append({"mode": mode, "model": args.model, **m})
        preds_by_mode[mode] = (y_test, y_pred)

    # Save metrics
    import pandas as pd

    df = pd.DataFrame(results).sort_values(["mae"])
    metrics_path = out_dir / "metrics.csv"
    df.to_csv(metrics_path, index=False)
    print(df)
    print(f"Saved metrics: {metrics_path}")

    # Pick best (lowest MAE)
    best_mode = df.iloc[0]["mode"]
    y_test, y_pred = preds_by_mode[best_mode]

    # Save prediction table
    pred_table = pd.DataFrame(
        {
            "id": [ids[i] for i in test_idx],
            "y_true_T50": y_test,
            "y_pred_T50": y_pred,
            "abs_error": np.abs(y_test - y_pred),
        }
    ).sort_values("abs_error", ascending=False)
    pred_path = out_dir / f"preds_{best_mode}.csv"
    pred_table.to_csv(pred_path, index=False)
    print(f"Saved predictions: {pred_path}")

    # Plot predicted vs true for best
    import matplotlib.pyplot as plt

    plt.figure()
    plt.scatter(y_test, y_pred, s=12)
    plt.xlabel("True T50 proxy (K)")
    plt.ylabel("Predicted T50 proxy (K)")
    plt.title(f"{best_mode} | {args.model} | N_test={len(y_test)}")

    lo = float(min(y_test.min(), y_pred.min()))
    hi = float(max(y_test.max(), y_pred.max()))
    plt.plot([lo, hi], [lo, hi])

    fig_path = out_dir / f"scatter_{best_mode}.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
