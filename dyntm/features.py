from __future__ import annotations

"""Feature extraction utilities.

We compare:
  - Baseline: ESM2 sequence embeddings + regression
  - Proposed: ESM2 embeddings + MD-derived dynamic fingerprint

Dynamic fingerprints are extracted from mdCATH HDF5 metrics (e.g. RMSD, Rg, DSSP).
For a *label* we use a lightweight, reproducible **stability proxy** T50 (K)
computed from high-temperature RMSD behavior.

This is a demo scaffold: replacing the proxy with real experimental Tm labels is
straightforward once you have a labeled dataset.
"""

from typing import Dict, Optional

import numpy as np

from dyntm.mdcath import (
    AA3_TO_AA1,
    TEMPS,
    list_available_temps,
    list_replicas,
    load_domain_static,
    load_replica_arrays,
    safe_open_h5,
)


# ---------- Static sequence-only features (simple baseline) ----------

AA1_LIST = [
    "A",
    "R",
    "N",
    "D",
    "C",
    "Q",
    "E",
    "G",
    "H",
    "I",
    "L",
    "K",
    "M",
    "F",
    "P",
    "S",
    "T",
    "W",
    "Y",
    "V",
]


def aa_composition_features(sequence: str) -> np.ndarray:
    """Return normalized AA composition (20-dim)."""
    seq = sequence.upper()
    L = max(len(seq), 1)
    counts = np.zeros(len(AA1_LIST), dtype=np.float32)
    idx = {aa: i for i, aa in enumerate(AA1_LIST)}
    for c in seq:
        if c in idx:
            counts[idx[c]] += 1.0
    return counts / float(L)


def extract_static_features(h5_path: str) -> Dict[str, object]:
    """Load sequence + simple composition features."""
    with safe_open_h5(h5_path) as h5:
        st = load_domain_static(h5)
    seq = st["sequence"]
    x_static = aa_composition_features(seq)
    return {"sequence": seq, "length": len(seq), "x_static": x_static}


# ---------- Dynamic fingerprints from mdCATH metrics ----------

def _summarize_1d(x: np.ndarray, last_k: int = 20) -> np.ndarray:
    """Summarize a 1D time series with global + tail statistics."""
    x = np.asarray(x).astype(np.float32)
    if x.ndim != 1:
        x = x.reshape(-1)
    if len(x) == 0:
        return np.zeros(6, dtype=np.float32)

    tail = x[-last_k:] if (last_k is not None and last_k > 0 and len(x) >= last_k) else x

    stats = np.array(
        [
            float(x.mean()),
            float(x.std()),
            float(tail.mean()),
            float(tail.std()),
            float(x.max()),
            float(x.min()),
        ],
        dtype=np.float32,
    )
    return stats


def _dssp_fractions(dssp: np.ndarray, last_k: int = 20) -> np.ndarray:
    """Compute coarse DSSP fractions (H/E/C) over tail frames."""
    if dssp is None:
        return np.zeros(3, dtype=np.float32)

    # dssp shape: (F, R), bytes/strings
    arr = np.asarray(dssp)
    if arr.ndim < 2:
        return np.zeros(3, dtype=np.float32)

    frames = arr[-last_k:] if (last_k is not None and last_k > 0 and arr.shape[0] >= last_k) else arr

    # Normalize symbols (bytes -> str)
    # H: helix-like, E: strand-like, everything else -> coil
    total = frames.size
    if total == 0:
        return np.zeros(3, dtype=np.float32)

    flat = frames.reshape(-1)
    # bytes -> str
    flat = np.array([s.decode() if isinstance(s, (bytes, bytearray)) else str(s) for s in flat])

    H = np.isin(flat, ["H", "G", "I"]).sum()
    E = np.isin(flat, ["E", "B"]).sum()
    C = total - H - E

    return np.array([H / total, E / total, C / total], dtype=np.float32)


def extract_dynamic_fingerprint(
    h5_path: str,
    max_frames: Optional[int] = None,
    last_k: int = 20,
    temps: Optional[list[int]] = None,
) -> np.ndarray:
    """Extract a compact dynamic fingerprint from mdCATH metrics.

    We summarize (RMSD, Rg) per (temperature, replica), then average across
    replicas and temperatures.

    Output dimension (default):
      - RMSD summary: 6 stats
      - Rg summary:   6 stats
      - DSSP fractions (tail): 3
      -> per replica: 15
      -> aggregated (mean across reps+temps): 15
    """

    with safe_open_h5(h5_path) as h5:
        available = list_available_temps(h5)
        if temps is None:
            # keep low + high temp if possible
            wanted = [320, 450]
            temps = [t for t in wanted if t in available]
            if len(temps) == 0:
                temps = available

        feats = []

        for t in temps:
            reps = list_replicas(h5, t)
            for rep in reps:
                arr = load_replica_arrays(h5, t, rep, max_frames=max_frames, load_coords=False)

                rmsd = arr.get("rmsd")
                rg = arr.get("gyrationRadius")
                dssp = arr.get("dssp")

                f = np.concatenate(
                    [
                        _summarize_1d(rmsd, last_k=last_k),
                        _summarize_1d(rg, last_k=last_k),
                        _dssp_fractions(dssp, last_k=last_k),
                    ],
                    axis=0,
                )
                feats.append(f)

        if len(feats) == 0:
            return np.zeros(15, dtype=np.float32)

        feats = np.stack(feats, axis=0).astype(np.float32)
        return feats.mean(axis=0)


# ---------- Stability proxy label (T50) ----------


def compute_stability_proxy_T50(
    h5_path: str,
    max_frames: Optional[int] = None,
    last_k: int = 20,
    label_temp: int = 450,
) -> float:
    """Compute a lightweight stability proxy (T50, in Kelvin).

    Heuristic: at high temperature (default 450K), more stable domains tend to
    maintain a lower RMSD plateau. We use the *mean tail RMSD* across replicas
    and map it to a pseudo-temperature:

        T50 = 500 - 120 * tail_rmsd_nm

    clipped to [280, 500] K.

    This is **not experimental Tm**; it's a demo-friendly, reproducible proxy.
    """

    with safe_open_h5(h5_path) as h5:
        if str(label_temp) not in h5:
            # fallback to max available
            avail = list_available_temps(h5)
            if len(avail) == 0:
                return 350.0
            label_temp = max(avail)

        reps = list_replicas(h5, label_temp)
        if len(reps) == 0:
            return 350.0

        tail_vals = []
        for rep in reps:
            arr = load_replica_arrays(h5, label_temp, rep, max_frames=max_frames, load_coords=False)
            rmsd = np.asarray(arr.get("rmsd", []), dtype=np.float32).reshape(-1)
            if rmsd.size == 0:
                continue
            tail = rmsd[-last_k:] if (last_k is not None and last_k > 0 and rmsd.size >= last_k) else rmsd
            tail_vals.append(float(tail.mean()))

    if len(tail_vals) == 0:
        return 350.0

    tail_rmsd = float(np.mean(tail_vals))
    t50 = 500.0 - 120.0 * tail_rmsd
    return float(np.clip(t50, 280.0, 500.0))


# ---------- One-stop extraction ----------


def extract_features_for_domain(
    h5_path: str,
    max_frames: Optional[int] = None,
    last_k: int = 20,
) -> Dict[str, object]:
    """Extract everything needed for modeling."""

    st = extract_static_features(h5_path)
    x_dyn = extract_dynamic_fingerprint(h5_path, max_frames=max_frames, last_k=last_k)
    y = compute_stability_proxy_T50(h5_path, max_frames=max_frames, last_k=last_k)

    x_static = st["x_static"].astype(np.float32)
    x_dyn = x_dyn.astype(np.float32)
    x_fusion = np.concatenate([x_static, x_dyn], axis=0).astype(np.float32)

    return {
        "sequence": st["sequence"],
        "length": st["length"],
        "x_static": x_static,
        "x_dyn": x_dyn,
        "x_fusion": x_fusion,
        "y": float(y),
    }
