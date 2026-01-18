from __future__ import annotations

import os
from typing import Dict, List, Optional, Union

import numpy as np
import h5py

# mdCATH dataset temperatures (K)
TEMPS: List[int] = [320, 348, 379, 413, 450]

# 3-letter to 1-letter amino-acid mapping (standard 20)
AA3_TO_AA1: Dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def resnames_to_sequence(resnames: np.ndarray) -> str:
    """Convert mdCATH `resname` array to an AA sequence string."""
    seq = []
    for r in resnames:
        r = r.decode() if isinstance(r, (bytes, bytearray)) else str(r)
        seq.append(AA3_TO_AA1.get(r.upper(), "X"))
    return "".join(seq)


def _get_domain_group(h5: h5py.File) -> h5py.Group:
    """Return the group that contains mdCATH domain data.

    Some mdCATH H5 files store everything under a single top-level group
    named by the domain id. Others store datasets at the root. This helper
    normalizes access.
    """

    # If datasets already exist at root, use root.
    if "resname" in h5 or any(k.isdigit() for k in h5.keys()):
        return h5

    # If there's a single top-level group, treat it as the domain group.
    if len(h5.keys()) == 1:
        key = next(iter(h5.keys()))
        g = h5[key]
        if isinstance(g, h5py.Group):
            return g

    # Fallback to root.
    return h5


def list_available_temps(h5: h5py.File) -> List[int]:
    temps = []
    g = _get_domain_group(h5)
    for t in TEMPS:
        if str(t) in g:
            temps.append(t)
    return temps


def list_replicas(h5: h5py.File, temp: int) -> List[str]:
    """Return replica group names for a given temperature (e.g. '0','1',...)."""
    g = _get_domain_group(h5)[str(temp)]
    reps = sorted(list(g.keys()), key=lambda x: int(x))
    return reps


def load_replica_arrays(
    h5: h5py.File,
    temp: int,
    rep: str,
    max_frames: Optional[int] = None,
    load_coords: bool = False,
) -> Dict[str, np.ndarray]:
    """Load arrays from a single (temp, replica)."""
    g = _get_domain_group(h5)[str(temp)][rep]

    rmsd = np.asarray(g["rmsd"])
    gyr = np.asarray(g["gyrationRadius"])
    rmsf = np.asarray(g["rmsf"])
    dssp = np.asarray(g["dssp"])

    if max_frames is not None:
        rmsd = rmsd[:max_frames]
        gyr = gyr[:max_frames]
        dssp = dssp[:max_frames]

    out = {
        "rmsd": rmsd,
        "gyrationRadius": gyr,   # ✅ 修复：key 名与 features.py 对齐
        "rmsf": rmsf,
        "dssp": dssp,
    }

    if load_coords:
        coords = np.asarray(g["coords"])
        if max_frames is not None:
            coords = coords[:max_frames]
        out["coords"] = coords

    return out


def load_domain_static(h5_or_path: Union[str, os.PathLike, h5py.File]) -> Dict[str, np.ndarray | str | int]:
    """Load static fields from an mdCATH domain file.

    ✅ 修复：既支持传入 path，也支持传入已经打开的 h5 handle
    """
    close_after = False
    if isinstance(h5_or_path, (str, os.PathLike)):
        h5 = h5py.File(str(h5_or_path), "r")
        close_after = True
    else:
        h5 = h5_or_path

    try:
        g = _get_domain_group(h5)

        resname = np.asarray(g["resname"])  # (R,)
        resid = np.asarray(g["resid"])  # (N,) atom-level residue indices
        z = np.asarray(g["z"])  # (N,) atomic numbers
        chain_raw = g["chain"][()]
        chain = chain_raw.decode() if isinstance(chain_raw, (bytes, bytearray)) else str(chain_raw)
        num_residues = int(g.attrs.get("numResidues", len(resname)))

        return {
            "chain": chain,
            "num_residues": num_residues,
            "resname": resname,
            "resid": resid,
            "z": z,
            "sequence": resnames_to_sequence(resname),
        }
    finally:
        if close_after:
            h5.close()


def safe_open_h5(path: str) -> h5py.File:
    if not os.path.exists(path):
        raise FileNotFoundError(f"H5 not found: {path}")
    return h5py.File(path, "r")
