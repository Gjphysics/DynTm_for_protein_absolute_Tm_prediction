#!/usr/bin/env python
"""Download a small mdCATH subset from HuggingFace.

Why?
  - mdCATH is huge (TB). For a live demo, you only need a few hundred domains.

This script downloads:
  1) mdCATH_domains.txt (domain IDs)
  2) N domain HDF5 files: data/mdcath_dataset_<DOMAIN_ID>.h5

Example:
  python scripts/download_mdcath_subset.py --n 300 --out data/raw/mdcath

Tip: set HF_HUB_ENABLE_HF_TRANSFER=1 to speed up.
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

from tqdm import tqdm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200, help="Number of domains to download")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="data/raw/mdcath")
    p.add_argument(
        "--repo_id",
        type=str,
        default="compsciencelab/mdCATH",
        help="HuggingFace dataset repo id",
    )
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import hf_hub_download
    except Exception as e:
        raise RuntimeError(
            "Missing dependency: huggingface_hub. Install with `pip install huggingface_hub`."
        ) from e

    # 1) domain list
    domains_path = hf_hub_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        filename="mdCATH_domains.txt",
        local_dir=str(out_dir),
        local_dir_use_symlinks=False,
    )

    with open(domains_path, "r", encoding="utf-8") as f:
        domains = [ln.strip() for ln in f if ln.strip()]

    random.seed(args.seed)
    random.shuffle(domains)
    domains = domains[: args.n]

    # 2) h5 files
    missing = 0
    for dom in tqdm(domains, desc="Downloading H5"):
        fname = f"data/mdcath_dataset_{dom}.h5"
        try:
            hf_hub_download(
                repo_id=args.repo_id,
                repo_type="dataset",
                filename=fname,
                local_dir=str(out_dir),
                local_dir_use_symlinks=False,
            )
        except Exception:
            # Some domains can be missing if removed/renamed.
            missing += 1
            continue

    print(f"Done. Requested {args.n}. Missing {missing}. Saved under: {out_dir}")


if __name__ == "__main__":
    main()
