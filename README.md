# DynTm demo (mdCATH + ESM2 baseline)

**Goal:** a *live, reproducible demo* for **dynamics-aware thermostability prediction**,

1) download a small **mdCATH** subset (all-atom MD trajectories)
2) extract a compact **dynamic fingerprint**
3) build a strong **sequence-only baseline** (ESM2 embeddings + regression)
4) show that **ESM2 + dynamic fingerprint** improves over ESM2 alone

---

## Why mdCATH?

mdCATH provides **5,398 protein domains**, each simulated with **5 temperatures (320–450 K) × 5 replicas**, and stores trajectories + derived metadata in HDF5.

We use it as a public stand-in for the “short heating MD → dynamic fingerprint” idea in your RP:

- **Dynamic fingerprint**: RMSD / Rg / DSSP fractions (summaries)
- **Label**: a continuous proxy **T50 (K)** derived from unfolding behavior at high temperature

> In your talk you can frame it as: *“first validate the dynamic-feature pipeline on a fully public MD dataset; next we transfer / calibrate to experimental absolute Tm datasets via transfer learning.”*

---

## Quickstart

> **Important (licenses & redistribution):**
> - This repository **does not include** mdCATH data or ESM2 model weights.
> - mdCATH data must be downloaded from the **official mdCATH source** and used under its license/terms.
> - ESM2 weights are **downloaded on demand** from the official provider and used under their license/terms.
> - Do **not** commit datasets or model weights to this repository.

### 0) Setup

```bash
conda create -n dyntm python=3.10 -y
conda activate dyntm

# PyTorch (CUDA 12.1, RTX4090)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Others
pip install -r requirements.txt
```

### 1) Download a small mdCATH subset

```bash
python scripts/download_mdcath_subset.py --n 200 --out data/raw/mdcath
```

### 2) Build the dynamic-feature cache

Emulate “short MD” by only using the first 200 frames:

```bash
python scripts/build_feature_cache.py \
  --raw data/raw/mdcath \
  --out data/processed/features_demo.npz \
  --max_frames 200
```

### 3) Compute ESM2 embeddings (GPU accelerated)

This step downloads ESM2 weights on first run.

```bash
python scripts/build_esm2_cache.py \
  --features data/processed/features_demo.npz \
  --out data/processed/esm2_demo.npz \
  --model_name esm2_t12_35M_UR50D \
  --device cuda \
  --batch_size 4
```

### 4) Train & compare baselines

```bash
python train.py \
  --features data/processed/features_demo.npz \
  --esm2 data/processed/esm2_demo.npz \
  --model mlp_torch \
  --compare esm2,esm2+dyn,aa_static,dyn,aa+dyn
```

Outputs are saved to `outputs/`:

- `metrics.csv`
- `preds_<bestmode>.csv`
- `scatter_<bestmode>.png`

### 5) Live demo (1 minute)

```bash
python live_demo.py \
  --features data/processed/features_demo.npz \
  --esm2 data/processed/esm2_demo.npz \
  --mode esm2+dyn \
  --model ridge
```

---

## What the “dynamic fingerprint” contains

For each temperature **T ∈ {320, 348, 379, 413, 450} K**, averaged across replicas:

- RMSD tail stats: mean / std / slope
- Radius of gyration (Rg) tail stats: mean / std / slope
- Secondary-structure fractions from DSSP: helix / strand / coil

Total dims: `5 temps × 9 stats = 45`.

We also keep a tiny static baseline:

- 20 AA composition + length (21 dims)

---

## PPT narrative (suggested)

1. **Problem**: absolute thermostability is hard; sequence-only features miss key physics.
2. **Key idea**: a dynamic fingerprint from short heating MD captures unfolding and flexibility cues.
3. **Strong baseline**: ESM2 embeddings + regressor.
4. **Result**: ESM2 + dynamic fingerprint improves MAE/R² over ESM2 only.
5. **Next step**: calibrate to experimental absolute Tm (Meltome/ProTherm/TemBERTure) via transfer learning + active learning.

---

## References

- mdCATH (Scientific Data 2024): Mirarchi et al. *mdCATH: A Large-Scale MD Dataset for Data-Driven Computational Biophysics.*
  - Official source & license: https://mdcath.org/ (see dataset terms before use)
- ESM2 (Meta AI): Lin et al. *Language models of protein sequences...*
  - Official source & license: https://github.com/facebookresearch/esm (see model license before use)

---

## What’s included vs. not included

**Included**
- Code to download a small mdCATH subset (via official URLs), preprocess, and train/evaluate models.
- Scripts to download ESM2 weights on first run (via official provider).

**Not included (by design)**
- Any mdCATH trajectory files or derived data.
- Any ESM2 model weights or cached embeddings.

If you are forking or redistributing this repo, keep these boundaries to avoid license violations.
