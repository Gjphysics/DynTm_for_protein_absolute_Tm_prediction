from __future__ import annotations

"""ESM2 embedding utilities (GPU accelerated).

We rely on Meta AI's official `fair-esm` package.

Typical usage:

    from dyntm.esm2 import embed_sequences
    X = embed_sequences(ids, seqs, model_name="esm2_t12_35M_UR50D", device="cuda")

The returned array has shape (N, D) where D depends on the chosen ESM2 model.
"""

from typing import Iterable, List, Optional, Tuple

import numpy as np


def _load_esm2_model(model_name: str):
    import esm

    if hasattr(esm.pretrained, model_name):
        # Some names are directly exposed as functions
        fn = getattr(esm.pretrained, model_name)
        model, alphabet = fn()
    else:
        # Hub loader (works for most esm2_* names)
        model, alphabet = esm.pretrained.load_model_and_alphabet_hub(model_name)

    return model, alphabet


def embed_sequences(
    ids: List[str],
    seqs: List[str],
    model_name: str = "esm2_t12_35M_UR50D",
    device: str = "cuda",
    batch_size: int = 4,
    fp16: bool = True,
    layer: Optional[int] = None,
) -> np.ndarray:
    """Compute mean-pooled per-protein ESM2 embeddings.

    Args:
        ids, seqs: parallel lists
        model_name: any fair-esm ESM2 name
        device: 'cuda' or 'cpu'
        batch_size: embedding batch size
        fp16: if True and cuda, run in half precision
        layer: representation layer (default: last)

    Returns:
        X: (N, D) float32 numpy array
    """

    assert len(ids) == len(seqs)

    import torch

    model, alphabet = _load_esm2_model(model_name)
    model.eval()

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = model.to(dev)

    if fp16 and dev.type == "cuda":
        model = model.half()

    batch_converter = alphabet.get_batch_converter()
    repr_layer = layer if layer is not None else getattr(model, "num_layers", None)
    if repr_layer is None:
        # Fallback for older versions
        repr_layer = 12

    N = len(seqs)
    out = None

    with torch.no_grad():
        for i in range(0, N, batch_size):
            batch = [(ids[j], seqs[j]) for j in range(i, min(i + batch_size, N))]
            labels, strs, tokens = batch_converter(batch)
            tokens = tokens.to(dev)

            results = model(tokens, repr_layers=[repr_layer], return_contacts=False)
            reps = results["representations"][repr_layer]

            # Initialize output array once we know embedding dim
            if out is None:
                dim = reps.size(-1)
                out = np.zeros((N, dim), dtype=np.float32)

            # Mean-pool over residue tokens (exclude special tokens)
            for b, seq in enumerate(strs):
                L = len(seq)
                emb = reps[b, 1 : L + 1].mean(0)
                out[i + b] = emb.float().cpu().numpy()

    assert out is not None
    return out
