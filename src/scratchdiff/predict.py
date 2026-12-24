"""Turn a trained model into the plain function the samplers call."""

import numpy as np

from scratchdiff.samplers import ModelFn
from scratchgpt.tensor import no_grad


def model_fn_from(model, chunk: int = 256) -> ModelFn:
    """fn(x, t, y) -> float32 array: no graph is recorded, and batches over `chunk` rows go through in pieces."""
    if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError(f"chunk must be an integer of at least 1, got {chunk!r}")

    def fn(x, t, y):
        x, t, y = np.asarray(x), np.asarray(t), np.asarray(y)
        n = len(x) if x.ndim else 0
        if n < 1 or t.shape != (n,) or y.shape != (n,):
            raise ValueError(f"need at least one image and one timestep and label for each, got x {x.shape}, "
                             f"t {t.shape}, y {y.shape}")
        with no_grad():
            parts = [model(x[i:i + chunk], t[i:i + chunk], y[i:i + chunk]).data for i in range(0, n, chunk)]
        return np.concatenate(parts).astype(np.float32)

    return fn
