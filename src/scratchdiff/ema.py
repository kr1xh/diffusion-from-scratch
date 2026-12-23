from contextlib import contextmanager

import numpy as np
from scratchgpt.nn import Module


class EMA:
    """Exponential moving average of a model's parameters with warm-up: d = min(decay_max, (1 + n) / (10 + n))."""

    def __init__(self, model: Module, decay_max: float = 0.999):
        if not 0.0 <= decay_max <= 1.0:  # also rejects nan
            raise ValueError(f"decay_max must lie in [0, 1], got {decay_max}")
        self.decay_max = decay_max
        self.n = 0
        self._model = model
        self.shadow = {k: p.data.copy() for k, p in model.named_parameters()}

    def update(self) -> None:
        self.n += 1
        d = min(self.decay_max, (1 + self.n) / (10 + self.n))
        for k, p in self._model.named_parameters():
            s = self.shadow[k]
            s *= d
            s += (1 - d) * p.data

    def _params(self, model: Module) -> dict:
        params = dict(model.named_parameters())
        if params.keys() != self.shadow.keys() or any(params[k].data.shape != s.shape for k, s in self.shadow.items()):
            raise ValueError("the model's parameters do not match the EMA")
        return params

    def copy_to(self, model: Module) -> None:
        for k, p in self._params(model).items():
            p.data = self.shadow[k].astype(p.data.dtype, copy=True)

    @contextmanager
    def applied(self, model: Module):
        params = self._params(model)
        saved = {k: p.data.copy() for k, p in params.items()}
        self.copy_to(model)
        try:
            yield
        finally:
            for k, p in params.items():
                p.data = saved[k]

    def state(self) -> dict:
        return {"n": self.n, "shadow": {k: s.copy() for k, s in self.shadow.items()}}

    def load(self, state: dict) -> None:
        shadow = state["shadow"]
        if shadow.keys() != self.shadow.keys() or any(np.shape(shadow[k]) != s.shape for k, s in self.shadow.items()):
            raise ValueError("the state does not match the model's parameters")
        self.n = int(state["n"])
        self.shadow = {k: np.array(v, dtype=self.shadow[k].dtype) for k, v in shadow.items()}
