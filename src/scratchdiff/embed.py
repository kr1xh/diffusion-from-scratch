"""The conditioning inputs of the denoiser: timestep, token position and class label."""
import numpy as np

from scratchgpt.nn import Embedding, Linear, Module
from scratchgpt.tensor import Tensor


def timestep_embedding(t: np.ndarray, dim: int, max_period: float = 10000.0) -> np.ndarray:
    """(B,) -> (B, dim): cos then sin of t * frequency, plus one zero column when dim is odd.

    Float64 on purpose: for t near 1000 the arguments reach ~1000 rad, where a float32 computation is off by about 6e-5.
    """
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or not np.isfinite(t).all():
        raise ValueError(f"timesteps must be a finite 1-D array, got shape {t.shape}")
    if dim < 2:
        raise ValueError(f"embedding width must be at least 2, got {dim}")
    half = dim // 2
    freqs = np.exp(-np.log(max_period) * np.arange(half) / half)
    args = t[:, None] * freqs[None]
    emb = np.concatenate([np.cos(args), np.sin(args)], axis=-1)
    return np.concatenate([emb, np.zeros((len(t), 1))], axis=-1) if dim % 2 else emb


def sincos_pos_embed_2d(dim: int, grid: int) -> np.ndarray:
    """(grid*grid, dim): the first dim/2 channels encode the token's row, the last dim/2 its column. Float64."""
    if dim < 4 or dim % 4 or grid < 1:
        raise ValueError(f"need a width divisible by 4 and a grid of at least 1, got dim={dim}, grid={grid}")
    omega = 1.0 / 10000.0 ** (np.arange(dim // 4) / (dim // 4))

    def sincos(pos):
        a = pos[:, None].astype(np.float64) * omega[None]
        return np.concatenate([np.sin(a), np.cos(a)], axis=1)

    return np.concatenate([sincos(np.repeat(np.arange(grid), grid)), sincos(np.tile(np.arange(grid), grid))], axis=1)


def _init_normal(linear: Linear, rng, std: float = 0.02) -> None:
    linear.weight.data = rng.normal(0.0, std, linear.weight.shape).astype(linear.weight.data.dtype)
    linear.bias.data = np.zeros_like(linear.bias.data)


class TimestepEmbedder(Module):
    """Timestep -> sinusoidal embedding -> Linear -> SiLU -> Linear."""

    def __init__(self, d_model: int, freq_dim: int = 256, rng=None):
        rng = rng or np.random.default_rng()
        self.freq_dim = freq_dim
        self.fc1 = Linear(freq_dim, d_model, rng=rng)
        self.fc2 = Linear(d_model, d_model, rng=rng)
        _init_normal(self.fc1, rng)
        _init_normal(self.fc2, rng)

    def forward(self, t: np.ndarray) -> Tensor:
        emb = Tensor(timestep_embedding(t, self.freq_dim).astype(self.fc1.weight.data.dtype))
        return self.fc2(self.fc1(emb).silu())


class LabelEmbedder(Module):
    """Class label -> vector. Index n_classes is the null label that classifier-free guidance drops to."""

    def __init__(self, n_classes: int, d_model: int, rng=None):
        self.n_classes = n_classes
        self.null = n_classes
        self.table = Embedding(n_classes + 1, d_model, std=0.02, rng=rng)

    def forward(self, y: np.ndarray) -> Tensor:
        y = np.asarray(y)
        if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer):
            raise ValueError(f"labels must be a 1-D integer array, got dtype {y.dtype} and shape {y.shape}")
        if ((y < 0) | (y > self.null)).any():  # a negative index would silently wrap to the last class
            raise ValueError(f"labels must lie in 0..{self.null} (the last one is the null label)")
        return self.table(y)
