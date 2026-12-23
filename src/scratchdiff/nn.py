"""Building blocks of the DiT block: affine-free layer norm, adaLN modulation and bidirectional attention."""
import numpy as np

import scratchgpt.functional as F
from scratchgpt.nn import Linear, Module
from scratchgpt.tensor import Tensor


def layer_norm_na(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Layer norm over the last axis with no learnable scale or shift: adaLN supplies those per sample."""
    centred = x - x.mean(axis=-1, keepdims=True)
    var = (centred * centred).mean(axis=-1, keepdims=True)
    return centred / (var + eps).sqrt()


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """x (B, T, C) scaled by (1 + scale) and shifted, with shift and scale (B, C) shared across tokens."""
    B, C = shift.shape
    return x * (1 + scale.reshape(B, 1, C)) + shift.reshape(B, 1, C)


class Attention(Module):
    """Multi-head self-attention where every token sees every other token (no causal mask)."""

    def __init__(self, d_model: int, n_head: int, rng=None):
        if n_head < 1 or d_model % n_head:
            raise ValueError(f"d_model={d_model} is not divisible by n_head={n_head}")
        self.n_head = n_head
        self.qkv = Linear(d_model, 3 * d_model, rng=rng)
        self.proj = Linear(d_model, d_model, rng=rng)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape
        H = self.n_head
        qkv = self.qkv(x).reshape(B, T, 3 * H, C // H).transpose(0, 2, 1, 3)
        q, k, v = qkv[:, :H], qkv[:, H:2 * H], qkv[:, 2 * H:]
        weights = F.softmax((q @ k.T) * (1.0 / np.sqrt(C // H)), axis=-1)
        return self.proj((weights @ v).transpose(0, 2, 1, 3).reshape(B, T, C))
