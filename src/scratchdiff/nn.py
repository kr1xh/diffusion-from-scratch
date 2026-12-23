"""Building blocks of the DiT block: affine-free layer norm, adaLN modulation and bidirectional attention."""
import numpy as np

import scratchgpt.functional as F
from scratchgpt.nn import MLP, Linear, Module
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


def xavier_(linear: Linear, rng) -> None:
    """Xavier-uniform weight and zero bias, in place."""
    n_in, n_out = linear.weight.shape
    limit = np.sqrt(6.0 / (n_in + n_out))
    linear.weight.data = rng.uniform(-limit, limit, (n_in, n_out)).astype(linear.weight.data.dtype)
    linear.bias.data = np.zeros_like(linear.bias.data)


class DiTBlock(Module):
    """Transformer block with adaLN-Zero: the condition sets shift, scale and gate for both sublayers.

    The modulation layer starts at zero, so every gate is 0 and the block is the identity at init.
    """

    def __init__(self, d_model: int, n_head: int, mlp_ratio: int = 4, rng=None):
        rng = rng or np.random.default_rng()
        self.attn = Attention(d_model, n_head, rng=rng)
        self.mlp = MLP([d_model, d_model * mlp_ratio, d_model], activation="gelu", rng=rng)
        self.adaLN = Linear(d_model, 6 * d_model, rng=rng)
        for layer in (self.attn.qkv, self.attn.proj, *self.mlp.layers):
            xavier_(layer, rng)
        self.adaLN.weight.data = np.zeros_like(self.adaLN.weight.data)
        self.adaLN.bias.data = np.zeros_like(self.adaLN.bias.data)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        D = x.shape[-1]
        m = self.adaLN(c.silu())
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (m[:, i * D:(i + 1) * D] for i in range(6))
        B = x.shape[0]
        x = x + gate_msa.reshape(B, 1, D) * self.attn(modulate(layer_norm_na(x), shift_msa, scale_msa))
        return x + gate_mlp.reshape(B, 1, D) * self.mlp(modulate(layer_norm_na(x), shift_mlp, scale_mlp))
