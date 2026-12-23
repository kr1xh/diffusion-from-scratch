"""Building blocks of the DiT block: affine-free layer norm, adaLN modulation and bidirectional attention."""
from dataclasses import dataclass

import numpy as np

import scratchgpt.functional as F
from scratchdiff.embed import LabelEmbedder, TimestepEmbedder, sincos_pos_embed_2d
from scratchdiff.patch import patchify, unpatchify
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


@dataclass(frozen=True)
class DiTConfig:
    image_size: int = 28
    patch: int = 4
    channels: int = 1
    d_model: int = 128
    n_layer: int = 6
    n_head: int = 4
    mlp_ratio: int = 4
    n_classes: int = 10

    def __post_init__(self):
        if min(self.image_size, self.patch, self.channels, self.d_model, self.n_layer, self.n_head, self.mlp_ratio,
               self.n_classes) < 1:
            raise ValueError(f"every size in the config must be at least 1: {self}")
        if self.image_size % self.patch:
            raise ValueError(f"image_size={self.image_size} is not divisible by patch={self.patch}")
        if self.d_model % self.n_head:
            raise ValueError(f"d_model={self.d_model} is not divisible by n_head={self.n_head}")
        if self.d_model % 4:
            raise ValueError(f"d_model={self.d_model} must be divisible by 4 for the position embedding")


class FinalLayer(Module):
    """adaLN-modulated norm and a linear layer back to patch pixels. Both layers start at zero."""

    def __init__(self, d_model: int, patch: int, channels: int, rng=None):
        self.adaLN = Linear(d_model, 2 * d_model, rng=rng)
        self.linear = Linear(d_model, patch * patch * channels, rng=rng)
        for layer in (self.adaLN, self.linear):
            layer.weight.data = np.zeros_like(layer.weight.data)
            layer.bias.data = np.zeros_like(layer.bias.data)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        D = x.shape[-1]
        m = self.adaLN(c.silu())
        shift, scale = m[:, :D], m[:, D:]
        return self.linear(modulate(layer_norm_na(x), shift, scale))


class DiT(Module):
    """Diffusion transformer: noisy image, timestep and class label in, an image-shaped prediction out.

    The prediction is zero at init because the final layer is zero, so a fresh model outputs exactly 0.
    """

    def __init__(self, cfg: DiTConfig, rng=None):
        rng = rng or np.random.default_rng()
        self.cfg = cfg
        p, d = cfg.patch, cfg.d_model
        self.patch_embed = Linear(p * p * cfg.channels, d, rng=rng)
        xavier_(self.patch_embed, rng)
        self.pos = sincos_pos_embed_2d(d, cfg.image_size // p)  # fixed, not a parameter
        self.t_embed = TimestepEmbedder(d, rng=rng)
        self.y_embed = LabelEmbedder(cfg.n_classes, d, rng=rng)
        self.blocks = [DiTBlock(d, cfg.n_head, cfg.mlp_ratio, rng=rng) for _ in range(cfg.n_layer)]
        self.final = FinalLayer(d, p, cfg.channels, rng=rng)

    def num_parameters(self) -> int:
        return sum(p.data.size for _, p in self.named_parameters())

    def forward(self, x, t: np.ndarray, y: np.ndarray) -> Tensor:
        cfg = self.cfg
        dtype = self.patch_embed.weight.data.dtype
        if not isinstance(x, Tensor):
            x = Tensor(np.asarray(x, dtype=dtype))
        elif x.data.dtype != dtype:
            x = Tensor(x.data.astype(dtype))  # a Tensor that already has the right dtype keeps its graph
        B = x.shape[0] if x.ndim else 0
        want = (B, cfg.channels, cfg.image_size, cfg.image_size)
        if x.ndim != 4 or x.shape != want or np.shape(t) != (B,) or np.shape(y) != (B,):
            raise ValueError(f"expected an image batch of shape (B, {cfg.channels}, {cfg.image_size}, "
                             f"{cfg.image_size}) with one timestep and label each, got x {x.shape}, t {np.shape(t)}, "
                             f"y {np.shape(y)}")
        h = self.patch_embed(patchify(x, cfg.patch)) + Tensor(self.pos.astype(dtype))
        c = self.t_embed(t) + self.y_embed(y)
        for block in self.blocks:
            h = block(h, c)
        return unpatchify(self.final(h, c), cfg.patch, cfg.channels, cfg.image_size)
