"""PyTorch twin of scratchdiff's DiT: pure functions over a dict of float64 parameters, the reference the tests and
study 1 compare against. Parameter names follow Module.named_parameters of the NumPy model."""
import math

import torch
import torch.nn.functional as F

from scratchdiff.embed import sincos_pos_embed_2d


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """(B,) -> (B, dim): cos then sin of t * frequency, one zero column when dim is odd. Float64."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float64) / half)
    args = t.to(torch.float64)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1) if dim % 2 else emb


def layer_norm_na(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Layer norm over the last axis with no scale or shift."""
    return F.layer_norm(x, x.shape[-1:], None, None, eps)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x (B, T, C), shift and scale (B, C)."""
    return x * (1 + scale[:, None, :]) + shift[:, None, :]


def attention(P: dict, prefix: str, x: torch.Tensor, heads: int) -> torch.Tensor:
    """Bidirectional multi-head self-attention: one qkv matmul, no mask."""
    B, T, C = x.shape
    qkv = (x @ P[f"{prefix}qkv.weight"] + P[f"{prefix}qkv.bias"]).reshape(B, T, 3 * heads, C // heads).transpose(1, 2)
    q, k, v = qkv[:, :heads], qkv[:, heads:2 * heads], qkv[:, 2 * heads:]
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(B, T, C) @ P[f"{prefix}proj.weight"] + P[f"{prefix}proj.bias"]


def dit_block(P: dict, prefix: str, x: torch.Tensor, c: torch.Tensor, heads: int) -> torch.Tensor:
    """adaLN-Zero block: x (B, T, D), condition c (B, D)."""
    m = F.silu(c) @ P[f"{prefix}adaLN.weight"] + P[f"{prefix}adaLN.bias"]
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = m.chunk(6, dim=-1)
    x = x + gate_msa[:, None, :] * attention(P, f"{prefix}attn.", modulate(layer_norm_na(x), shift_msa, scale_msa), heads)
    h = modulate(layer_norm_na(x), shift_mlp, scale_mlp)
    h = F.gelu(h @ P[f"{prefix}mlp.layers.0.weight"] + P[f"{prefix}mlp.layers.0.bias"], approximate="tanh")
    return x + gate_mlp[:, None, :] * (h @ P[f"{prefix}mlp.layers.1.weight"] + P[f"{prefix}mlp.layers.1.bias"])


def timestep_embedder(P: dict, prefix: str, t, freq_dim: int) -> torch.Tensor:
    """TimestepEmbedder: embedding, Linear, SiLU, Linear."""
    e = timestep_embedding(torch.as_tensor(t), freq_dim).to(P[f"{prefix}fc1.weight"].dtype)  # float64 maths, then the parameter dtype
    h = F.silu(e @ P[f"{prefix}fc1.weight"] + P[f"{prefix}fc1.bias"])
    return h @ P[f"{prefix}fc2.weight"] + P[f"{prefix}fc2.bias"]


def dit_forward(P: dict, cfg, x, t, y) -> torch.Tensor:
    """The whole denoiser over a parameter dict: x (B, C, H, W) in, the same shape out, in the parameters' dtype."""
    p, C, size = cfg.patch, cfg.channels, cfg.image_size
    g = size // p
    dt = P["patch_embed.weight"].dtype
    x = torch.as_tensor(x, dtype=dt)
    B = x.shape[0]
    tokens = x.reshape(B, C, g, p, g, p).permute(0, 2, 4, 3, 5, 1).reshape(B, g * g, p * p * C)
    h = tokens @ P["patch_embed.weight"] + P["patch_embed.bias"] + torch.as_tensor(sincos_pos_embed_2d(cfg.d_model, g), dtype=dt)
    c = timestep_embedder(P, "t_embed.", t, 256) + P["y_embed.table.weight"][torch.as_tensor(y)]
    for i in range(cfg.n_layer):
        h = dit_block(P, f"blocks.{i}.", h, c, cfg.n_head)
    shift, scale = (F.silu(c) @ P["final.adaLN.weight"] + P["final.adaLN.bias"]).chunk(2, dim=-1)
    out = modulate(layer_norm_na(h), shift, scale) @ P["final.linear.weight"] + P["final.linear.bias"]
    return out.reshape(B, g, g, p, p, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, size, size)
