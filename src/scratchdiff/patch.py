"""Images to patch tokens and back. Token r*g+c holds patch (row r, column c); a patch is flattened as (p, p, C)."""
from scratchgpt.tensor import Tensor


def patchify(x: Tensor, p: int) -> Tensor:
    """(B, C, H, H) -> (B, (H/p)^2, p*p*C)."""
    if p < 1:
        raise ValueError(f"patch size must be at least 1, got {p}")
    if x.ndim != 4:
        raise ValueError(f"expected (B, C, H, W), got shape {x.shape}")
    B, C, H, W = x.shape
    if H != W or H % p:
        raise ValueError(f"a {H}x{W} image does not split into square {p}x{p} patches")
    g = H // p
    return x.reshape(B, C, g, p, g, p).transpose(0, 2, 4, 3, 5, 1).reshape(B, g * g, p * p * C)


def unpatchify(x: Tensor, p: int, channels: int, size: int) -> Tensor:
    """(B, (size/p)^2, p*p*channels) -> (B, channels, size, size), the exact inverse of patchify."""
    if p < 1:
        raise ValueError(f"patch size must be at least 1, got {p}")
    if size % p:
        raise ValueError(f"size {size} is not divisible by patch {p}")
    g = size // p
    if x.ndim != 3 or x.shape[1:] != (g * g, p * p * channels):
        raise ValueError(f"expected (B, {g * g}, {p * p * channels}), got shape {x.shape}")
    B = x.shape[0]
    return x.reshape(B, g, g, p, p, channels).transpose(0, 5, 1, 3, 2, 4).reshape(B, channels, size, size)
