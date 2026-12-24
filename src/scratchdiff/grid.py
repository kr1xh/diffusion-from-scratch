"""Tile a batch of grayscale images into one PNG."""

from pathlib import Path

import matplotlib.image as mpimg
import numpy as np

GUTTER = 0.5  # mid-gray between the tiles and in the empty tiles of a short last row


def save_grid(images: np.ndarray, path: Path, nrow: int) -> None:
    """Write images (N, 1, H, W) with values in [-1, 1] as a PNG, `nrow` images to a row, one pixel apart.

    A value outside [-1, 1] shows as pure black or white, because the colour scale stops at both ends.
    """
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[0] < 1 or images.shape[1] != 1:
        raise ValueError(f"images must have shape (N, 1, H, W) with N at least 1, got {images.shape}")
    if not np.issubdtype(images.dtype, np.floating):
        raise ValueError(f"images must be a float array in [-1, 1], got dtype {images.dtype}")
    if not np.isfinite(images).all():
        raise ValueError("images must be finite")
    if isinstance(nrow, bool) or not isinstance(nrow, (int, np.integer)) or nrow < 1:
        raise ValueError(f"nrow must be an integer of at least 1, got {nrow!r}")
    n, _, h, w = images.shape
    cols = min(int(nrow), n)
    rows = -(-n // cols)
    canvas = np.full((rows * (h + 1) + 1, cols * (w + 1) + 1), GUTTER)
    for i, img in enumerate(images[:, 0]):
        r, c = divmod(i, cols)
        canvas[1 + r * (h + 1):1 + r * (h + 1) + h, 1 + c * (w + 1):1 + c * (w + 1) + w] = (img + 1) / 2
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mpimg.imsave(path, canvas, cmap="gray", vmin=0, vmax=1, format="png")
