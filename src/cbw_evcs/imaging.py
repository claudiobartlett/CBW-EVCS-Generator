"""Image input/output: binarising inputs, laying out subpixels, stacking shares."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

from . import colors
from .schemes.base import Scheme

META_KEY = "cbw-evcs"


@dataclass
class ShareInfo:
    """Metadata stored in every share PNG, so ``stack`` can decode it."""

    scheme: str
    k: int
    n: int
    index: int  # 1-based participant number
    m: int
    rows: int  # subpixel block layout
    cols: int
    scale: int  # output pixels per subpixel side
    width: int  # secret width in pixels
    height: int
    h: int
    l: int  # noqa: E741

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> ShareInfo:
        return cls(**json.loads(text))


# ---------------------------------------------------------------- input


def load_binary(
    path: str | Path,
    size: tuple[int, int] | None = None,
    threshold: int = 128,
    invert: bool = False,
) -> np.ndarray:
    """Load an image as a boolean array, ``True`` = black.

    Transparent areas count as white. ``size`` is ``(width, height)``; when
    given, the image is resized with nearest-neighbour sampling first.
    """
    with Image.open(path) as im:
        im = im.convert("RGBA")
        background = Image.new("RGBA", im.size, (255, 255, 255, 255))
        gray = Image.alpha_composite(background, im).convert("L")
    if size is not None and gray.size != tuple(size):
        gray = gray.resize(tuple(size), Image.Resampling.NEAREST)
    black = np.asarray(gray) < threshold
    return ~black if invert else black


def fit_width(path: str | Path, width: int) -> tuple[int, int]:
    """``(width, height)`` keeping the aspect ratio of the image at ``path``."""
    with Image.open(path) as im:
        w, h = im.size
    return width, max(1, round(h * width / w))


def text_image(text: str, width: int, height: int, font_size: int | None = None) -> np.ndarray:
    """Render black text on white as a boolean image (used by the demo)."""
    im = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(im)
    size = font_size or int(height * 0.7)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    box = draw.textbbox((0, 0), text, font=font)
    x = (width - (box[2] - box[0])) // 2 - box[0]
    y = (height - (box[3] - box[1])) // 2 - box[1]
    draw.text((x, y), text, fill=0, font=font)
    return np.asarray(im) < 128


# ---------------------------------------------------------------- sharing


def block_layout(m: int) -> tuple[int, int]:
    """Most square ``rows x cols`` arrangement of ``m`` subpixels (rows <= cols)."""
    rows = int(np.sqrt(m))
    while m % rows:
        rows -= 1
    return rows, m // rows


def encode(
    scheme: Scheme,
    secret: np.ndarray,
    covers: list[np.ndarray] | None = None,
    rng: np.random.Generator | None = None,
    chunk: int = 4096,
) -> np.ndarray:
    """Share a whole secret image.

    Returns the subpixel masks with shape ``(n, H, W, m)``.
    """
    rng = rng if rng is not None else np.random.default_rng()
    H, W = secret.shape
    flat_secret = secret.reshape(-1)
    if scheme.uses_covers:
        if covers is None or len(covers) != scheme.n:
            raise ValueError(f"scheme {scheme.key!r} needs exactly n = {scheme.n} cover images")
        for c in covers:
            if c.shape != secret.shape:
                raise ValueError("every cover must have the same size as the secret")
        flat_covers = np.stack([c.reshape(-1) for c in covers])
    else:
        flat_covers = None
    out = np.empty((scheme.n, H * W, scheme.m), dtype=np.uint8)
    for start in range(0, H * W, chunk):
        stop = min(start + chunk, H * W)
        part_covers = None if flat_covers is None else flat_covers[:, start:stop]
        out[:, start:stop] = scheme.generate(flat_secret[start:stop], part_covers, rng)
    return out.reshape(scheme.n, H, W, scheme.m)


def masks_to_rgb(masks: np.ndarray, layout: tuple[int, int], scale: int = 1) -> np.ndarray:
    """Lay out the ``(H, W, m)`` subpixels of one share as an RGB image."""
    H, W, m = masks.shape
    rows, cols = layout
    if rows * cols != m:
        raise ValueError(f"layout {layout} does not hold {m} subpixels")
    grid = masks.reshape(H, W, rows, cols).transpose(0, 2, 1, 3).reshape(H * rows, W * cols)
    if scale > 1:
        grid = np.repeat(np.repeat(grid, scale, axis=0), scale, axis=1)
    return colors.to_rgb(grid)


def rgb_to_masks(rgb: np.ndarray, info: ShareInfo) -> np.ndarray:
    """Inverse of :func:`masks_to_rgb`, sampling the centre of each subpixel."""
    s = info.scale
    grid = colors.from_rgb(rgb[s // 2 :: s, s // 2 :: s])
    H, W, rows, cols = info.height, info.width, info.rows, info.cols
    grid = grid[: H * rows, : W * cols]
    return grid.reshape(H, rows, W, cols).transpose(0, 2, 1, 3).reshape(H, W, rows * cols)


def save_share(path: str | Path, rgb: np.ndarray, info: ShareInfo) -> None:
    meta = PngInfo()
    meta.add_text(META_KEY, info.to_json())
    Image.fromarray(rgb, "RGB").save(path, pnginfo=meta)


def load_share(path: str | Path) -> tuple[np.ndarray, ShareInfo | None]:
    """Load a share PNG and its metadata (``None`` if it has none)."""
    with Image.open(path) as im:
        text = im.info.get(META_KEY)
        rgb = np.asarray(im.convert("RGB"))
    return rgb, (ShareInfo.from_json(text) if text else None)


# ---------------------------------------------------------------- stacking


def stack_rgb(images: list[np.ndarray]) -> np.ndarray:
    """Physically stack share images: each channel passes only if it passes every layer."""
    if not images:
        raise ValueError("nothing to stack")
    shape = images[0].shape
    for im in images[1:]:
        if im.shape != shape:
            raise ValueError(f"shares have different sizes: {shape} vs {im.shape}")
    return np.minimum.reduce([np.asarray(im) for im in images])


def decode(stacked_masks: np.ndarray, l: int) -> np.ndarray:  # noqa: E741
    """Computer-aided decoding: a pixel is black if more than ``l`` subpixels are black."""
    return colors.blackness(stacked_masks) > l


def bool_to_image(black: np.ndarray, scale: int = 1) -> Image.Image:
    arr = np.where(black, 0, 255).astype(np.uint8)
    if scale > 1:
        arr = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
    return Image.fromarray(arr, "L")
