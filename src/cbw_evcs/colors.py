"""Full-intensity colour model used by every scheme in the package.

Each subpixel is stored as a 3-bit *transmission mask*: bit set means the
transparency lets that primary colour of light through.

    R = 0b100, G = 0b010, B = 0b001

Stacking transparencies lets a primary through only if every layer lets it
through, so stacking is a bitwise AND of the masks. This reproduces the
stacking table of the paper (Table 1.2): for example R + G = black and
C + Y = G. Black (0) blocks everything and white (7) blocks nothing, so the
black-and-white schemes are the special case where only 0 and 7 appear.

In a CBW scheme any non-black subpixel counts as "white"; the blackness of a
block of subpixels is simply the number of zero masks in it.
"""

from __future__ import annotations

import numpy as np

K = 0  # black
B = 1
G = 2
C = 3  # G + B
R = 4
M = 5  # R + B
Y = 6  # R + G
W = 7  # white

PRIMARIES: tuple[int, ...] = (R, G, B)
SECONDARIES: tuple[int, ...] = (C, M, Y)

NAMES: dict[int, str] = {K: "K", B: "B", G: "G", C: "C", R: "R", M: "M", Y: "Y", W: "W"}
BY_NAME: dict[str, int] = {v: k for k, v in NAMES.items()}

# RGB rendering of each mask (full intensity).
RGB_TABLE = np.array(
    [[(m >> 2 & 1) * 255, (m >> 1 & 1) * 255, (m & 1) * 255] for m in range(8)],
    dtype=np.uint8,
)


def complement(mask: int) -> int:
    """Return the complementary colour (R <-> C, G <-> M, B <-> Y, K <-> W)."""
    return W ^ mask


def stack(*layers: np.ndarray) -> np.ndarray:
    """Stack any number of mask arrays (bitwise AND)."""
    if not layers:
        raise ValueError("need at least one layer to stack")
    out = np.array(layers[0], dtype=np.uint8, copy=True)
    for layer in layers[1:]:
        out &= np.asarray(layer, dtype=np.uint8)
    return out


def blackness(masks: np.ndarray, axis: int = -1) -> np.ndarray:
    """Number of black subpixels along ``axis`` (the paper's w_K)."""
    return np.count_nonzero(np.asarray(masks) == K, axis=axis)


def to_rgb(masks: np.ndarray) -> np.ndarray:
    """Convert an array of masks to an RGB uint8 array (adds a trailing axis)."""
    return RGB_TABLE[np.asarray(masks, dtype=np.uint8)]


def from_rgb(rgb: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Convert an RGB array back to masks, thresholding each channel."""
    rgb = np.asarray(rgb)
    bits = (rgb[..., :3] >= threshold).astype(np.uint8)
    return (bits[..., 0] << 2) | (bits[..., 1] << 1) | bits[..., 2]


def parse_colours(text: str) -> tuple[int, ...]:
    """Parse a string such as ``"RG"`` or ``"CR"`` into a tuple of masks."""
    try:
        return tuple(BY_NAME[ch] for ch in text.upper())
    except KeyError as exc:
        raise ValueError(f"unknown colour letter {exc.args[0]!r}; use R G B C M Y") from None
