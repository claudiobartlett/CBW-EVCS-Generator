"""Black-and-white schemes: the (k, n) perfect-black VCS and the (k, n) EVCS.

(k, n)-PB-VCS
-------------
The paper uses "the conventional (k, n)-PB-VCS" as a building block
(Construction 6, Table 3 column #1) but does not list its base matrices.
We use a *weight-class* construction: the base matrices ``B0`` (white) and
``B1`` (black) contain every column of Hamming weight ``w`` (``1`` = black
subpixel) exactly ``x0[w]`` resp. ``x1[w]`` times. Writing
``d[w] = x0[w] - x1[w]`` and ``N = n - k + 1``:

* security (V-2) for all sets of ``k - 1`` rows (and hence for smaller sets)
  is the linear system ``sum_w d[w] * C(N, w - t) = 0`` for ``t = 0..k-1``;
* we fix ``d[0] = 1`` and ``d[1..N-1] = 0`` and solve for ``d[N..n]``.

Then ``B1`` only has columns of weight ``>= N``, so any ``k`` rows of it OR to
all-black (perfect black, ``h = m``), and ``B0`` has exactly one column that
is white on any ``k`` rows (``l = m - 1``). For (k, k) this is exactly Naor and
Shamir's even/odd construction; for (2, n) it has ``m = n``, and for (3, n)
``m = (n - 1)^2``, matching Table 3, column #1 of the paper.

(k, n)-EVCS (black and white, with cover images)
------------------------------------------------
Built with the same recipe the paper uses for Construction 6, but over the
black-and-white alphabet: the cover block of a pixel has ``n`` subpixels and
participant ``i`` gets black everywhere except subpixel ``i``, which is white
iff the cover pixel ``c_i`` is white. Any two rows of the cover block OR to
all-black, so stacked shares only show the secret, while each single share
shows its cover with ``hs - ls = d`` (here ``d = 1`` because every row of a
weight-class matrix has the same weight). For (2, 2) this gives ``m = 4`` with
(3 black, 1 white) / (2, 2) on the shares and (4) / (3, 1) when stacked, i.e.
the same parameters as Ateniese et al.'s (2, 2)-EVCS quoted in Section 4.2.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np

from .. import colors
from .base import Parameters, Scheme, permute_columns, random_permutations


@lru_cache(maxsize=None)
def weight_class_differences(k: int, n: int) -> tuple[int, ...]:
    """Solve for ``d[w] = x0[w] - x1[w]``, ``w = 0..n`` (see module docstring)."""
    if not 2 <= k <= n:
        raise ValueError(f"need 2 <= k <= n, got k={k}, n={n}")
    N = n - k + 1
    unknowns = list(range(N, n + 1))  # k unknowns
    # Equation t: sum_{w in unknowns} d[w] C(N, w - t) = -[t == 0]   (d[0] = 1)
    rows = []
    for t in range(k):
        coeffs = [Fraction(comb(N, w - t)) if 0 <= w - t <= N else Fraction(0) for w in unknowns]
        rows.append(coeffs + [Fraction(-1 if t == 0 else 0)])
    _gauss_jordan(rows)
    d = [0] * (n + 1)
    d[0] = 1
    for i, w in enumerate(unknowns):
        value = rows[i][-1]
        if value.denominator != 1:  # pragma: no cover - never happens, kept as a guard
            raise ArithmeticError(f"non-integer solution for ({k},{n})")
        d[w] = int(value)
    return tuple(d)


def _gauss_jordan(rows: list[list[Fraction]]) -> None:
    size = len(rows)
    for col in range(size):
        pivot = next(r for r in range(col, size) if rows[r][col] != 0)
        rows[col], rows[pivot] = rows[pivot], rows[col]
        inv = 1 / rows[col][col]
        rows[col] = [v * inv for v in rows[col]]
        for r in range(size):
            if r != col and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [a - f * b for a, b in zip(rows[r], rows[col])]


@lru_cache(maxsize=None)
def pb_vcs_base_matrices(k: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Base matrices ``(B0, B1)`` of the (k, n)-PB-VCS, ``1`` = black subpixel.

    Both have shape ``(n, m)``. The arrays are read-only.
    """
    d = weight_class_differences(k, n)
    cols0: list[tuple[int, ...]] = []
    cols1: list[tuple[int, ...]] = []
    for w, dw in enumerate(d):
        if dw == 0:
            continue
        target = cols0 if dw > 0 else cols1
        for rows_black in combinations(range(n), w):
            column = tuple(1 if r in rows_black else 0 for r in range(n))
            target.extend([column] * abs(dw))
    b0 = np.array(cols0, dtype=np.uint8).T
    b1 = np.array(cols1, dtype=np.uint8).T
    assert b0.shape == b1.shape, (b0.shape, b1.shape)
    b0.setflags(write=False)
    b1.setflags(write=False)
    return b0, b1


def row_weight_range(k: int, n: int) -> tuple[int, int]:
    """Minimum and maximum number of black subpixels in a row of ``B0``/``B1``."""
    b0, b1 = pb_vcs_base_matrices(k, n)
    weights = np.concatenate([b0.sum(axis=1), b1.sum(axis=1)])
    return int(weights.min()), int(weights.max())


def _share_base_matrices(b0: np.ndarray, b1: np.ndarray, secret: np.ndarray, rng) -> np.ndarray:
    """Pick B0/B1 per pixel and permute its columns. Returns ``(n, P, m)`` of 0/1 (1 = black)."""
    P = secret.size
    m = b0.shape[1]
    chosen = np.where(secret[None, :, None], b1[:, None, :], b0[:, None, :])  # (n, P, m)
    return permute_columns(chosen, random_permutations(rng, P, m))


def black_bits_to_masks(bits: np.ndarray) -> np.ndarray:
    """1 = black -> mask K, 0 = white -> mask W."""
    return np.where(bits.astype(bool), colors.K, colors.W).astype(np.uint8)


class BWVCS(Scheme):
    """(k, n)-PB-VCS with noise-like black-and-white shares."""

    key = "vcs"
    title = "Black-and-white (k, n) perfect-black VCS (weight-class construction)"
    uses_covers = False

    def parameters(self) -> Parameters:
        m = pb_vcs_base_matrices(self.k, self.n)[0].shape[1]
        return Parameters(m=m, h=m, l=m - 1)

    def _generate(self, secret, covers, rng):
        b0, b1 = pb_vcs_base_matrices(self.k, self.n)
        return black_bits_to_masks(_share_base_matrices(b0, b1, secret, rng))


class BWEVCS(Scheme):
    """(k, n)-EVCS in black and white: every share shows its own cover image."""

    key = "evcs"
    title = "Black-and-white (k, n) EVCS with cover images (PB-VCS + cover block)"
    uses_covers = True

    @property
    def repetitions(self) -> int:
        """``d = nmax - nmin + 1`` copies of the cover block (always 1 here)."""
        lo, hi = row_weight_range(self.k, self.n)
        return hi - lo + 1

    def parameters(self) -> Parameters:
        mb = pb_vcs_base_matrices(self.k, self.n)[0].shape[1]
        lo, hi = row_weight_range(self.k, self.n)
        d = self.repetitions
        m = mb + self.n * d
        return Parameters(m=m, h=m, l=m - 1, hs=lo + self.n * d, ls=hi + (self.n - 1) * d)

    def _generate(self, secret, covers, rng):
        n, P = self.n, secret.size
        b0, b1 = pb_vcs_base_matrices(self.k, n)
        secret_bits = _share_base_matrices(b0, b1, secret, rng)
        # cover block: row i is black except column i, which shows the cover pixel
        eye = np.eye(n, dtype=bool)
        cover_bits = np.where(eye[:, None, :], covers[:, :, None], True)  # (n, P, n), True = black
        blocks = [secret_bits.astype(bool)] + [cover_bits] * self.repetitions
        bits = np.concatenate(blocks, axis=2)
        bits = permute_columns(bits, random_permutations(rng, P, bits.shape[2]))
        return black_bits_to_masks(bits)
