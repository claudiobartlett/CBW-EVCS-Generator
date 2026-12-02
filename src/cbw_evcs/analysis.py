"""Empirical checks of the contrast, cover-image and security conditions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from . import colors
from .schemes.base import Scheme


@dataclass
class Measurement:
    """Blackness observed over many randomly shared pixels."""

    m: int
    h_min: int  # least black subpixels of a black secret pixel, k shares stacked
    l_max: int  # most black subpixels of a white secret pixel, k shares stacked
    h_avg: float
    l_avg: float
    hs_min: int | None = None  # least black subpixels of a black cover pixel, one share
    ls_max: int | None = None
    hs_avg: float | None = None
    ls_avg: float | None = None

    @property
    def alpha(self) -> float:
        return (self.h_min - self.l_max) / self.m

    @property
    def avg_alpha(self) -> float:
        return (self.h_avg - self.l_avg) / self.m

    @property
    def alpha_s(self) -> float | None:
        if self.hs_min is None:
            return None
        return (self.hs_min - self.ls_max) / self.m

    @property
    def avg_alpha_s(self) -> float | None:
        if self.hs_avg is None:
            return None
        return (self.hs_avg - self.ls_avg) / self.m


def measure(
    scheme: Scheme,
    pixels: int = 20000,
    rng: np.random.Generator | None = None,
    stack_size: int | None = None,
) -> Measurement:
    """Share random pixels and measure blackness.

    Every qualified subset of ``stack_size`` participants (default ``k``) is
    stacked. Secret and cover pixels are drawn uniformly at random.
    """
    rng = rng if rng is not None else np.random.default_rng()
    size = stack_size or scheme.k
    secret = rng.random(pixels) < 0.5
    covers = rng.random((scheme.n, pixels)) < 0.5
    shares = scheme.generate(secret, covers, rng)

    black_counts, white_counts = [], []
    for subset in combinations(range(scheme.n), size):
        counts = colors.blackness(colors.stack(*shares[list(subset)]))
        black_counts.append(counts[secret])
        white_counts.append(counts[~secret])
    black = np.concatenate(black_counts)
    white = np.concatenate(white_counts)
    result = Measurement(
        m=scheme.m,
        h_min=int(black.min()),
        l_max=int(white.max()),
        h_avg=float(black.mean()),
        l_avg=float(white.mean()),
    )
    if scheme.uses_covers:
        single = colors.blackness(shares)  # (n, P)
        result.hs_min = int(single[covers].min())
        result.ls_max = int(single[~covers].max())
        result.hs_avg = float(single[covers].mean())
        result.ls_avg = float(single[~covers].mean())
    return result


def view_distribution(
    scheme: Scheme,
    participants: tuple[int, ...],
    secret_value: bool,
    covers: np.ndarray,
    samples: int,
    rng: np.random.Generator,
) -> Counter:
    """Distribution of what ``participants`` see for one secret pixel value.

    The view is the matrix of their rows up to a permutation of columns
    (the collection D(A | X) of condition (C-2)), encoded as a sorted tuple
    of columns. ``covers`` is a length-``n`` boolean vector held fixed.
    """
    secret = np.full(samples, secret_value)
    cover_grid = np.repeat(np.asarray(covers, dtype=bool)[:, None], samples, axis=1)
    shares = scheme.generate(secret, cover_grid, rng)[list(participants)]  # (|X|, P, m)
    views = Counter()
    for p in range(samples):
        cols = tuple(sorted(map(tuple, shares[:, p, :].T)))
        views[cols] += 1
    return views


def total_variation(a: Counter, b: Counter) -> float:
    """Total variation distance between two empirical distributions."""
    na, nb = sum(a.values()), sum(b.values())
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in keys)
