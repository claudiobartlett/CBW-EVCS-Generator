"""Common interface and helpers shared by all schemes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Parameters:
    """Theoretical parameters of a scheme, in the paper's notation.

    ``h``/``l`` are the blackness of a black/white secret pixel after stacking
    ``k`` shares (``h`` is a lower bound and ``l`` an upper bound, as in
    condition (C-1)). ``hs``/``ls`` are the blackness of a black/white cover
    pixel on a single share (condition (C-3)); they are ``None`` for schemes
    without cover images. ``avg_alpha_s`` is the paper's *average* shadow
    contrast (Eq. 14) where it differs from the worst case.
    """

    m: int
    h: int
    l: int  # noqa: E741 - paper notation
    hs: int | None = None
    ls: int | None = None
    avg_alpha_s: float | None = None
    avg_alpha: float | None = None

    @property
    def perfect_black(self) -> bool:
        return self.h == self.m

    @property
    def alpha(self) -> float:
        """Contrast of the reconstructed image, (h - l) / m."""
        return (self.h - self.l) / self.m

    @property
    def alpha_s(self) -> float | None:
        """Worst-case contrast of the cover image on a share, (hs - ls) / m."""
        if self.hs is None or self.ls is None:
            return None
        return (self.hs - self.ls) / self.m


class Scheme(ABC):
    """A (k, n) visual cryptography scheme working pixel by pixel.

    Subclasses implement :meth:`generate`, which shares a batch of ``P``
    secret pixels at once and returns an array of shape ``(n, P, m)`` holding
    the colour masks (see :mod:`cbw_evcs.colors`) of the ``m`` subpixels each
    participant receives for each secret pixel.
    """

    #: short identifier used on the command line
    key: str = ""
    #: human readable name, with the paper reference
    title: str = ""
    #: whether shares carry a cover image
    uses_covers: bool = True

    def __init__(self, k: int, n: int):
        if not 2 <= k <= n:
            raise ValueError(f"need 2 <= k <= n, got k={k}, n={n}")
        self.k = k
        self.n = n

    @property
    def m(self) -> int:
        return self.parameters().m

    @abstractmethod
    def parameters(self) -> Parameters:
        """Theoretical pixel expansion, blackness and contrast."""

    @abstractmethod
    def _generate(self, secret: np.ndarray, covers: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Implementation of :meth:`generate` with validated inputs."""

    def generate(
        self,
        secret: np.ndarray,
        covers: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Share ``P`` secret pixels.

        Parameters
        ----------
        secret:
            Boolean array of shape ``(P,)``; ``True`` means a black pixel.
        covers:
            Boolean array of shape ``(n, P)`` with the cover pixel of each
            share (``True`` = black). Required when :attr:`uses_covers`.
        rng:
            Source of randomness. A fresh unseeded generator if omitted.

        Returns
        -------
        Array of shape ``(n, P, m)`` with ``uint8`` colour masks.
        """
        secret = np.asarray(secret, dtype=bool).reshape(-1)
        rng = rng if rng is not None else np.random.default_rng()
        if self.uses_covers:
            if covers is None:
                raise ValueError(f"scheme {self.key!r} needs one cover image per share")
            covers = np.asarray(covers, dtype=bool).reshape(self.n, -1)
            if covers.shape[1] != secret.size:
                raise ValueError("covers and secret must have the same number of pixels")
        else:
            covers = np.zeros((self.n, secret.size), dtype=bool)
        out = self._generate(secret, covers, rng)
        assert out.shape == (self.n, secret.size, self.m), out.shape
        return out.astype(np.uint8, copy=False)

    def describe(self) -> str:
        p = self.parameters()
        lines = [
            f"{self.title}",
            f"  scheme key     : {self.key}",
            f"  (k, n)         : ({self.k}, {self.n})",
            f"  pixel expansion: m = {p.m}",
            f"  reconstructed  : h = {p.h}, l = {p.l}, alpha = {p.alpha:.4f}"
            + ("  (perfect black)" if p.perfect_black else ""),
        ]
        if p.avg_alpha is not None:
            lines.append(f"                   average alpha = {p.avg_alpha:.4f}")
        if p.hs is not None:
            lines.append(f"  shares (cover) : hs = {p.hs}, ls = {p.ls}, alpha_s = {p.alpha_s:.4f} (worst case)")
        if p.avg_alpha_s is not None:
            lines.append(f"                   average alpha_s = {p.avg_alpha_s:.4f}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(k={self.k}, n={self.n})"


# --------------------------------------------------------------------- helpers


def random_permutations(rng: np.random.Generator, count: int, m: int) -> np.ndarray:
    """``count`` independent random permutations of ``range(m)``, shape ``(count, m)``."""
    return np.argsort(rng.random((count, m)), axis=1)


def distinct_choices(rng: np.random.Generator, count: int, population: int, n: int) -> np.ndarray:
    """For each of ``count`` rows, ``n`` distinct indices from ``range(population)``.

    The result is a uniformly random ordered selection without replacement,
    which is how the paper picks ``a_1 in S(1), a_2 in S(2), ...``.
    """
    if n > population:
        raise ValueError(f"cannot choose {n} distinct elements out of {population}")
    return random_permutations(rng, count, population)[:, :n]


def permute_columns(shares: np.ndarray, perms: np.ndarray) -> np.ndarray:
    """Apply one column permutation per pixel, the same for every participant.

    ``shares`` has shape ``(n, P, m)`` and ``perms`` shape ``(P, m)``.
    """
    return np.take_along_axis(shares, perms[None, :, :], axis=2)


def ceil_log(base: int, value: int) -> int:
    """Smallest integer ``e`` with ``base ** e >= value``."""
    e, acc = 0, 1
    while acc < value:
        acc *= base
        e += 1
    return e
