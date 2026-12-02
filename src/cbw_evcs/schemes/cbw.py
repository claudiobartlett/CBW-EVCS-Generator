"""Colored-black-and-white extended schemes (CBW-EVCS) of Yang, Sun and Cai (2015).

All constructions follow Section 3 of the paper:

* :class:`CBW22` - Constructions 1, 2 and 3, the (2, 2)-CBW-EVCS with
  background colours {R, G, B}, {R, G, B, C, M, Y} or a pair {b1, b2}.
* :class:`CBW2N` - Construction 4, the (2, n)-CBW-EVCS.
* :class:`PBCBW2N` - Construction 5, the (2, n)-PB-CBW-EVCS.
* :class:`PBCBWKN` - Construction 6, the (k, n)-PB-CBW-EVCS.

Each pixel is the concatenation of a *secret block* (a CBW-VCS for the
secret pixel) and a *cover block* (shows the cover pixel on each share, and is
all black as soon as two shares are stacked). The columns of the whole pixel
are then permuted at random, the same permutation for every participant.
"""

from __future__ import annotations

import numpy as np

from .. import colors
from .base import (
    Parameters,
    Scheme,
    ceil_log,
    distinct_choices,
    permute_columns,
    random_permutations,
)
from .bw import pb_vcs_base_matrices, row_weight_range

PRIM = np.array(colors.PRIMARIES, dtype=np.uint8)

# ---------------------------------------------------------------- cover block


def one_colour_strings(length: int) -> np.ndarray:
    """The set S(1) of the cover matrix (Construction 4).

    All strings of ``length`` subpixels with exactly one primary colour and
    ``length - 1`` black subpixels; shape ``(3 * length, length)``.
    """
    out = np.zeros((3 * length, length), dtype=np.uint8)
    for pos in range(length):
        for j, col in enumerate(colors.PRIMARIES):
            out[3 * pos + j, pos] = col
    return out


def cover_block(covers: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cover matrix A^{c1...cn} of Fig. 3, for every pixel. Shape ``(n, P, ceil(n/3))``.

    Participant ``i`` receives a distinct one-colour string if ``c_i`` is
    white and an all-black string if ``c_i`` is black. Two distinct one-colour
    strings always stack to all black, so the block is black on any stack of
    two or more shares (Lemma 1).
    """
    n, P = covers.shape
    length = -(-n // 3)
    strings = one_colour_strings(length)
    idx = distinct_choices(rng, P, len(strings), n)  # (P, n)
    block = strings[idx.T]  # (n, P, length)
    return np.where(covers[:, :, None], colors.K, block).astype(np.uint8)


def _finish(blocks: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    pixel = np.concatenate(blocks, axis=2)
    return permute_columns(pixel, random_permutations(rng, pixel.shape[1], pixel.shape[2]))


# ---------------------------------------------------------------- Constructions 1-3


PALETTES = {
    "rgb": colors.PRIMARIES,  # Construction 1
    "rgbcmy": colors.PRIMARIES + colors.SECONDARIES,  # Construction 2
}
VALID_PAIRS = {"RG", "RB", "GB", "CR", "MG", "YB"}  # Construction 3


class CBW22(Scheme):
    """(2, 2)-CBW-EVCS, Constructions 1, 2 and 3 (``m = 2``).

    ``palette`` is ``"rgb"`` (Construction 1), ``"rgbcmy"`` (Construction 2)
    or a two-letter pair such as ``"RG"`` or ``"CR"`` (Construction 3).
    """

    uses_covers = True

    def __init__(self, k: int = 2, n: int = 2, palette: str = "rgb"):
        super().__init__(k, n)
        if (k, n) != (2, 2):
            raise ValueError("Constructions 1-3 are (2, 2) schemes")
        palette_key = palette.lower() if palette.lower() in PALETTES else palette.upper()
        if palette_key in PALETTES:
            self.colours = np.array(PALETTES[palette_key], dtype=np.uint8)
        elif palette_key in VALID_PAIRS or palette_key[::-1] in VALID_PAIRS:
            self.colours = np.array(colors.parse_colours(palette_key), dtype=np.uint8)
        else:
            raise ValueError(
                f"unknown palette {palette!r}; use rgb, rgbcmy or one of {sorted(VALID_PAIRS)}"
            )
        self.palette = palette_key
        construction = {"rgb": 1, "rgbcmy": 2}.get(palette_key, 3)
        self.key = {1: "cbw22-rgb", 2: "cbw22-rgbcmy", 3: f"cbw22-{palette_key.lower()}"}[construction]
        self.title = f"(2, 2)-CBW-EVCS with background colours {{{palette_key.upper()}}} (Construction {construction})"

    def parameters(self) -> Parameters:
        return Parameters(m=2, h=2, l=1, hs=1, ls=0)

    def _partner(self, a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """A colour that stacks with ``a`` to black, with a uniform marginal.

        * {R, G, B}: one of the two other primaries, uniformly (S(2) = S(1) - {a}).
        * {R, G, B, C, M, Y}: the complement of ``a`` (Eq. (3)). Choosing any
          colour that stacks to black would not be secure, because e.g. C
          has a single such partner (R) while R has three (G, B, C).
        * {b1, b2}: the other colour of the pair.
        """
        if self.palette == "rgb":
            idx = np.searchsorted(np.array([colors.B, colors.G, colors.R]), a)  # B->0, G->1, R->2
            order = np.array([colors.B, colors.G, colors.R], dtype=np.uint8)
            shift = rng.integers(1, 3, size=a.shape)
            return order[(idx + shift) % 3]
        if self.palette == "rgbcmy":
            return colors.W ^ a
        return np.where(a == self.colours[0], self.colours[1], self.colours[0]).astype(np.uint8)

    def _generate(self, secret, covers, rng):
        P = secret.size
        # secret column: a11 uniform; a21 = a11 (white) or a partner (black)
        a = self.colours[rng.integers(len(self.colours), size=P)]
        b = np.where(secret, self._partner(a, rng), a)
        # cover column: Cases 1-4 of Eq. (2)/(3)
        u = self.colours[rng.integers(len(self.colours), size=P)]
        v = self._partner(u, rng)
        c1, c2 = covers
        u = np.where(c1, colors.K, u)
        v = np.where(c2, colors.K, np.where(c1, self.colours[rng.integers(len(self.colours), size=P)], v))
        row1 = np.stack([a, u], axis=1)
        row2 = np.stack([b, v], axis=1)
        return _finish([np.stack([row1, row2])], rng)


# ---------------------------------------------------------------- Construction 4


class CBW2N(Scheme):
    """(2, n)-CBW-EVCS with background colours {R, G, B} (Construction 4).

    Secret block: De Prisco-De Santis (2, n)-CBW-VCS with strings of length
    ``ceil(log3 n)`` over {R, G, B}. As in Eq. (4), a fixed set of ``n``
    strings is chosen once from the ``3^m`` possible ones; then every
    participant gets the same random string of the set for a white pixel,
    and the ``n`` strings in random order for a black pixel.

    The paper allows *any* ``n`` strings. Two strings stack to as many black
    subpixels as positions in which they differ, so we pick the set greedily
    to maximise the total pairwise Hamming distance; this maximises the
    average contrast (see :func:`spread_strings`).
    """

    key = "cbw-2n"
    title = "(2, n)-CBW-EVCS with background colours {RGB} (Construction 4)"
    uses_covers = True

    def __init__(self, k: int, n: int):
        super().__init__(k, n)
        if k != 2:
            raise ValueError("Construction 4 is a (2, n) scheme")
        self.secret_len = max(1, ceil_log(3, n))
        self.cover_len = -(-n // 3)
        self.strings = spread_strings(n, self.secret_len)  # (n, m1) digits 0..2

    def pairwise_distances(self) -> np.ndarray:
        s = self.strings
        i, j = np.triu_indices(self.n, 1)
        return np.count_nonzero(s[i] != s[j], axis=1)

    def parameters(self) -> Parameters:
        m1, L = self.secret_len, self.cover_len
        dist = self.pairwise_distances()
        m = m1 + L
        # Eq. (5): h >= L + (fewest positions in which two strings differ)
        return Parameters(m=m, h=L + int(dist.min()), l=L, hs=L, ls=L - 1, avg_alpha=float(dist.mean()) / m)

    def _generate(self, secret, covers, rng):
        n, P = self.n, secret.size
        order = random_permutations(rng, P, n)  # black: the n strings, shuffled
        same = np.repeat(rng.integers(n, size=(P, 1)), n, axis=1)  # white: one string for all
        idx = np.where(secret[:, None], order, same).T  # (n, P)
        secret_block = PRIM[self.strings[idx]]  # (n, P, m1)
        return _finish([secret_block, cover_block(covers, rng)], rng)


def spread_strings(n: int, length: int) -> np.ndarray:
    """Choose ``n`` distinct strings over {0, 1, 2} of ``length`` far apart.

    Greedy: start from 00..0 and repeatedly add the string with the largest
    total Hamming distance to those already chosen (ties: smallest index).
    Returns an ``(n, length)`` array of digits.
    """
    population = np.array(
        [[(v // 3**p) % 3 for p in range(length)] for v in range(3**length)], dtype=np.uint8
    )
    if n > len(population):
        raise ValueError(f"cannot choose {n} strings of length {length}")
    chosen = [0]
    total = np.count_nonzero(population != population[0], axis=1)
    for _ in range(n - 1):
        score = total.astype(float)
        score[chosen] = -1
        best = int(np.argmax(score))
        chosen.append(best)
        total = total + np.count_nonzero(population != population[best], axis=1)
    return population[chosen]


# ---------------------------------------------------------------- Construction 5


class PBCBW2N(Scheme):
    """(2, n)-PB-CBW-EVCS with background colours {R, G, B} (Construction 5).

    Secret block: De Prisco-De Santis (2, n)-PB-CBW-VCS, using the same
    one-colour strings as the cover block. A white pixel gives everybody the
    same string; a black pixel gives ``n`` distinct strings, which stack to
    all black (perfect black).
    """

    key = "pb-cbw-2n"
    title = "(2, n)-PB-CBW-EVCS with background colours {RGB} (Construction 5)"
    uses_covers = True

    def __init__(self, k: int, n: int):
        super().__init__(k, n)
        if k != 2:
            raise ValueError("Construction 5 is a (2, n) scheme")
        self.length = -(-n // 3)

    def parameters(self) -> Parameters:
        L = self.length
        return Parameters(m=2 * L, h=2 * L, l=2 * L - 1, hs=2 * L - 1, ls=2 * L - 2)

    def _generate(self, secret, covers, rng):
        n, P = self.n, secret.size
        strings = one_colour_strings(self.length)
        distinct = distinct_choices(rng, P, len(strings), n)
        same = np.repeat(rng.integers(len(strings), size=(P, 1)), n, axis=1)
        idx = np.where(secret[:, None], distinct, same).T
        return _finish([strings[idx], cover_block(covers, rng)], rng)


# ---------------------------------------------------------------- Construction 6


def triples_to_colours(bits: np.ndarray) -> np.ndarray:
    """Group consecutive black/white subpixels in triples into one colour each.

    ``bits`` (``1`` = black) has a last axis of length ``3 * M``; a white
    subpixel in position 0/1/2 of a triple lets R/G/B through.
    """
    t = bits.reshape(*bits.shape[:-1], -1, 3)
    return (((1 - t[..., 0]) << 2) | ((1 - t[..., 1]) << 1) | (1 - t[..., 2])).astype(np.uint8)


class PBCBWKN(Scheme):
    """(k, n)-PB-CBW-EVCS (Construction 6).

    The secret block is De Prisco-De Santis's (k, n)-PB-CBW-VCS: take the
    base matrices of a (k, n)-PB-VCS (``m_B`` columns), add all-black columns
    up to a multiple of 3, permute the columns and turn every triple into a
    full-intensity colour. The cover block of Construction 4 is appended
    ``d = nmax - nmin + 1`` times, where ``nmax``/``nmin`` bound the number of
    black colour subpixels in a row of the secret block.

    The paper states the construction for ``2 < k``; it also works for
    ``k = 2`` and is allowed here.
    """

    key = "pb-cbw-kn"
    title = "(k, n)-PB-CBW-EVCS with background colours {RGBCMYW} (Construction 6)"
    uses_covers = True

    def __init__(self, k: int, n: int):
        super().__init__(k, n)
        self.base = pb_vcs_base_matrices(k, n)
        mb = self.base[0].shape[1]
        self.colour_subpixels = -(-mb // 3)  # ceil(m_B / 3)
        self.padding = 3 * self.colour_subpixels - mb
        self.cover_len = -(-n // 3)
        lo, hi = row_weight_range(k, n)
        if lo != hi:  # pragma: no cover - weight-class matrices have constant row weight
            raise AssertionError("expected constant row weight")
        r = lo + self.padding  # black B/W subpixels per row after padding
        M = self.colour_subpixels
        self.n_max = min(r // 3, M)
        self.n_min = max(0, r - 2 * M)
        self.d = self.n_max - self.n_min + 1

    def parameters(self) -> Parameters:
        M, L, d = self.colour_subpixels, self.cover_len, self.d
        m = M + L * d
        return Parameters(
            m=m,
            h=m,
            l=m - 1,
            hs=L * d + self.n_min,
            ls=L * d - d + self.n_max,
            avg_alpha_s=d / m,  # Eq. (14)
        )

    def _generate(self, secret, covers, rng):
        P = secret.size
        b0, b1 = self.base
        pad = np.ones((self.n, self.padding), dtype=np.uint8)
        b0 = np.concatenate([b0, pad], axis=1)
        b1 = np.concatenate([b1, pad], axis=1)
        bits = np.where(secret[None, :, None], b1[:, None, :], b0[:, None, :])
        bits = permute_columns(bits, random_permutations(rng, P, bits.shape[2]))
        secret_block = triples_to_colours(bits)
        cover_blocks = [cover_block(covers, rng) for _ in range(self.d)]
        return _finish([secret_block, *cover_blocks], rng)
