"""Contrast, cover-image and security conditions for every scheme.

The contrast checks share thousands of random pixels and verify the worst
case blackness against the theoretical parameters. Security is checked
statistically: the distribution of what a forbidden set of participants sees
must be the same for black and white secret pixels.
"""

from itertools import combinations

import numpy as np
import pytest

from cbw_evcs import colors
from cbw_evcs.analysis import measure, total_variation, view_distribution
from cbw_evcs.schemes import CBW22, PBCBWKN, make_scheme

CASES = [
    ("vcs", 2, 2), ("vcs", 2, 4), ("vcs", 3, 4), ("vcs", 4, 4),
    ("evcs", 2, 2), ("evcs", 2, 3), ("evcs", 3, 3), ("evcs", 3, 4),
    ("cbw22-rgb", 2, 2), ("cbw22-rgbcmy", 2, 2),
    ("cbw22-rg", 2, 2), ("cbw22-rb", 2, 2), ("cbw22-gb", 2, 2),
    ("cbw22-cr", 2, 2), ("cbw22-mg", 2, 2), ("cbw22-yb", 2, 2),
    ("cbw-2n", 2, 2), ("cbw-2n", 2, 3), ("cbw-2n", 2, 4), ("cbw-2n", 2, 7),
    ("pb-cbw-2n", 2, 2), ("pb-cbw-2n", 2, 4), ("pb-cbw-2n", 2, 6),
    ("pb-cbw-kn", 2, 3), ("pb-cbw-kn", 3, 3), ("pb-cbw-kn", 3, 4),
    ("pb-cbw-kn", 3, 5), ("pb-cbw-kn", 4, 4), ("pb-cbw-kn", 4, 5),
]
IDS = [f"{key}-{k}of{n}" for key, k, n in CASES]


@pytest.mark.parametrize("key,k,n", CASES, ids=IDS)
def test_contrast_and_cover_conditions(key, k, n):
    """(C-1) and (C-3): measured blackness respects h, l, hs and ls."""
    scheme = make_scheme(key, k, n)
    p = scheme.parameters()
    rng = np.random.default_rng(1)
    for size in range(k, n + 1):  # k shares and more
        res = measure(scheme, pixels=3000, rng=rng, stack_size=size)
        assert res.h_min >= p.h, f"stack of {size}"
        assert res.l_max <= p.l, f"stack of {size}"
        assert res.h_min > res.l_max
    if scheme.uses_covers:
        res = measure(scheme, pixels=3000, rng=rng)
        assert res.hs_min >= p.hs
        assert res.ls_max <= p.ls
        assert res.hs_min > res.ls_max


@pytest.mark.parametrize("key,k,n", CASES, ids=IDS)
def test_stacked_shares_hide_the_covers(key, k, n):
    """Stacking k shares gives the same blackness whatever the cover pixels."""
    scheme = make_scheme(key, k, n)
    if not scheme.uses_covers:
        pytest.skip("no covers")
    rng = np.random.default_rng(2)
    P = 2000
    secret = rng.random(P) < 0.5
    for covers in (np.zeros((n, P), bool), np.ones((n, P), bool), rng.random((n, P)) < 0.5):
        shares = scheme.generate(secret, covers, rng)
        counts = colors.blackness(colors.stack(*shares[:k]))
        if scheme.parameters().perfect_black:
            assert np.all(counts[secret] == scheme.m)
            assert np.all(counts[~secret] == scheme.m - 1)


def _security_gap(scheme, participants, covers, samples, seed):
    rng = np.random.default_rng(seed)
    black = view_distribution(scheme, participants, True, covers, samples, rng)
    white = view_distribution(scheme, participants, False, covers, samples, rng)
    white2 = view_distribution(scheme, participants, False, covers, samples, rng)
    return total_variation(black, white), total_variation(white, white2)


SECURITY_CASES = [c for c in CASES if c[2] <= 4 and c[0] != "cbw-2n" or c == ("cbw-2n", 2, 4)]


@pytest.mark.parametrize("key,k,n", SECURITY_CASES, ids=[f"{a}-{b}of{c}" for a, b, c in SECURITY_CASES])
def test_security_condition(key, k, n):
    """(C-2): any k - 1 shares have the same distribution for black and white pixels.

    The distance between the black and white view distributions must be of
    the same size as the sampling noise between two white samples.
    """
    scheme = make_scheme(key, k, n)
    rng = np.random.default_rng(3)
    cover_patterns = [np.zeros(n, bool), np.ones(n, bool), rng.random(n) < 0.5]
    for covers in cover_patterns:
        for participants in list(combinations(range(n), k - 1))[:3]:
            gap, noise = _security_gap(scheme, participants, covers, 6000, seed=4)
            assert gap < 2 * noise + 0.02, (covers, participants, gap, noise)


class InsecureCBW22(CBW22):
    """Construction 2 with a careless partner choice: any colour stacking to black."""

    def _partner(self, a, rng):
        partners = {c: [d for d in range(1, 7) if c & d == 0] for c in range(1, 7)}
        return np.array([rng.choice(partners[int(x)]) for x in a], dtype=np.uint8)


def test_security_check_detects_a_leaky_scheme():
    """Negative control: the security test has the power to catch a real leak."""
    gap, noise = _security_gap(InsecureCBW22(2, 2, "rgbcmy"), (1,), np.zeros(2, bool), 6000, seed=5)
    assert gap > 2 * noise + 0.05


# --------------------------------------------------------------- paper tables

# Table 3, column #3 (k = 2 values are Construction 4, with Construction 5 in brackets)
TABLE_3_EVCS = {
    ("cbw-2n", 2, n): m for n, m in zip(range(2, 10), [2, 2, 4, 4, 4, 5, 5, 5])
} | {
    ("pb-cbw-2n", 2, n): m for n, m in zip(range(2, 10), [2, 2, 4, 4, 4, 6, 6, 6])
} | {
    ("pb-cbw-kn", 3, n): m for n, m in zip(range(3, 10), [4, 9, 12, 17, 27, 32, 40])
} | {
    ("pb-cbw-kn", n - 1, n): m for n, m in zip(range(4, 10), [9, 23, 50, 153, 357, 812])
} | {
    ("pb-cbw-kn", n, n): m for n, m in zip(range(3, 10), [4, 7, 14, 23, 58, 109, 218])
}
# Note: the paper lists m = 24 for the (6, 6) scheme, from a (6, 6)-CBW-VCS with
# 12 colour subpixels. The (6, 6)-PB-VCS has m_B = 32 and ceil(32 / 3) = 11, so
# the value consistent with the paper's own formula m = ceil(m_B/3) + ceil(n/3) * d
# is 11 + 2 * 6 = 23.


@pytest.mark.parametrize("case,m", sorted(TABLE_3_EVCS.items()))
def test_pixel_expansion_matches_table_3(case, m):
    assert make_scheme(*case).m == m


# Table 4: (black x white) subpixels per row after padding, and d
TABLE_4 = {
    (3, 3): (4, 2, 2), (3, 4): (6, 3, 3), (3, 5): (14, 4, 3), (3, 6): (22, 5, 4),
    (3, 7): (30, 6, 5),  # paper prints (33 x 6); m_B = 36 needs no padding (3, 8): (44, 7, 5), (3, 9): (58, 8, 6),
    (4, 5): (18, 9, 7), (5, 6): (41, 25, 14), (6, 7): (97, 65, 33),
    (4, 4): (5, 4, 2), (5, 5): (10, 8, 4), (6, 6): (17, 16, 6), (7, 7): (34, 32, 12),
}


@pytest.mark.parametrize("kn,expected", sorted(TABLE_4.items()))
def test_repetitions_match_table_4(kn, expected):
    s = PBCBWKN(*kn)
    black = s.base[0][0].sum() + s.padding
    white = 3 * s.colour_subpixels - black
    assert (black, white, s.d) == expected


# Table 5, column #3: reconstructed contrast and (average) shadow contrast
TABLE_5 = {
    ("pb-cbw-2n", 2, 2): (1 / 2, 1 / 2), ("pb-cbw-2n", 2, 3): (1 / 2, 1 / 2),
    ("pb-cbw-2n", 2, 4): (1 / 4, 1 / 4), ("pb-cbw-2n", 2, 5): (1 / 4, 1 / 4),
    ("pb-cbw-2n", 2, 6): (1 / 4, 1 / 4),
    ("pb-cbw-kn", 3, 3): (1 / 4, 1 / 2), ("pb-cbw-kn", 3, 4): (1 / 9, 1 / 3),
    ("pb-cbw-kn", 3, 5): (1 / 12, 1 / 4), ("pb-cbw-kn", 4, 4): (1 / 7, 2 / 7),
}


@pytest.mark.parametrize("case,expected", sorted(TABLE_5.items()))
def test_contrast_matches_table_5(case, expected):
    scheme = make_scheme(*case)
    p = scheme.parameters()
    alpha, alpha_s = expected
    assert p.alpha == pytest.approx(alpha)
    theory_s = p.avg_alpha_s if p.avg_alpha_s is not None else p.alpha_s
    assert theory_s == pytest.approx(alpha_s)
    measured = measure(scheme, pixels=6000, rng=np.random.default_rng(6))
    assert measured.avg_alpha == pytest.approx(alpha)
    assert measured.avg_alpha_s == pytest.approx(alpha_s, abs=0.02)


def test_construction_4_average_contrast_2_of_4():
    """Example 4: (2, 4) Construction 4 with the best possible string set.

    The paper reports 11/24, assuming two stacked strings differ in both
    positions with probability 5/6. With 4 strings of length 2 over {R,G,B}
    at least 2 of the 6 pairs share a position, so 4/6 is the best possible
    and the average contrast is 10/24.
    """
    scheme = make_scheme("cbw-2n", 2, 4)
    assert scheme.parameters().avg_alpha == pytest.approx(10 / 24)
    measured = measure(scheme, pixels=6000, rng=np.random.default_rng(7))
    assert measured.avg_alpha == pytest.approx(10 / 24, abs=0.01)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        make_scheme("cbw-2n", 3, 4)
    with pytest.raises(ValueError):
        make_scheme("cbw22-rgb", 2, 3)
    with pytest.raises(ValueError):
        make_scheme("vcs", 4, 3)
    with pytest.raises(ValueError):
        make_scheme("nope", 2, 2)
    with pytest.raises(ValueError):
        CBW22(2, 2, "RY")
