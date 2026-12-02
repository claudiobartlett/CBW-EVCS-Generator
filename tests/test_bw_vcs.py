"""Exact checks of the black-and-white (k, n)-PB-VCS base matrices."""

from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from cbw_evcs.schemes.bw import pb_vcs_base_matrices, row_weight_range

SMALL = [(k, n) for n in range(2, 8) for k in range(2, n + 1)]


def column_multiset(matrix: np.ndarray) -> Counter:
    return Counter(map(tuple, matrix.T))


@pytest.mark.parametrize("k,n", SMALL)
def test_security_exact(k, n):
    """(V-2): every set of fewer than k rows looks the same in B0 and B1."""
    b0, b1 = pb_vcs_base_matrices(k, n)
    for size in range(1, k):
        for rows in combinations(range(n), size):
            assert column_multiset(b0[list(rows)]) == column_multiset(b1[list(rows)]), rows


@pytest.mark.parametrize("k,n", SMALL)
def test_contrast_exact(k, n):
    """(V-1) with perfect black: h = m and l = m - 1 for every qualified set."""
    b0, b1 = pb_vcs_base_matrices(k, n)
    m = b0.shape[1]
    for size in range(k, n + 1):
        for rows in combinations(range(n), size):
            or0 = b0[list(rows)].max(axis=0)
            or1 = b1[list(rows)].max(axis=0)
            assert or1.sum() == m  # black pixel: every subpixel black
            assert or0.sum() == m - 1  # white pixel: exactly one white subpixel


@pytest.mark.parametrize("k,n", SMALL)
def test_constant_row_weight(k, n):
    lo, hi = row_weight_range(k, n)
    assert lo == hi


# Table 3, column #1 of the paper: pixel expansion of the (k, n)-PB-VCS
TABLE_3_VCS = {
    (2, n): n for n in range(2, 10)
} | {
    (3, n): m for n, m in zip(range(3, 10), [4, 9, 16, 25, 36, 49, 64])
} | {
    (n - 1, n): m for n, m in zip(range(3, 10), [3, 9, 25, 65, 161, 385, 897])
} | {
    (n, n): 2 ** (n - 1) for n in range(2, 10)
}


@pytest.mark.parametrize("kn,m", sorted(TABLE_3_VCS.items()))
def test_pixel_expansion_matches_table_3(kn, m):
    b0, _ = pb_vcs_base_matrices(*kn)
    assert b0.shape[1] == m


def test_naor_shamir_3_of_3():
    """For (k, k) the construction is Naor-Shamir's even/odd matrices."""
    b0, b1 = pb_vcs_base_matrices(3, 3)
    assert sorted(b0.sum(axis=0)) == [0, 2, 2, 2]
    assert sorted(b1.sum(axis=0)) == [1, 1, 1, 3]
