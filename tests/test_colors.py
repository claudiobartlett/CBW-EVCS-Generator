"""The colour model reproduces the paper's stacking table (Table 1.2)."""

import numpy as np
import pytest

from cbw_evcs import colors
from cbw_evcs.colors import B, C, G, K, M, R, W, Y

# A selection of entries of Table 1.2
TABLE_1_2 = [
    (R, G, K), (R, B, K), (G, B, K),
    (R, C, K), (G, M, K), (B, Y, K),
    (C, M, B), (C, Y, G), (M, Y, R),
    (R, M, R), (G, C, G), (B, M, B),
    (W, Y, Y), (K, W, K), (W, W, W),
]


@pytest.mark.parametrize("a,b,expected", TABLE_1_2)
def test_stacking_table(a, b, expected):
    assert colors.stack(np.array([a]), np.array([b]))[0] == expected
    assert colors.stack(np.array([b]), np.array([a]))[0] == expected


def test_complements():
    assert colors.complement(R) == C
    assert colors.complement(G) == M
    assert colors.complement(B) == Y
    for c in range(8):
        assert colors.stack(np.array([c]), np.array([colors.complement(c)]))[0] == K


def test_rgb_round_trip():
    masks = np.arange(8, dtype=np.uint8).reshape(2, 4)
    assert np.array_equal(colors.from_rgb(colors.to_rgb(masks)), masks)


def test_parse_colours():
    assert colors.parse_colours("cr") == (C, R)
    with pytest.raises(ValueError):
        colors.parse_colours("RX")
