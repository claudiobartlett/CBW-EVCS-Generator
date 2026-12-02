"""End-to-end: share whole images, stack them, and recover secret and covers."""

from itertools import combinations

import numpy as np
import pytest
from PIL import Image

from cbw_evcs import colors, imaging
from cbw_evcs.cli import main
from cbw_evcs.schemes import make_scheme


@pytest.mark.parametrize("m,layout", [(1, (1, 1)), (2, (1, 2)), (4, (2, 2)), (6, (2, 3)), (7, (1, 7)), (12, (3, 4))])
def test_block_layout(m, layout):
    assert imaging.block_layout(m) == layout


def test_rgb_layout_round_trip():
    rng = np.random.default_rng(0)
    masks = rng.integers(0, 8, size=(5, 7, 6), dtype=np.uint8)
    info = imaging.ShareInfo("x", 2, 2, 1, 6, 2, 3, 3, 7, 5, 0, 0)
    rgb = imaging.masks_to_rgb(masks, (2, 3), scale=3)
    assert rgb.shape == (5 * 2 * 3, 7 * 3 * 3, 3)
    assert np.array_equal(imaging.rgb_to_masks(rgb, info), masks)


def _pattern(h, w, seed):
    return np.random.default_rng(seed).random((h, w)) < 0.5


@pytest.mark.parametrize("key,k,n", [
    ("vcs", 2, 3), ("evcs", 3, 3), ("cbw22-rgbcmy", 2, 2), ("cbw22-cr", 2, 2),
    ("cbw-2n", 2, 4), ("pb-cbw-2n", 2, 5), ("pb-cbw-kn", 3, 4),
])
def test_reconstruction_of_whole_images(key, k, n):
    """Every qualified stack decodes to the secret; each share decodes to its cover."""
    scheme = make_scheme(key, k, n)
    secret = _pattern(12, 15, 1)
    covers = [_pattern(12, 15, 10 + i) for i in range(n)]
    shares = imaging.encode(scheme, secret, covers if scheme.uses_covers else None,
                            np.random.default_rng(2), chunk=37)
    p = scheme.parameters()
    for subset in combinations(range(n), k):
        stacked = colors.stack(*shares[list(subset)])
        assert np.array_equal(imaging.decode(stacked, p.l), secret)
    if scheme.uses_covers:
        for i in range(n):
            assert np.array_equal(colors.blackness(shares[i]) > p.ls, covers[i])


def _save(path, black):
    imaging.bool_to_image(black).save(path)


def test_cli_share_and_stack(tmp_path, capsys):
    secret = imaging.text_image("EV", 30, 14)
    _save(tmp_path / "secret.png", secret)
    cover_args = []
    for i in range(3):
        _save(tmp_path / f"c{i}.png", imaging.text_image(f"S{i + 1}", 30, 14))
        cover_args += ["-c", str(tmp_path / f"c{i}.png")]
    out = tmp_path / "shares"
    assert main(["share", str(tmp_path / "secret.png"), "-k", "2", "-n", "3", *cover_args,
                 "-o", str(out), "--scale", "2", "--seed", "5"]) == 0
    shares = sorted(out.glob("share_*.png"))
    assert len(shares) == 3

    assert main(["stack", str(shares[0]), str(shares[2]), "-o", str(tmp_path / "st.png"),
                 "--decoded", str(tmp_path / "dec.png")]) == 0
    decoded = np.asarray(Image.open(tmp_path / "dec.png")) < 128
    assert np.array_equal(decoded, secret)

    # one share alone is not enough, and the tool says so
    assert main(["stack", str(shares[0]), "-o", str(tmp_path / "one.png")]) == 0
    assert "cannot be revealed" in capsys.readouterr().err


def test_cli_seed_is_reproducible(tmp_path):
    _save(tmp_path / "s.png", _pattern(6, 6, 3))
    for run in ("a", "b"):
        assert main(["share", str(tmp_path / "s.png"), "-k", "2", "-n", "2",
                     "-o", str(tmp_path / run), "--seed", "9"]) == 0
    a = np.asarray(Image.open(tmp_path / "a" / "share_1.png"))
    b = np.asarray(Image.open(tmp_path / "b" / "share_1.png"))
    assert np.array_equal(a, b)


def test_cli_requires_n_covers(tmp_path):
    _save(tmp_path / "s.png", _pattern(6, 6, 3))
    with pytest.raises(SystemExit):
        main(["share", str(tmp_path / "s.png"), "-k", "2", "-n", "3", "-c", str(tmp_path / "s.png")])


def test_cli_info(capsys):
    assert main(["info", "-k", "3", "-n", "3", "-s", "pb-cbw-kn", "--measure", "500", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "m = 4" in out and "measured" in out


def test_cli_demo(tmp_path):
    assert main(["demo", "-o", str(tmp_path), "--scale", "1"]) == 0
    assert (tmp_path / "pb-cbw-kn_3of3" / "decoded_1+2+3.png").exists()
