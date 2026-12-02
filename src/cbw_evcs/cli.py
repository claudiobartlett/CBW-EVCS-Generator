"""Command line interface: ``cbw-evcs share | stack | info | demo``."""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__, imaging
from .analysis import measure
from .imaging import ShareInfo
from .schemes import SCHEMES, Scheme, default_scheme_key, make_scheme


def _build_scheme(key: str, k: int, n: int, pair: str, with_covers: bool) -> Scheme:
    if key == "auto":
        key = default_scheme_key(k, n, with_covers)
    return make_scheme(key, k, n, pair=pair)


def share_images(
    scheme: Scheme,
    secret: np.ndarray,
    covers: list[np.ndarray] | None,
    out_dir: Path,
    scale: int = 1,
    seed: int | None = None,
    prefix: str = "share",
) -> list[Path]:
    """Share ``secret`` and write one PNG per participant. Returns the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    masks = imaging.encode(scheme, secret, covers, rng)
    layout = imaging.block_layout(scheme.m)
    p = scheme.parameters()
    paths = []
    for i in range(scheme.n):
        info = ShareInfo(
            scheme=scheme.key, k=scheme.k, n=scheme.n, index=i + 1, m=scheme.m,
            rows=layout[0], cols=layout[1], scale=scale,
            width=secret.shape[1], height=secret.shape[0], h=p.h, l=p.l,
        )
        path = out_dir / f"{prefix}_{i + 1}.png"
        imaging.save_share(path, imaging.masks_to_rgb(masks[i], layout, scale), info)
        paths.append(path)
    return paths


def stack_files(paths: list[Path], output: Path, decoded: Path | None = None) -> list[str]:
    """Stack share PNGs. Returns a list of warnings for the user."""
    warnings: list[str] = []
    loaded = [imaging.load_share(p) for p in paths]
    rgb = imaging.stack_rgb([im for im, _ in loaded])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(output)

    infos = [info for _, info in loaded]
    if any(info is None for info in infos):
        warnings.append("some shares have no metadata; cannot check them or decode")
        if decoded is not None:
            raise SystemExit("error: --decoded needs shares written by `cbw-evcs share`")
        return warnings
    first = infos[0]
    for info in infos[1:]:
        if (info.scheme, info.k, info.n, info.m) != (first.scheme, first.k, first.n, first.m):
            warnings.append("shares come from different schemes; the result is meaningless")
    indices = [info.index for info in infos]
    if len(set(indices)) != len(indices):
        warnings.append("the same share was given more than once")
    if len(set(indices)) < first.k:
        warnings.append(
            f"only {len(set(indices))} distinct share(s) of a ({first.k},{first.n}) scheme: "
            "the secret cannot be revealed"
        )
    if decoded is not None:
        masks = imaging.rgb_to_masks(rgb, first)
        black = imaging.decode(masks, first.l)
        decoded.parent.mkdir(parents=True, exist_ok=True)
        imaging.bool_to_image(black).save(decoded)
    return warnings


# ---------------------------------------------------------------- commands


def cmd_share(args: argparse.Namespace) -> int:
    size = imaging.fit_width(args.secret, args.width) if args.width else None
    secret = imaging.load_binary(args.secret, size, args.threshold, args.invert)
    covers = None
    if args.cover:
        if len(args.cover) != args.n:
            raise SystemExit(f"error: give exactly n = {args.n} cover images (got {len(args.cover)})")
        size_wh = (secret.shape[1], secret.shape[0])
        covers = [imaging.load_binary(c, size_wh, args.threshold, args.invert) for c in args.cover]
    scheme = _build_scheme(args.scheme, args.k, args.n, args.pair, covers is not None)
    if scheme.uses_covers and covers is None:
        raise SystemExit(f"error: scheme {scheme.key!r} needs --cover for each of the {args.n} shares")
    if not scheme.uses_covers and covers is not None:
        print(f"note: scheme {scheme.key!r} has noise-like shares; the covers are ignored")
        covers = None
    paths = share_images(scheme, secret, covers, Path(args.output), args.scale, args.seed, args.prefix)
    print(scheme.describe())
    print(f"  secret size    : {secret.shape[1]} x {secret.shape[0]} px")
    print(f"  share size     : {Image.open(paths[0]).size[0]} x {Image.open(paths[0]).size[1]} px")
    for p in paths:
        print(f"  wrote {p}")
    return 0


def cmd_stack(args: argparse.Namespace) -> int:
    warnings = stack_files([Path(p) for p in args.shares], Path(args.output),
                           Path(args.decoded) if args.decoded else None)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(f"wrote {args.output}")
    if args.decoded:
        print(f"wrote {args.decoded}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    keys = list(SCHEMES) if args.scheme == "all" else [args.scheme]
    for key in keys:
        try:
            scheme = _build_scheme(key, args.k, args.n, args.pair, True)
        except ValueError as exc:
            if args.scheme != "all":
                raise SystemExit(f"error: {exc}") from None
            continue
        print(scheme.describe())
        if args.measure:
            res = measure(scheme, args.measure, np.random.default_rng(args.seed))
            print(f"  measured       : h_min = {res.h_min}, l_max = {res.l_max}, "
                  f"avg alpha = {res.avg_alpha:.4f}")
            if res.hs_min is not None:
                print(f"                   hs_min = {res.hs_min}, ls_max = {res.ls_max}, "
                      f"avg alpha_s = {res.avg_alpha_s:.4f}")
        print()
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out = Path(args.output)
    width, height = 96, 32
    secret = imaging.text_image("EVCS", width, height)
    runs = [("vcs", 2, 2), ("evcs", 2, 3), ("cbw22-rgb", 2, 2), ("cbw22-rgbcmy", 2, 2),
            ("cbw-2n", 2, 4), ("pb-cbw-2n", 2, 4), ("pb-cbw-kn", 3, 3)]
    out.mkdir(parents=True, exist_ok=True)
    imaging.bool_to_image(secret, 4).save(out / "secret.png")
    for key, k, n in runs:
        scheme = make_scheme(key, k, n)
        covers = [imaging.text_image(f"S{i + 1}", width, height) for i in range(n)]
        folder = out / f"{key}_{k}of{n}"
        paths = share_images(scheme, secret, covers if scheme.uses_covers else None,
                             folder, args.scale, args.seed)
        for subset in combinations(range(n), k):
            name = "+".join(str(i + 1) for i in subset)
            stack_files([paths[i] for i in subset], folder / f"stack_{name}.png",
                        folder / f"decoded_{name}.png")
        print(f"{scheme.title}: m = {scheme.m} -> {folder}")
    return 0


# ---------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cbw-evcs",
        description="Extended visual cryptography for black-and-white secrets "
        "(Yang, Sun and Cai, TCS 2015).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    scheme_help = "scheme to use: auto, " + ", ".join(SCHEMES)

    p = sub.add_parser("share", help="split a secret image into n shares",
                       formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="schemes:\n" + "\n".join(f"  {k:13s} {v}" for k, v in SCHEMES.items()))
    p.add_argument("secret", help="secret image (dark pixels are black)")
    p.add_argument("-k", type=int, required=True, help="threshold: shares needed to reveal")
    p.add_argument("-n", type=int, required=True, help="number of shares")
    p.add_argument("-c", "--cover", action="append", metavar="IMAGE",
                   help="cover image for the next share (repeat n times)")
    p.add_argument("-s", "--scheme", default="auto", help=scheme_help)
    p.add_argument("--pair", default="RG", help="colour pair for cbw22-pair: RG RB GB CR MG YB")
    p.add_argument("-o", "--output", default="shares", help="output folder (default: shares)")
    p.add_argument("--prefix", default="share", help="file name prefix (default: share)")
    p.add_argument("--width", type=int, help="resize the secret to this width first")
    p.add_argument("--scale", type=int, default=1, help="output pixels per subpixel (default 1)")
    p.add_argument("--threshold", type=int, default=128, help="binarisation threshold 0-255")
    p.add_argument("--invert", action="store_true", help="treat light pixels as black")
    p.add_argument("--seed", type=int, help="random seed, for reproducible shares")
    p.set_defaults(func=cmd_share)

    p = sub.add_parser("stack", help="stack share images like transparencies")
    p.add_argument("shares", nargs="+", help="share PNG files")
    p.add_argument("-o", "--output", default="stacked.png", help="stacked image (default stacked.png)")
    p.add_argument("--decoded", help="also write a one-pixel-per-secret-pixel decoded image")
    p.set_defaults(func=cmd_stack)

    p = sub.add_parser("info", help="print the parameters of a scheme")
    p.add_argument("-k", type=int, required=True)
    p.add_argument("-n", type=int, required=True)
    p.add_argument("-s", "--scheme", default="all", help="scheme key, auto, or all (default)")
    p.add_argument("--pair", default="RG")
    p.add_argument("--measure", type=int, metavar="PIXELS",
                   help="also measure blackness empirically on this many random pixels")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("demo", help="run every scheme on a sample text image")
    p.add_argument("-o", "--output", default="demo_output")
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--seed", type=int, default=2015)
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
