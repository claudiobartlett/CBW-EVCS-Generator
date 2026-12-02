"""All available schemes and a factory to build them by key."""

from __future__ import annotations

from .base import Parameters, Scheme
from .bw import BWEVCS, BWVCS, pb_vcs_base_matrices
from .cbw import CBW2N, CBW22, PBCBW2N, PBCBWKN

#: scheme key -> short description, used by the CLI
SCHEMES: dict[str, str] = {
    "vcs": "black-and-white (k,n) perfect-black VCS, noise-like shares (no covers)",
    "evcs": "black-and-white (k,n) EVCS, each share shows its cover",
    "cbw22-rgb": "(2,2)-CBW-EVCS, colours {R,G,B} (Construction 1)",
    "cbw22-rgbcmy": "(2,2)-CBW-EVCS, colours {R,G,B,C,M,Y} (Construction 2)",
    "cbw22-pair": "(2,2)-CBW-EVCS, two colours, see --pair (Construction 3)",
    "cbw-2n": "(2,n)-CBW-EVCS, colours {R,G,B} (Construction 4)",
    "pb-cbw-2n": "(2,n)-PB-CBW-EVCS, perfect black (Construction 5)",
    "pb-cbw-kn": "(k,n)-PB-CBW-EVCS, perfect black, any k (Construction 6)",
}


def default_scheme_key(k: int, n: int, with_covers: bool) -> str:
    """Scheme picked by ``--scheme auto``."""
    if not with_covers:
        return "vcs"
    if (k, n) == (2, 2):
        return "cbw22-rgbcmy"
    if k == 2:
        return "pb-cbw-2n"
    return "pb-cbw-kn"


def make_scheme(key: str, k: int, n: int, pair: str = "RG") -> Scheme:
    """Build a scheme from its key (see :data:`SCHEMES`)."""
    if key == "vcs":
        return BWVCS(k, n)
    if key == "evcs":
        return BWEVCS(k, n)
    if key == "cbw22-rgb":
        return CBW22(k, n, "rgb")
    if key == "cbw22-rgbcmy":
        return CBW22(k, n, "rgbcmy")
    if key == "cbw22-pair" or key.startswith("cbw22-"):
        return CBW22(k, n, pair if key == "cbw22-pair" else key.split("-", 1)[1])
    if key == "cbw-2n":
        return CBW2N(k, n)
    if key == "pb-cbw-2n":
        return PBCBW2N(k, n)
    if key == "pb-cbw-kn":
        return PBCBWKN(k, n)
    raise ValueError(f"unknown scheme {key!r}; choose from {', '.join(SCHEMES)}")


__all__ = [
    "BWEVCS",
    "BWVCS",
    "CBW22",
    "CBW2N",
    "PBCBW2N",
    "PBCBWKN",
    "Parameters",
    "SCHEMES",
    "Scheme",
    "default_scheme_key",
    "make_scheme",
    "pb_vcs_base_matrices",
]
