"""Extended visual cryptography for black-and-white secret images.

Proof-of-concept implementation of

    C.-N. Yang, L.-Z. Sun, S.-R. Cai, "Extended color visual cryptography for
    black and white secret image", Theoretical Computer Science, 2015.

Quick start::

    import numpy as np
    from cbw_evcs import make_scheme, colors

    scheme = make_scheme("pb-cbw-kn", k=3, n=3)
    secret = np.array([True, False])               # one black, one white pixel
    covers = np.array([[True, False]] * 3)         # cover pixel of each share
    shares = scheme.generate(secret, covers)       # (n, P, m) colour masks
    stacked = colors.stack(*shares)
    print(colors.blackness(stacked))               # [m, m - 1]
"""

__version__ = "1.0.0"

from . import colors  # noqa: E402
from .schemes import SCHEMES, Parameters, Scheme, make_scheme  # noqa: E402

__all__ = ["SCHEMES", "Parameters", "Scheme", "__version__", "colors", "make_scheme"]
