# CBW-EVCS Generator

A proof-of-concept tool for **extended visual cryptography** on black-and-white
secret images. It implements the schemes of

> C.-N. Yang, L.-Z. Sun, S.-R. Cai. *Extended color visual cryptography for black
> and white secret image.* Theoretical Computer Science, 2015.
> doi:10.1016/j.tcs.2015.09.016

together with the classic black-and-white schemes they build on. A secret image
is split into `n` shares. Any `k` of them, printed on transparencies and stacked,
reveal the secret. Fewer than `k` reveal nothing. In the extended schemes, each
share also shows its own innocent-looking **cover image**.

## Schemes

| key            | scheme                                                   | paper            | covers |
|----------------|----------------------------------------------------------|------------------|--------|
| `vcs`          | black-and-white (k, n) perfect-black VCS                 | building block   | no     |
| `evcs`         | black-and-white (k, n) EVCS                              | see assumptions  | yes    |
| `cbw22-rgb`    | (2, 2)-CBW-EVCS, background colours {R, G, B}            | Construction 1   | yes    |
| `cbw22-rgbcmy` | (2, 2)-CBW-EVCS, background colours {R, G, B, C, M, Y}   | Construction 2   | yes    |
| `cbw22-pair`   | (2, 2)-CBW-EVCS, two colours (`--pair RG/RB/GB/CR/MG/YB`)| Construction 3   | yes    |
| `cbw-2n`       | (2, n)-CBW-EVCS                                          | Construction 4   | yes    |
| `pb-cbw-2n`    | (2, n)-PB-CBW-EVCS (perfect black)                       | Construction 5   | yes    |
| `pb-cbw-kn`    | (k, n)-PB-CBW-EVCS (perfect black, any k)                | Construction 6   | yes    |

`--scheme auto` (the default) picks `vcs` without covers. With covers it picks
`cbw22-rgbcmy` for (2, 2), `pb-cbw-2n` for (2, n) and `pb-cbw-kn` otherwise.

## Installation

Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

Or, without installing the package: `pip install -r requirements-dev.txt`, then
run it with `python -m cbw_evcs` from the `src` folder (or with `PYTHONPATH=src`).

## Usage

Split a secret among 3 participants with threshold 2, each share with its own cover:

```powershell
cbw-evcs share secret.png -k 2 -n 3 -c cover1.png -c cover2.png -c cover3.png -o shares --scale 4
```

Stack shares like transparencies. `--decoded` also writes the secret recovered
pixel by pixel, which is a computer-aided check:

```powershell
cbw-evcs stack shares/share_1.png shares/share_3.png -o stacked.png --decoded decoded.png
```

Other commands:

```powershell
cbw-evcs info -k 3 -n 5                   # parameters of every scheme for (3, 5)
cbw-evcs info -k 2 -n 4 -s cbw-2n --measure 20000   # and measure them empirically
cbw-evcs demo -o demo_output              # run every scheme on a sample "EVCS" image
```

Useful `share` options: `--scheme`, `--width` (resize the secret first),
`--scale` (output pixels per subpixel), `--threshold` and `--invert`
(binarisation), and `--seed` (reproducible shares).

Covers are resized to the size of the secret. Every share PNG stores its
parameters in a text chunk, so `stack` can warn about mixed or insufficient
shares and decode the result.

## How it works

* **Colour model** ([`colors.py`](src/cbw_evcs/colors.py)). A subpixel is a 3-bit
  mask of the primaries it lets through (R = 4, G = 2, B = 1). Stacking is a
  bitwise AND, which reproduces Table 1.2 of the paper. For example, R + G is
  black and C + Y is G. Black-and-white schemes use only 0 (black) and 7 (white).
  In CBW schemes, every non-black subpixel counts as white.
* **Schemes** ([`schemes/`](src/cbw_evcs/schemes)). Each scheme shares a batch of
  pixels at once and returns an `(n, pixels, m)` array of masks. Each pixel is a
  *secret block* (a VCS or CBW-VCS for the secret pixel) followed by a *cover
  block*. The cover block shows the cover pixel on one share and turns all black
  as soon as two shares are stacked. The columns are then permuted at random,
  with the same permutation for every participant.
* **Images** ([`imaging.py`](src/cbw_evcs/imaging.py)). The `m` subpixels of each
  secret pixel are laid out as the most square `rows x cols` block.
* **Analysis** ([`analysis.py`](src/cbw_evcs/analysis.py)). Measures blackness and
  contrast empirically, and compares what forbidden sets see.

## Tests

```powershell
python -m pytest
```

The suite has about 260 tests and runs in roughly 30 seconds. It checks:

* **Security (C-2)**
  * Exact check for the black-and-white base matrices: every set of fewer than
    `k` rows has identical column multisets for black and white pixels.
  * Statistical check for every scheme: what `k - 1` shares see has the same
    distribution for black and white pixels, under several cover patterns.
  * A negative control: the statistical check catches a deliberately leaky
    variant of Construction 2.
* **Contrast (C-1)**: for every qualified stack (`k` shares and more), the
  blackness of black and white pixels respects `h` and `l`. Perfect-black
  schemes give exactly `m` and `m - 1`.
* **Cover images (C-3)**: each single share respects `hs` and `ls`, and the covers
  vanish once `k` shares are stacked.
* **Reconstruction**: whole images are shared and stacked. Every qualified stack
  decodes to the secret, and every share decodes to its cover.
* **The paper's numbers**: pixel expansions (Table 3), `d` (Table 4) and
  contrasts (Table 5).
* **CLI**: `share`, `stack`, `info` and `demo`, end to end.

## Assumptions and interpretation choices

The paper leaves some details open. These are the choices made here:

1. **The (k, n)-PB-VCS building block.** Construction 6 needs "the" (k, n)-PB-VCS,
   but the paper gives no base matrices. We use a *weight-class* construction: the
   base matrices contain every column of weight `w` a fixed number of times, and
   the counts solve the security equations (see the [`bw.py`](src/cbw_evcs/schemes/bw.py)
   docstring). It is perfect black with `l = m - 1`. For (k, k) it is Naor and
   Shamir's scheme. Its pixel expansion matches Table 3, column #1, for every
   (2, n), (3, n), (n-1, n) and (n, n) up to n = 9, and its row weights match
   Table 4.
2. **Black-and-white EVCS.** The scope asks for a black-and-white EVCS with
   covers, which the paper only mentions (Ateniese et al.). We build it with
   the paper's own recipe in black and white: PB-VCS plus a cover block of `n`
   subpixels. Row `i` of the block is black except subpixel `i`, which shows
   cover pixel `c_i`. The block is repeated `d = nmax - nmin + 1` times, which is
   always 1 here. For (2, 2) this gives the same parameters as the (2, 2)-EVCS
   quoted in Section 4.2 (`m = 4`). It is not Ateniese et al.'s optimal general
   construction.
3. **Construction 2 partner colour.** For a black pixel, the second share gets the
   *complement* of the first colour (R and C, G and M, B and Y), following
   Eq. (3). Picking any colour that stacks to black would leak the secret. C has
   only one such partner (R), while R has three (G, B, C), so the colour
   distributions would differ. The negative-control test shows this leak.
4. **Construction 4 string set.** The paper lets you choose "any n" strings of
   length `ceil(log3 n)`. We fix the set once per scheme and choose it greedily
   to maximise pairwise Hamming distance, which maximises the average contrast.
5. **Construction 6 details.**
   * The cover block is repeated `d` times, with independent draws each time.
   * `nmax` and `nmin` come from the row weight `r` after padding to `3M`
     subpixels: `nmax = floor(r / 3)` and `nmin = max(0, r - 2M)`.
   * The paper states the construction for `k > 2`. It also works for `k = 2`,
     so the tool allows it.
6. **Cover block draws.** In Constructions 4, 5 and 6, each pixel gets `n`
   distinct one-colour strings drawn at random from all `3 * ceil(n/3)` of them.
   The paper first chooses a subset, but any two distinct one-colour strings
   stack to black, so this does not change contrast or security.
7. **Column permutation.** Each pixel gets a fresh random permutation of all `m`
   columns, the same for every participant (the "collection" of the paper).
8. **Binarisation.** Input images are converted to grey and thresholded at 128.
   Dark is black, and transparency counts as white. Covers are resized with
   nearest-neighbour sampling.

## Discrepancies found in the paper

The PDF's mathematical symbols are partly lost in text extraction, so the
constructions were reconstructed from the equations and the worked examples.
While checking the paper's tables, three values did not hold up:

* **Example 4 / Experiment 3.** The paper gives an average contrast of 11/24 for
  the (2, 4)-CBW-EVCS, assuming two stacked strings differ in both positions with
  probability 5/6. With 4 strings of length 2 over {R, G, B}, at least 2 of the
  6 pairs share a position, so the best possible average is **10/24**. The tool
  achieves this (`test_construction_4_average_contrast_2_of_4`).
* **Table 3, (6, 6).** The paper lists `m = 24`, from a CBW-VCS with 12 colour
  subpixels. The (6, 6)-PB-VCS has `m_B = 32`, and `ceil(32/3) = 11`, so the
  paper's own formula gives **m = 23**.
* **Table 4, (3, 7).** The paper lists `(33 x 6)`. Since `m_B = 36` needs no
  padding, the correct value is **(30 x 6)**. The value of `d = 5` is unchanged.

## Project layout

```
src/cbw_evcs/
    colors.py        colour masks, stacking (Table 1.2)
    schemes/
        base.py      Scheme interface, Parameters, permutation helpers
        bw.py        black-and-white PB-VCS and EVCS
        cbw.py       Constructions 1-6 of the paper
    imaging.py       image I/O, subpixel layout, stacking, decoding
    analysis.py      empirical contrast and security measurements
    cli.py           command line interface
tests/               pytest suite
```
