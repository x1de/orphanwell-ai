"""Hough-circle baseline for the well symbol, on the same tiles as the U-Net reader.

    python -m maps.hough                      # every sheet in data/maps/sheets.parquet
    python -m maps.hough --sheets PA_Warren_223604_1954_24000_geo

No model and no GPU, so it runs anywhere: it is the floor the U-Net must beat.

The oil and gas well symbol on the 1:24k sheets is an open circle about 10 px across
(2 m pixels) with a ring about 2 px wide, black, or purple where a photorevision added
later wells. A fixed-radius circular Hough transform finds it: every ink pixel votes for
the centres 3.5 to 5.5 px away (an FFT convolution of the ink mask with a ring), and
the vote is the inked fraction of that ring. Brown pixels (contours and their elevation
labels) are not ink. Four checks reject look-alikes:
  - hole (r < 2.5 px) mostly empty: filled building squares, dots, 'e', 'a';
  - gap (5.5 to 7 px) mostly empty: loops inside digits and words, which touch the
    next character;
  - halo (7 to 9.5 px) not crowded: text and dense linework;
  - every eighth of the ring inked: digit loops are taller than wide.
Local maxima are drawn as discs valued by their vote, so reader.find_symbols turns
them into rows exactly as for the U-Net: same tiles, same stitching, same columns, in
data/maps/symbols_hough.parquet.

Known misses: a symbol touching a road or other heavy line fails the gap check. Known
false hits: loops of large dark digits in elevation labels (votes above about 0.85).
"""

import argparse

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

from maps import reader

OUT = reader.DATA / "maps" / "symbols_hough.parquet"
INK = 100  # mean RGB below this is ink (black symbol lines are 0-80, paper 200+)
BROWN = 40  # red over blue by more than this, and red >= green: contours and their labels
PURPLE = 50  # red and blue over green: photorevision overprint, where later wells were added
RING, HOLE, GAP, HALO = (3.5, 5.5), (0.0, 2.5), (5.5, 7.0), (7.0, 9.5)  # px from the centre
MIN_VOTE, MAX_HOLE, MAX_GAP, MAX_HALO = 0.55, 0.15, 0.15, 0.35
SECTORS, MIN_SECTOR = 8, 0.2  # each eighth of the ring must be inked: a circle, not a '0'
DISC_R = 5  # drawn disc: area 81 px, above reader.MIN_AREA_PX
assert MIN_VOTE > reader.THRESHOLD, "discs below the reader's threshold would vanish"


def _annulus(r0: float, r1: float, k: int = 10, sector: int | None = None) -> np.ndarray:
    yy, xx = np.mgrid[-k : k + 1, -k : k + 1]
    d = np.hypot(yy, xx)
    m = (d >= r0) & (d < r1)
    if sector is not None:
        a = np.floor((np.arctan2(yy, xx) + np.pi) / (2 * np.pi) * SECTORS) % SECTORS
        m &= a == sector
    m = m.astype(np.float32)
    return m / m.sum()


KERNELS = {
    name: _annulus(*r) for name, r in (("ring", RING), ("hole", HOLE), ("gap", GAP), ("halo", HALO))
}
KERNELS |= {f"s{i}": _annulus(*RING, sector=i) for i in range(SECTORS)}
DISC = _annulus(0, DISC_R + 0.5, DISC_R) > 0


def votes(batch: np.ndarray) -> np.ndarray:
    """(n, h, w, 3) uint8 -> (n, h, w) ring vote, zero where any check fails."""
    rgb = batch.astype(np.int16)
    brown = (rgb[..., 0] >= rgb[..., 1]) & (rgb[..., 0] - rgb[..., 2] > BROWN)
    purple = (rgb[..., 0] - rgb[..., 1] > PURPLE) & (rgb[..., 2] - rgb[..., 1] > PURPLE // 2)
    ink = (((rgb.mean(-1) < INK) & ~brown) | purple).astype(np.float32)
    frac = {
        name: fftconvolve(ink, k[None], mode="same", axes=(1, 2)) for name, k in KERNELS.items()
    }
    sector = np.min([frac[f"s{i}"] for i in range(SECTORS)], axis=0)
    ok = (frac["hole"] <= MAX_HOLE) & (frac["gap"] <= MAX_GAP) & (frac["halo"] <= MAX_HALO)
    ok &= sector >= MIN_SECTOR
    return np.where(ok, frac["ring"], 0.0).clip(0, 1)


def predict(batch: np.ndarray) -> np.ndarray:
    """Same contract as the U-Net: (n, 256, 256, 3) uint8 -> (n, 256, 256) in 0-1."""
    v = votes(batch)
    peak = (v >= MIN_VOTE) & (v == ndimage.maximum_filter(v, size=(1, 7, 7)))
    return ndimage.grey_dilation(np.where(peak, v, 0.0), footprint=DISC[None])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", nargs="*", help="sheet names; default all in the index")
    reader.run(ap.parse_args().sheets, predict, OUT)


if __name__ == "__main__":
    main()
