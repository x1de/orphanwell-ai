"""Flat-pad candidates: stage one of the LiDAR detector. No training (ADR 0007).

A drilled well sits on a small levelled pad. Averaged over the validation-block DEP
wells, the slope channel dips in a disc about 5 m across, centred on the well. This
filter scores each pixel by mean slope in an 8-14 m ring minus mean slope in a 4 m disc,
so its peaks are small flat spots set in sloped ground. The verifier (lidar.verify)
then sorts real pads from look-alikes such as road turnouts and stream benches.
"""

import numpy as np
from scipy.ndimage import convolve

from lidar.metrics import find_peaks

DISC_PX, RING_PX = 4, (8, 14)
MIN_PAD = 0.03  # keeps ~30-40 candidates per 256 m chip, enough for 0.82 recall at 30 m


def _ring(r0: int, r1: int) -> np.ndarray:
    yy, xx = np.mgrid[-r1 : r1 + 1, -r1 : r1 + 1]
    d = np.hypot(yy, xx)
    k = ((d >= r0) & (d <= r1)).astype(np.float32)
    return k / k.sum()


DISC, RING = _ring(0, DISC_PX), _ring(*RING_PX)


def pad_heatmap(x: np.ndarray) -> np.ndarray:
    """(H, W) flatness contrast in 0-1 from a (3, H, W) uint8 relief/slope/shade array."""
    slope = x[1].astype(np.float32)
    ring = convolve(slope, RING, mode="nearest")
    disc = convolve(slope, DISC, mode="nearest")
    return np.clip(ring - disc, 0, None) / 255


def pad_candidates(x: np.ndarray, min_pad: float = MIN_PAD) -> np.ndarray:
    """(n, 3) rows of (row, col, pad score), highest first, 15 px apart."""
    return find_peaks(pad_heatmap(x), min_pad)
