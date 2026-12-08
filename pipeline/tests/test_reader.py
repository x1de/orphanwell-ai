"""Tiling and stitching of the map reader. A wrong offset here would silently move every
symbol on every sheet, so this runs on a made-up image with a stand-in model."""

import numpy as np
from maps.reader import find_symbols, predict_image

H, W, R = 600, 700, 6  # not tile multiples; R = symbol radius in px
# Centres on tile seams (231, 243, 462), inside an overlap, and at the far edges.
CENTRES = [(50, 50), (120, 237), (243, 120), (231, 462), (468, 300), (594, 690), (300, 694)]


def dark_pixels(batch: np.ndarray) -> np.ndarray:
    """Stand-in model: probability 1 where the pixel is dark."""
    return (batch[..., 0] < 128).astype(np.float32)


def test_stitched_map_matches_the_image_and_centres_land_on_symbols():
    rr, cc = np.mgrid[:H, :W]
    disc = np.zeros((H, W), bool)
    for r, c in CENTRES:
        disc |= (rr - r) ** 2 + (cc - c) ** 2 <= R**2
    img = np.full((H, W, 3), 255, np.uint8)
    img[disc] = 0

    prob = predict_image(img, dark_pixels)
    assert prob.shape == (H, W)
    assert np.array_equal(prob > 0.5, disc)

    found = find_symbols(prob)
    full = [(r, c) for r, c in CENTRES if R <= r < H - R and R <= c < W - R]
    assert len(found) == len(CENTRES)
    for r, c in full:
        d = np.hypot(found.row - r, found.col - c).min()
        assert d < 0.5, (r, c, d)
