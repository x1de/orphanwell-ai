"""Hough baseline: an open ring is found once, at its centre; a filled dot is not."""

import numpy as np
from maps import hough, reader


def test_ring_found_at_centre_and_dot_rejected():
    img = np.full((300, 300, 3), 235, np.uint8)
    yy, xx = np.mgrid[:300, :300]
    ring = np.abs(np.hypot(yy - 120.0, xx - 140.0) - 4.5) <= 1.0
    dot = np.hypot(yy - 120.0, xx - 220.0) <= 5
    img[ring | dot] = 20

    found = reader.find_symbols(reader.predict_image(img, hough.predict))

    assert len(found) == 1
    assert np.hypot(found.row[0] - 120, found.col[0] - 140) <= 1
