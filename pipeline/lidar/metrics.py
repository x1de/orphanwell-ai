"""Shared, torch-free pieces of the LiDAR model: targets, peak finding, the point-level
PR-AUC used to pick checkpoints, and the terrain-feature + logistic baseline."""

import numpy as np
from scipy.ndimage import gaussian_laplace, maximum_filter, uniform_filter
from sklearn.linear_model import LogisticRegression

SIGMA_PX = 5.0  # Gaussian target, ~5 m
MATCH_PX = 15  # a peak within 15 m of a DEP well is a hit (ADR 0003)
NMS_PX = 15
MIN_PEAK = 0.01  # AP ranks peaks, so a low floor only adds recall, never hurts precision


def gaussian_target(points: np.ndarray, size: int, sigma: float = SIGMA_PX) -> np.ndarray:
    """(size, size) float32 heatmap: max of Gaussians at (row, col) points, 1 at each well."""
    rr, cc = np.mgrid[0:size, 0:size].astype(np.float32)
    y = np.zeros((size, size), np.float32)
    for r, c in np.round(points):  # whole pixels, so each well's own pixel is exactly 1
        y = np.maximum(y, np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * sigma**2)))
    return y


def find_peaks(heat: np.ndarray, min_peak: float = MIN_PEAK) -> np.ndarray:
    """(n, 3) rows of (row, col, score), local maxima within NMS_PX, highest first."""
    is_peak = (heat == maximum_filter(heat, size=2 * NMS_PX + 1)) & (heat >= min_peak)
    r, c = np.nonzero(is_peak)
    out = np.column_stack([r, c, heat[r, c]]).astype(np.float32)
    return out[np.argsort(-out[:, 2])]


def ranked_hits(
    peaks: list[np.ndarray], truths: list[np.ndarray], match_px: float = MATCH_PX
) -> tuple[np.ndarray, int]:
    """Hit flags of all peaks sorted by score (highest first), and the number of wells.
    One list entry per chip or tile. Each well can be hit once, by its first peak."""
    scores, hits = [], []
    for p, t in zip(peaks, truths, strict=True):
        free = np.ones(len(t), bool)
        for r, c, s in p:
            d = np.hypot(t[:, 0] - r, t[:, 1] - c) if len(t) else np.array([])
            d = np.where(free, d, np.inf)
            hit = len(d) > 0 and d.min() <= match_px
            if hit:
                free[d.argmin()] = False
            scores.append(s)
            hits.append(hit)
    order = np.argsort(-np.array(scores, dtype=np.float32), kind="stable")
    return np.array(hits, bool)[order], sum(len(t) for t in truths)


def point_ap(peaks: list[np.ndarray], truths: list[np.ndarray]) -> dict[str, float]:
    """Average precision of peaks against wells; wells never found count against recall,
    so AP is not inflated."""
    hits, n_true = ranked_hits(peaks, truths)
    if not n_true or not len(hits):
        return {"ap": 0.0, "recall": 0.0, "n_wells": n_true}
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(tp) + 1)
    recall = tp / n_true
    ap = float(np.sum(np.diff(np.concatenate([[0], recall])) * precision))
    return {"ap": ap, "recall": float(recall[-1]), "n_wells": n_true}


def terrain_features(x: np.ndarray) -> np.ndarray:
    """(H*W, 8) hand-made features per pixel from a (3, H, W) uint8 chip. The two
    Laplacian-of-Gaussian terms are the classic blob detector at well-pad scale."""
    relief, slope, shade = (b.astype(np.float32) / 255 for b in x)
    bump = np.abs(relief - 0.5)
    feats = [
        relief,
        slope,
        shade,
        maximum_filter(bump, 7),
        uniform_filter(bump, 11),
        np.sqrt(np.maximum(uniform_filter(relief**2, 15) - uniform_filter(relief, 15) ** 2, 0)),
        -gaussian_laplace(relief, SIGMA_PX),
        gaussian_laplace(relief, SIGMA_PX),
    ]
    return np.stack(feats, -1).reshape(-1, len(feats))


def fit_baseline(xs: np.ndarray, ys: np.ndarray, per_chip: int = 400, seed: int = 0):
    """Logistic regression on pixels: all near-well pixels plus a sample of the rest."""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for x, y in zip(xs, ys, strict=True):
        f, lab = terrain_features(x), (y.ravel() > 0.5)
        idx = np.concatenate([np.flatnonzero(lab), rng.choice(len(lab), per_chip, replace=False)])
        X.append(f[idx])
        Y.append(lab[idx])
    return LogisticRegression(max_iter=1000, class_weight="balanced").fit(
        np.concatenate(X), np.concatenate(Y)
    )


def baseline_heatmap(model, x: np.ndarray) -> np.ndarray:
    h, w = x.shape[1:]
    return model.predict_proba(terrain_features(x))[:, 1].reshape(h, w).astype(np.float32)
