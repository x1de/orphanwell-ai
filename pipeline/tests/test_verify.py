"""Checks on the LiDAR verifier that would silently ruin results if wrong: the loss
target a negative is pushed to and crops landing on
their candidate. Needs torch (`uv sync --group lidar`); skipped in CI."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from lidar.verify import (  # noqa: E402
    NEG_SMOOTH,
    PATCH,
    SHIFT_PX,
    centred,
    crop,
    loss_targets,
    weighted_bce,
)  # fmt: skip


def test_negatives_are_pushed_to_the_soft_target():
    ys = np.array([1] * 6 + [0] * 94)  # v2's real class mix is ~6% positive
    target, weight = loss_targets(ys, v2=True)
    z = torch.zeros(1, requires_grad=True)  # one shared logit for every negative
    opt = torch.optim.SGD([z], lr=1.0)
    t, w = torch.tensor(target[ys == 0]), torch.tensor(weight[ys == 0])
    for _ in range(500):
        opt.zero_grad()
        weighted_bce(z.expand(len(t)), t, w).backward()
        opt.step()
    assert torch.sigmoid(z).item() == pytest.approx(NEG_SMOOTH, abs=0.005)
    assert weight[ys == 1].sum() == pytest.approx(weight[ys == 0].sum())  # classes balance


@pytest.mark.parametrize("view", [64, 128])
def test_kept_training_crops_are_centred_on_the_candidate(view):
    rng = np.random.default_rng(0)
    rc = rng.integers(0, 256, (400, 2))
    rc = rc[centred(rc, view, SHIFT_PX)]
    assert len(rc)
    f, mid = view // PATCH, PATCH // 2 + SHIFT_PX
    for r, c in rc:
        x = np.zeros((3, 256, 256), np.uint8)
        x[:, r - f : r + f, c - f : c + f] = 255  # a mark on the candidate
        p = crop(x, r, c, view, SHIFT_PX)[0]
        assert p.shape == (PATCH + 2 * SHIFT_PX,) * 2
        rows, cols = np.nonzero(p == p.max())
        assert abs(rows.mean() + 0.5 - mid) <= 0.5 and abs(cols.mean() + 0.5 - mid) <= 0.5
