"""Patches, baseline features, augmentation and the U-Net.

The torch tests run in a subprocess: the rest of the suite loads LightGBM, and the two deadlock
on OpenMP in one process on macOS.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from src.ingest.common import REPO_ROOT
from src.models.segmentation import data
from src.models.segmentation.config import IGNORE, TRAIN, VAL, Grid


def test_pixel_features_shape_and_names(image):
    windows = [3, 7]
    f = data.pixel_features(image[:, :40, :50], windows)
    assert f.shape == (len(data.feature_names(windows)), 40, 50)
    assert np.isfinite(f).all()


def test_chunks_cover_every_pixel_once():
    seen = np.zeros((37, 53), dtype=int)
    for padded, (dr, dc), core in data.chunks((37, 53), 16, 4):
        seen[core] += 1
        assert padded[0].start <= core[0].start and padded[1].stop >= core[1].stop
        assert dr == core[0].start - padded[0].start
    assert (seen == 1).all()


def test_augment_keeps_image_and_labels_aligned():
    rng = np.random.default_rng(3)
    img = np.zeros((4, 8, 8), dtype=np.float32)
    lab = np.zeros((8, 8), dtype=np.uint8)
    img[:, 1, 5] = 1.0
    lab[1, 5] = 1
    for _ in range(10):
        a, b = data.augment(img, lab, rng, brightness=0.0)
        assert np.array_equal(a[0] > 0.5, b == 1)


def test_sample_patch_ignores_other_splits(grid, image):
    split = np.full(grid.shape, TRAIN, dtype=np.uint8)
    split[:, 100:] = VAL
    labels = np.ones(grid.shape, dtype=np.uint8)
    r = data.Rasters(image, np.ones(grid.shape, bool), labels, split, grid)
    _, lab = data.sample_patch(r, np.array([0, 80]), 40)
    assert (lab[:, :20] == 1).all() and (lab[:, 20:] == IGNORE).all()


def test_sample_pixels_balances_classes(grid, image):
    labels = np.zeros(grid.shape, dtype=np.uint8)
    labels[:20] = 1
    labels[20:40] = 2
    split = np.full(grid.shape, TRAIN, dtype=np.uint8)
    r = data.Rasters(
        image, np.ones(grid.shape, bool), labels, split, Grid(**grid.to_json())
    )
    x, y = data.sample_pixels(r, TRAIN, 500, [3], np.random.default_rng(0), chunk_px=64)
    counts = np.bincount(y, minlength=3)
    assert x.shape[1] == len(data.feature_names([3]))
    assert all(300 < c < 700 for c in counts)


def _run(code: str) -> None:
    pytest.importorskip("torch")
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]


def test_unet_shapes_loss_and_learning():
    _run(
        """
        import torch
        from src.models.segmentation.model import UNet, segmentation_loss
        torch.manual_seed(0)
        m = UNet(4, 3, base=4, depth=2)
        x = torch.randn(2, 4, 32, 32)
        assert m(x).shape == (2, 3, 32, 32)
        # A bright stripe is a path; learnable in a few steps.
        x = torch.zeros(4, 4, 32, 32)
        y = torch.zeros(4, 32, 32, dtype=torch.long)
        x[:, :, :, 10:13] = 1.0
        y[:, :, 10:13] = 1
        y[:, :2] = 255
        w = torch.tensor([1.0, 3.0, 1.0])
        opt = torch.optim.Adam(m.parameters(), lr=0.02)
        first = None
        for _ in range(40):
            loss = segmentation_loss(m(x), y, w, 0.5)
            first = first if first is not None else float(loss)
            opt.zero_grad(); loss.backward(); opt.step()
        assert float(loss) < 0.5 * first, (first, float(loss))
        # Ignored pixels don't count: the loss equals the loss on the crop without them.
        m.eval()
        with torch.no_grad():
            out = m(x)
            a = segmentation_loss(out, y, w, 0.5)
            b = segmentation_loss(out[:, :, 2:], y[:, 2:], w, 0.5)
        assert torch.isclose(a, b), (a, b)
        """
    )


def test_predict_grid_covers_valid_pixels():
    _run(
        """
        import numpy as np, torch
        from src.models.segmentation import data
        from src.models.segmentation.config import Grid
        from src.models.segmentation.model import UNet
        from src.models.segmentation.train import predict_grid
        g = Grid(0.0, 100.0, 1.0, 70, 50, 6348)
        valid = np.ones(g.shape, bool); valid[:, :10] = False
        img = np.random.default_rng(0).integers(0, 255, (4, *g.shape), dtype=np.uint8)
        r = data.Rasters(img, valid, np.zeros(g.shape, np.uint8), np.ones(g.shape, np.uint8), g)
        stats = {"mean": [0.5] * 4, "std": [0.25] * 4}
        out = predict_grid(UNet(4, 3, 4, 2), r, stats, torch.device("cpu"), 32, 4, 4)
        assert out.shape == (2, 50, 70) and out.dtype == np.uint8
        assert (out[:, :, :10] == 0).all() and out[0, :, 10:].max() > 0
        assert (out[0].astype(int) + out[1] <= 256).all()
        """
    )


def test_origins_touching_finds_patches_with_lines():
    from shapely.geometry import LineString

    g = Grid(x0=0.0, y0=64.0, res=1.0, width=64, height=64, crs=6348)
    origins = np.array([[0, 0], [0, 32], [32, 0], [32, 32]])
    line = LineString([(40, 60), (60, 60)])  # top-right patch only
    hit = data.origins_touching([line], g, origins, 32, cell=8)
    assert hit.tolist() == [False, True, False, False]
