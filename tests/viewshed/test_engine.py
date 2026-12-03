"""The ported engine on synthetic scenes (needs torch: the `viewshed` extra)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from affine import Affine  # noqa: E402

from src.viewshed import engine  # noqa: E402

CPU = torch.device("cpu")


def scene(height: np.ndarray, px: float = 1.0) -> engine.HeightfieldScene:
    """A north-up raster whose top-left corner is at (0, H * px)."""
    h = height.shape[0]
    return engine.HeightfieldScene(
        height, Affine(px, 0, 0, 0, -px, h * px), None, CPU, step=0.2
    )


def flat(n: int = 101) -> np.ndarray:
    return np.zeros((n, n), dtype=np.float32)


def test_flat_ground_is_visible_everywhere():
    s = scene(flat())
    eye = np.array([50.5, 50.5, 1.6])
    rng = np.random.default_rng(0)
    targets = np.column_stack([rng.uniform(5, 95, 200), rng.uniform(5, 95, 200)])
    targets = np.column_stack([targets, np.zeros(200)])
    assert s.visible_mask(eye, targets).all()


def test_a_wall_hides_what_is_behind_it_and_not_what_is_in_front():
    h = flat()
    h[:, 60:62] = 10.0  # a north-south wall at x = 60..62
    s = scene(h)
    eye = np.array([40.5, 50.5, 1.6])
    targets = np.array([[55.5, 50.5, 3.0], [80.5, 50.5, 3.0], [80.5, 50.5, 30.0]])
    assert s.visible_mask(eye, targets).tolist() == [True, False, True]


def test_many_eyes_at_once_agree_with_one_at_a_time():
    h = flat()
    h[30:70, 60:62] = 10.0
    s = scene(h)
    rng = np.random.default_rng(1)
    eyes = np.column_stack(
        [rng.uniform(5, 95, 6), rng.uniform(5, 95, 6), np.full(6, 1.6)]
    )
    targets = np.column_stack(
        [rng.uniform(5, 95, 300), rng.uniform(5, 95, 300), np.full(300, 3.0)]
    )
    idx = rng.integers(0, 6, 300)
    multi = s.visible_mask_multi(eyes, targets, idx)
    single = np.concatenate(
        [s.visible_mask(eyes[k], targets[idx == k]) for k in range(6)]
    )
    order = np.concatenate([np.flatnonzero(idx == k) for k in range(6)])
    assert (multi[order] == single).all()
    assert 0 < multi.mean() < 1


def test_first_hit_finds_the_wall_and_open_ground_gives_a_disc():
    h = flat(201)
    h[:, 150:152] = 20.0  # a wall whose first cell centre is 50 m east of the eye
    s = scene(h)
    eye = (100.5, 100.5, 1.6)
    d = s.first_hit(eye, [1.0], [0.0], [0.0], max_range=90)
    # Read bilinearly, the ground ramps from 0 to 20 m over the last metre before that
    # centre and reaches the ray's 1.6 m at 49 + 1.6 / 20 = 49.08 m.
    assert d[0] == pytest.approx(49.08, abs=0.1)
    # Level rays over open ground escape; the visible area within r is pi r^2.
    s_open = scene(flat(201))
    bearings = np.radians(np.arange(0, 360, 5))
    d = s_open.first_hit(eye, np.sin(bearings), np.cos(bearings), np.zeros(72), 40)
    assert np.isinf(d).all()


def test_the_surface_is_read_bilinearly():
    h = flat(11)
    h[:, 6:] = 10.0
    s = scene(h)
    # Halfway between cell centres x = 5.5 (0 m) and x = 6.5 (10 m).
    assert s.surface_z(6.0, 5.5)[0] == pytest.approx(5.0)
    assert np.isnan(s.surface_z(-5.0, 5.5)[0])


class Bands:
    """A scene whose visibility along x in [0, 100] is known: hidden inside the bands."""

    def __init__(self, bands):
        self.bands = bands

    def visible_mask(self, eye, pts):
        t = np.asarray(pts, float)[:, 0] / 100.0
        out = np.ones(len(t), bool)
        for lo, hi in self.bands:
            out &= ~((t >= lo) & (t < hi))
        return out


def test_visible_fraction_finds_every_band_of_shadow():
    frac, iv, _unresolved = engine.visible_fraction(
        Bands([(0.2, 0.35), (0.6, 0.7)]), (0, -10, 1.6), (0, 0, 0), (100, 0, 0)
    )
    assert frac == pytest.approx(0.75, abs=0.002)
    assert len(iv) == 3
    q, _ = engine.quad_visible_fraction(
        Bands([(0.0, 0.5)]), (0, -10, 1.6), (0, 0), (100, 0), 0, 3
    )
    assert q == pytest.approx(0.5, abs=0.002)
