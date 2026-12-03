# MIT License
#
# Copyright (c) 2026 Romit Basak
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this
# software and associated documentation files (the "Software"), to deal in the Software
# without restriction, including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
# to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or
# substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
# PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
# FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
"""Line-of-sight ray casting on a height raster, on CUDA, Apple MPS or the CPU.

Ported from public GSoC work on 3D viewshed analysis (MIT licence above), keeping only the
parts docs/viewshed/plan.md lists: the height-raster scene with its device choice, the
batched visibility tests, the first-hit ray march and the visible share of a line or a
vertical face. Its march agreed with GRASS `r.viewshed` on 97-99% of cells.

A ray from the eye to a target is marched in steps of `step` metres. At each step the surface
height is read bilinearly, and the steepest elevation angle seen so far is the horizon along
that bearing. The target is visible if its own elevation angle reaches that horizon. The eye
height is the caller's: eyes and targets are given as absolute (x, y, z) in the raster's CRS.

Needs torch (the optional `viewshed` extra). The API never imports this module: it reads the
tables the site build writes (src/viewshed/links.py).
"""

from __future__ import annotations

import math
import os
from typing import Any

# Set before torch is imported: lets ops without an MPS kernel fall back to the CPU instead
# of raising, so the same code runs on Apple Silicon and CUDA.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

STEP = 0.2  # ray-march spacing (m); sub-pixel so a thin wall can't fall between samples
EPS_ANG = 1e-6  # a target exactly on the horizon reads visible despite float rounding


def select_device(prefer: str | None = None) -> torch.device:
    """CUDA, then Apple MPS, then the CPU; or `prefer` ("cpu", "mps", "cuda") if given."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class HeightfieldScene:
    """A height raster as a line-of-sight scene: `surface_z`, `visible_mask`,
    `visible_mask_multi`, `first_hit` and `is_visible`.

    `transform` is the raster's affine transform (rasterio's), north-up, in metres.
    """

    def __init__(
        self,
        dem_array: np.ndarray,
        transform: Any,
        nodata: float | None,
        device: torch.device,
        step: float = STEP,
        eps_ang: float = EPS_ANG,
        d_min: float | None = None,
    ) -> None:
        self.dem_np = np.asarray(dem_array, dtype=np.float32)
        self.H, self.W = self.dem_np.shape
        # Flat and resident on the device, so the march gathers the four bilinear
        # neighbours by flat index without uploading the raster again.
        self.dem_flat = torch.as_tensor(
            self.dem_np.reshape(-1), dtype=torch.float32, device=device
        )
        self.device = device
        self.a = float(transform.a)  # +pixel width
        self.e = float(transform.e)  # -pixel height
        self.x0 = float(transform.c)  # top-left corner x
        self.y0 = float(transform.f)  # top-left corner y
        self.px = abs(self.a)
        self.nodata = nodata
        self.step = step
        self.eps_ang = eps_ang
        # About half a pixel diagonal. A target nearer than this shares the eye's own cell,
        # so nothing lies between to hide it; the march also skips distances below it.
        self.d_min = d_min if d_min is not None else 0.71 * self.px

    def _pix(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World coordinates to fractional cell-centre pixel coordinates (col, row)."""
        # The transform addresses pixel corners and heights sit at cell centres.
        return (x - self.x0) / self.a - 0.5, (y - self.y0) / self.e - 0.5

    def surface_z(self, x: Any, y: Any) -> np.ndarray:
        """Bilinear surface height at world points; NaN on nodata or off the raster."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        col_f, row_f = self._pix(x, y)
        c0 = np.floor(col_f).astype(int)
        r0 = np.floor(row_f).astype(int)
        wc = col_f - c0
        wr = row_f - r0
        inb = (c0 >= 0) & (c0 < self.W - 1) & (r0 >= 0) & (r0 < self.H - 1)
        # Clamp so the gather never leaves the array; `inb` drops the clamped reads.
        c0c, r0c = np.clip(c0, 0, self.W - 2), np.clip(r0, 0, self.H - 2)
        z00 = self.dem_np[r0c, c0c]
        z01 = self.dem_np[r0c, c0c + 1]
        z10 = self.dem_np[r0c + 1, c0c]
        z11 = self.dem_np[r0c + 1, c0c + 1]
        valid = inb
        if self.nodata is not None:
            valid &= ~np.any(np.stack([z00, z01, z10, z11]) == self.nodata, axis=0)
        top = z00 * (1 - wc) + z01 * wc
        bot = z10 * (1 - wc) + z11 * wc
        z = top * (1 - wr) + bot * wr
        return np.where(valid, z, np.nan)

    def _t(self, arr: Any, dt: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=dt, device=self.device)

    def _gather(
        self, ci: Any, ri: Any, rel_col: torch.Tensor, rel_row: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bilinear surface height at eye-relative pixel offsets, and whether it's valid.

        grid_sample would do this, but its border padding has no MPS kernel, so the four
        corner reads are explicit.
        """
        fc, fr = torch.floor(rel_col), torch.floor(rel_row)
        wc, wr = rel_col - fc, rel_row - fr
        c0 = ci + fc.to(torch.long)
        r0 = ri + fr.to(torch.long)
        inb = (c0 >= 0) & (c0 < self.W - 1) & (r0 >= 0) & (r0 < self.H - 1)
        base = r0.clamp(0, self.H - 2) * self.W + c0.clamp(0, self.W - 2)
        z00 = self.dem_flat[base]
        z01 = self.dem_flat[base + 1]
        z10 = self.dem_flat[base + self.W]
        z11 = self.dem_flat[base + self.W + 1]
        valid = inb
        if self.nodata is not None:
            valid = valid & ~(
                (z00 == self.nodata)
                | (z01 == self.nodata)
                | (z10 == self.nodata)
                | (z11 == self.nodata)
            )
        top = z00 * (1 - wc) + z01 * wc
        bot = z10 * (1 - wc) + z11 * wc
        return top * (1 - wr) + bot * wr, valid

    def visible_mask_multi(
        self, eyes_xyz: Any, targets_xyz: Any, eye_index: Any
    ) -> np.ndarray:
        """Line of sight for rays from many eyes at once: bool [N].

        `targets_xyz` is (N, 3), `eyes_xyz` is (M, 3), and `eye_index` (N,) says which eye
        each target belongs to. The march is bound by kernel launches, not arithmetic: each
        step is a dozen small device operations, so one eye with a few targets costs as much
        as thousands of rays. Folding every eye's rays into one stepped pass keeps the step
        count and multiplies the work per step.

        Each ray keeps an integer pixel anchor at its eye and marches in small float
        offsets from it, since float32 (all MPS offers) can't add a 0.2 m step to a
        coordinate of 1e6. Rays shorter than the current step are masked off, not removed.
        """
        eyes = np.asarray(eyes_xyz, dtype=np.float64)
        targets = np.asarray(targets_xyz, dtype=np.float64)
        idx = np.asarray(eye_index, dtype=np.int64)
        n = len(targets)
        if n == 0:
            return np.zeros(0, dtype=bool)

        ex, ey, ez = eyes[idx, 0], eyes[idx, 1], eyes[idx, 2]
        col_eye, row_eye = self._pix(ex, ey)
        ci = np.round(col_eye).astype(np.int64)
        ri = np.round(row_eye).astype(np.int64)
        cf, rf = col_eye - ci, row_eye - ri

        dx, dy = targets[:, 0] - ex, targets[:, 1] - ey
        dist = np.hypot(dx, dy)
        near = dist < self.d_min
        with np.errstate(invalid="ignore", divide="ignore"):
            ux, uy = dx / dist, dy / dist
            ang_target = (targets[:, 2] - ez) / dist

        dist_t, ang_t = self._t(dist), self._t(ang_target)
        ez_t = self._t(ez)
        cf_t, rf_t = self._t(cf), self._t(rf)
        ci_t, ri_t = self._t(ci, torch.long), self._t(ri, torch.long)
        ucol, urow = self._t(ux / self.a), self._t(uy / self.e)
        running = torch.full((n,), -math.inf, device=self.device)

        d_max = float(np.nanmax(dist))
        for k in range(1, math.ceil(d_max / self.step) + 2):
            d_k = k * self.step
            if d_k < self.d_min:
                continue
            active = dist_t - self.d_min >= d_k
            if not bool(active.any()):
                break
            z, valid = self._gather(ci_t, ri_t, cf_t + ucol * d_k, rf_t + urow * d_k)
            ang = (z - ez_t) / d_k
            ang = torch.where(valid & active, ang, torch.full_like(ang, -math.inf))
            running = torch.maximum(running, ang)

        vis = (ang_t >= running - self.eps_ang).cpu().numpy()
        vis |= near
        vis &= np.isfinite(ang_target)
        return vis

    def visible_mask(
        self, eye_xyz: Any, targets_xyz: Any, chunk: int = 200_000
    ) -> np.ndarray:
        """Line of sight from one eye (3,) to each target (N, 3): bool [N].

        A ray march per bearing with a running maximum of the elevation angle, in
        eye-relative pixel coordinates; targets go in chunks so a large grid never has to
        sit in device memory at once.
        """
        targets = np.asarray(targets_xyz, dtype=np.float64)
        n = len(targets)
        out = np.zeros(n, dtype=bool)
        eye = np.asarray(eye_xyz, dtype=np.float64)[None, :]
        for s in range(0, n, chunk):
            part = targets[s : s + chunk]
            out[s : s + chunk] = self.visible_mask_multi(
                eye, part, np.zeros(len(part), dtype=np.int64)
            )
        return out

    def first_hit(
        self,
        eye_xyz: Any,
        ux: Any,
        uy: Any,
        slope: Any,
        max_range: float | None = None,
        chunk: int = 200_000,
    ) -> np.ndarray:
        """Horizontal distance to the first surface hit along rays leaving the eye.

        `ux`, `uy` are each ray's horizontal unit direction (east, north) and `slope` its
        rise over run. Returns float64 [N], inf where the ray escapes (sky, off the raster,
        or beyond `max_range`). The hit is refined linearly between the last clear step
        and the first blocked one, which removes step banding from depth images.
        """
        ex, ey, ez = (float(v) for v in eye_xyz)
        ux = np.asarray(ux, dtype=np.float64).ravel()
        uy = np.asarray(uy, dtype=np.float64).ravel()
        slope = np.asarray(slope, dtype=np.float64).ravel()
        n = len(ux)
        out = np.full(n, np.inf)

        col_eye, row_eye = self._pix(np.array([ex]), np.array([ey]))
        ci, ri = round(col_eye[0]), round(row_eye[0])
        cf, rf = col_eye[0] - ci, row_eye[0] - ri

        # f(d) = surface minus ray height; its change of sign brackets the hit. At d = 0 the
        # ray sits an eye height above the ground, so f starts negative (-1 when the eye is
        # off the raster or on nodata).
        f0 = float(self.surface_z(ex, ey)[0]) - ez
        if not np.isfinite(f0) or f0 >= 0:
            f0 = -1.0

        # Per-ray limits: where the ray leaves the raster, and where an upward ray has
        # climbed above the highest surface and can't come down again.
        x_lo, x_hi = self.x0, self.x0 + self.W * self.a
        y_a, y_b = self.y0, self.y0 + self.H * self.e
        y_lo, y_hi = min(y_a, y_b), max(y_a, y_b)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_x = np.where(
                ux > 0, (x_hi - ex) / ux, np.where(ux < 0, (x_lo - ex) / ux, np.inf)
            )
            t_y = np.where(
                uy > 0, (y_hi - ey) / uy, np.where(uy < 0, (y_lo - ey) / uy, np.inf)
            )
        d_stop = np.clip(np.minimum(t_x, t_y), 0.0, None)
        valid_z = (
            self.dem_np
            if self.nodata is None
            else self.dem_np[self.dem_np != self.nodata]
        )
        zmax = float(valid_z.max()) if valid_z.size else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            d_ceil = np.where(slope > 0, np.maximum(zmax - ez, 0.0) / slope, np.inf)
        d_stop = np.minimum(d_stop, d_ceil)
        if max_range is not None:
            d_stop = np.minimum(d_stop, max_range)

        for s in range(0, n, chunk):
            stopc = d_stop[s : s + chunk]
            m = len(stopc)
            ucol = self._t(ux[s : s + chunk] / self.a)
            urow = self._t(uy[s : s + chunk] / self.e)
            slope_t = self._t(slope[s : s + chunk])
            stop_t = self._t(stopc)
            hit = torch.full((m,), math.inf, device=self.device)
            prev_f = torch.full((m,), f0, device=self.device)
            d_prev = 0.0

            d_far = float(stopc.max()) if m else 0.0
            for k in range(1, math.ceil(d_far / self.step) + 1):
                d_k = k * self.step
                if d_k < self.d_min:
                    continue
                active = torch.isinf(hit) & (stop_t >= d_k)
                if not bool(active.any()):
                    break
                z, valid = self._gather(ci, ri, cf + ucol * d_k, rf + urow * d_k)
                valid = valid & active
                f = z - (ez + slope_t * d_k)
                new_hit = valid & (f >= 0)
                denom = prev_f - f
                tfrac = torch.where(
                    denom.abs() > 1e-9, prev_f / denom, torch.ones_like(f)
                ).clamp(0.0, 1.0)
                d_interp = d_prev + tfrac * (d_k - d_prev)
                hit = torch.where(new_hit, d_interp, hit)
                prev_f = torch.where(valid, f, prev_f)
                d_prev = d_k
            out[s : s + chunk] = hit.cpu().numpy().astype(np.float64)
        return out

    def is_visible(self, eye_xyz: Any, target_xyz: Any) -> bool:
        return bool(self.visible_mask(eye_xyz, np.asarray(target_xyz)[None, :])[0])


# --------------------------------------------------------------------------------------------
# How much of a line or a face is visible
# --------------------------------------------------------------------------------------------


def _probe(scene: Any, eye: Any, p0: Any, p1: Any, ts: Any) -> np.ndarray:
    """Visibility at parameters `ts` along p0 -> p1, in one batched call."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    pts = p0[None, :] + (p1 - p0)[None, :] * np.asarray(ts, float)[:, None]
    return np.asarray(scene.visible_mask(eye, pts)) == 1


def visible_fraction(
    scene: Any,
    eye: Any,
    p0: Any,
    p1: Any,
    tol: float = 0.05,
    n_seed: int = 9,
    max_depth: int = 16,
) -> tuple[float, list[tuple[float, float]], int]:
    """Share of the segment p0 -> p1 (3D points) visible from `eye`.

    Returns (fraction, visible intervals as (t_lo, t_hi) in [0, 1], unresolved count).
    Visibility along a wall isn't monotone (something in front can hide its middle and
    leave both ends in view), so a coarse uniform seed of `n_seed` points comes first and
    only the intervals whose ends disagree are bisected, down to `tol` metres. A shadow band
    narrower than the seed spacing is missed. Each unresolved boundary adds at most tol / 2
    of error, so the fraction's worst-case error is unresolved * tol / (2 * length).
    """
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    length = float(np.linalg.norm(p1 - p0))
    if length < 1e-9:
        v = _probe(scene, eye, p0, p1, [0.0])[0]
        return (1.0 if v else 0.0), ([(0.0, 1.0)] if v else []), 0

    n_seed = max(2, int(n_seed))
    ts = list(np.linspace(0.0, 1.0, n_seed))
    vs = list(_probe(scene, eye, p0, p1, ts))

    # Intervals still holding a boundary, refined breadth first so each level is one call.
    pend = [
        (ts[i], ts[i + 1], vs[i], vs[i + 1])
        for i in range(len(ts) - 1)
        if vs[i] != vs[i + 1]
    ]
    settled = [
        (ts[i], ts[i + 1], vs[i]) for i in range(len(ts) - 1) if vs[i] == vs[i + 1]
    ]

    depth = 0
    while pend and depth < max_depth:
        wide = [iv for iv in pend if (iv[1] - iv[0]) * length > tol]
        done = [iv for iv in pend if (iv[1] - iv[0]) * length <= tol]
        if not wide:
            pend = done
            break
        mids = [(a + b) / 2.0 for a, b, _, _ in wide]
        mv = _probe(scene, eye, p0, p1, mids)
        nxt = list(done)
        for (a, b, va, vb), m, vm in zip(wide, mids, mv):
            # The half whose ends agree is settled; both halves can still hold a boundary
            # when the seed straddled two.
            for lo, hi, vlo, vhi in ((a, m, va, vm), (m, b, vm, vb)):
                if vlo != vhi:
                    nxt.append((lo, hi, vlo, vhi))
                else:
                    settled.append((lo, hi, vlo))
        pend = nxt
        depth += 1

    # An unresolved interval is narrower than tol: split it at its midpoint.
    for a, b, va, vb in pend:
        m = (a + b) / 2.0
        settled.append((a, m, va))
        settled.append((m, b, vb))

    settled.sort()
    merged: list[tuple[float, float]] = []
    for a, b, v in settled:
        if not v:
            continue
        if merged and a - merged[-1][1] < 1e-12:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    frac = float(sum(b - a for a, b in merged))
    return frac, merged, len(pend)


def quad_visible_fraction(
    scene: Any,
    eye: Any,
    a: Any,
    b: Any,
    z_lo: float,
    z_hi: float,
    rows: int = 5,
    tol: float = 0.05,
    n_seed: int = 9,
) -> tuple[float, int]:
    """Visible share of the vertical face over the ground line a -> b, from z_lo to z_hi.

    The face is `rows` horizontal lines at evenly spaced heights, averaged (a midpoint rule
    in the vertical). Returns (fraction, unresolved boundaries).
    """
    a = np.asarray(a, float)[:2]
    b = np.asarray(b, float)[:2]
    zs = ((np.arange(rows) + 0.5) / rows) * (z_hi - z_lo) + z_lo
    fracs, unres = [], 0
    for z in zs:
        f, _iv, u = visible_fraction(
            scene, eye, (a[0], a[1], z), (b[0], b[1], z), tol, n_seed
        )
        fracs.append(f)
        unres += u
    return float(np.mean(fracs)), unres
