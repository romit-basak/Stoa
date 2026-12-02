"""Storefront exposure: predicted pass-by on the segments that can see a face, weighted.

    exposure(face, hour) = sum over segments s that see the face of
        pass_by(s, hour) * [split(s) * w_fwd(s, face) + (1 - split(s)) * w_bwd(s, face)]

`w_fwd` is the mean, over the segment's eye points, of: the face is visible from the eye,
times a distance weight (0.5 ** (distance / half_distance_m)), times whether the face lies
within `cone_deg` of straight ahead for someone walking the segment's drawn direction. `w_bwd`
is the same for the other direction, and `split` is the share walking the drawn direction
(measured at count sensors, else `default_split`, a labelled default). So a segment counts
each passer-by in proportion to how much of the segment they walk with the face in view
ahead of them, and a face seen from three segments of a long street counts a walker on each
of the three.

Exposure is visible impressions, not predicted customers (CLAUDE.md core rule 8): the counts
measure people walking past, never store visits, so whether visibility brings people in can't
be checked with this data. Pass-by is not walk-in, and a store changes the traffic around it.
The range comes from every segment's lower and upper predicted pass-by (the model's 80%
interval), which is as wide as an 80% range when the segments' errors move together and wider
otherwise. Visibility comes from the site build and is not updated by scenario edits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CAVEATS = [
    (
        "Exposure is visible impressions, not predicted customers: the count sensors measure "
        "people walking past, never store visits, so whether being seen brings people in "
        "can't be checked with this data."
    ),
    "Pass-by is not walk-in: the share of passers-by who enter depends on the store.",
    (
        "A store changes the traffic around it (shops open where people already walk), so "
        "today's pass-by may not be the pass-by after it opens."
    ),
    (
        "Visibility comes from the site build (buildings as mapped, no trees, signs or "
        "awnings) and isn't updated for scenario edits such as closures or new buildings."
    ),
]

COMPASS = {"North": 0.0, "East": 90.0, "South": 180.0, "West": 270.0}


def distance_weight(dist_m: np.ndarray, half_distance_m: float | None) -> np.ndarray:
    """1 beside the walker, halving every `half_distance_m`; 1 everywhere if None."""
    d = np.asarray(dist_m, dtype=float)
    if not half_distance_m:
        return np.ones_like(d)
    return 0.5 ** (d / float(half_distance_m))


def direction_weights(
    ahead_deg: np.ndarray, cone_deg: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Whether the face is within the cone ahead for walkers going each way (1/0); with no
    cone, 1 both ways (direction ignored)."""
    a = np.asarray(ahead_deg, dtype=float)
    if cone_deg is None:
        one = np.ones_like(a)
        return one, one
    return (a <= cone_deg).astype(float), (180.0 - a <= cone_deg).astype(float)


def segment_links(
    eye_links: pd.DataFrame,
    eyes: pd.DataFrame,
    ecfg: dict[str, Any],
    cone_deg: float | None | str = "config",
    half_distance_m: float | None | str = "config",
) -> pd.DataFrame:
    """Eye-level links summed per (segment, face point), divided by the segment's eye count.

    Columns: segment_id, face_point_id, vis_frac (share of the segment's eyes that see the
    face), dist_m and ahead_deg (means over the eyes that see it), w_fwd, w_bwd, w_any (the
    weights without direction). `cone_deg`/`half_distance_m` default to the config; None
    turns that weight off.
    """
    cone = ecfg.get("cone_deg") if cone_deg == "config" else cone_deg
    half = (
        ecfg.get("half_distance_m") if half_distance_m == "config" else half_distance_m
    )
    seg_of_eye = eyes.set_index("eye_id")["segment_id"]
    n_eyes = eyes.groupby("segment_id").size()
    df = eye_links[["eye_id", "face_point_id", "dist_m", "ahead_deg"]].copy()
    df["segment_id"] = seg_of_eye.reindex(df["eye_id"]).to_numpy()
    dw = distance_weight(df["dist_m"].to_numpy(), half)
    fwd, bwd = direction_weights(df["ahead_deg"].to_numpy(), cone)
    df["w_fwd"], df["w_bwd"], df["w_any"] = dw * fwd, dw * bwd, dw
    g = df.groupby(["segment_id", "face_point_id"], sort=True)
    out = g.agg(
        n=("eye_id", "size"),
        dist_m=("dist_m", "mean"),
        ahead_deg=("ahead_deg", "mean"),
        w_fwd=("w_fwd", "sum"),
        w_bwd=("w_bwd", "sum"),
        w_any=("w_any", "sum"),
    ).reset_index()
    per = n_eyes.reindex(out["segment_id"]).to_numpy().astype(float)
    out["vis_frac"] = out.pop("n") / per
    for c in ("w_fwd", "w_bwd", "w_any"):
        out[c] = out[c] / per
    cols = ["segment_id", "face_point_id", "vis_frac", "dist_m", "ahead_deg"]
    out = out[[*cols, "w_fwd", "w_bwd", "w_any"]]
    return out.astype(
        {
            c: "float32"
            for c in ("vis_frac", "dist_m", "ahead_deg", "w_fwd", "w_bwd", "w_any")
        }
    )


def face_exposure(
    links: pd.DataFrame,
    passby: pd.DataFrame,
    split: pd.Series | float = 0.5,
    directional: bool = True,
) -> pd.DataFrame:
    """Exposure per (face_point_id, hour) from per-segment pass-by.

    `links` are segment links (segment_links) for the faces wanted; `passby` has segment_id,
    hour, predicted, lower, upper; `split` is the share walking each segment's drawn
    direction (a Series by segment_id, else one number). Without `directional`, w_any is
    used and direction is ignored.
    """
    if links.empty or passby.empty:
        return pd.DataFrame(
            columns=["face_point_id", "hour", "exposure", "lower", "upper"]
        )
    if isinstance(split, pd.Series):
        s = split.reindex(links["segment_id"]).fillna(0.5).to_numpy()
    else:
        s = np.full(len(links), float(split))
    if directional:
        w = s * links["w_fwd"].to_numpy() + (1 - s) * links["w_bwd"].to_numpy()
    else:
        w = links["w_any"].to_numpy()
    lw = pd.DataFrame(
        {
            "segment_id": links["segment_id"].to_numpy(),
            "face_point_id": links["face_point_id"].to_numpy(),
            "w": w,
        }
    )
    m = lw.merge(passby, on="segment_id", how="inner")
    for c in ("predicted", "lower", "upper"):
        m[c] = m[c] * m["w"]
    out = (
        m.groupby(["face_point_id", "hour"], sort=True)[["predicted", "lower", "upper"]]
        .sum()
        .reset_index()
        .rename(columns={"predicted": "exposure"})
    )
    return out


def snap(
    faces: pd.DataFrame, x: float, y: float, max_snap_m: float
) -> tuple[int, float] | None:
    """The face point nearest (x, y) in the site's CRS and its distance, or None if farther
    than max_snap_m."""
    d = np.hypot(faces["x"].to_numpy() - x, faces["y"].to_numpy() - y)
    i = int(np.argmin(d))
    if d[i] > max_snap_m:
        return None
    return i, float(d[i])


def frontage(
    faces: pd.DataFrame, row: int, radius_m: float, normal_deg: float
) -> np.ndarray:
    """Rows of the face points making up a storefront around face row `row`: within
    radius_m of it and facing the same way (normals within normal_deg)."""
    x, y = faces["x"].to_numpy(), faces["y"].to_numpy()
    nx, ny = faces["nx"].to_numpy(), faces["ny"].to_numpy()
    near = np.hypot(x - x[row], y - y[row]) <= radius_m
    same = nx * nx[row] + ny * ny[row] >= np.cos(np.radians(normal_deg))
    return np.flatnonzero(near & same)


def axis_split(
    counts: pd.DataFrame,
    labels: pd.DataFrame,
    forward_deg: pd.Series,
    since: str,
    min_hours: int,
) -> pd.DataFrame:
    """The measured share walking each sensor segment's drawn direction, by day type and hour.

    `counts`: location_id, segment_id, ts_local, is_weekend, direction_1, direction_2.
    `labels`: location_id, direction_1, direction_2 (compass words, e.g. North/South).
    `forward_deg`: the drawn direction's compass bearing at the sensor, by location_id.
    A sensor's direction_1 is the drawn direction when its compass bearing is within 90
    degrees of it. Returns location_id, segment_id, is_weekend, hour, split, hours.
    """
    c = counts[counts["direction_1"].notna()].copy()
    c = c[pd.to_datetime(c["ts_local"]) >= pd.Timestamp(since, tz=c["ts_local"].dt.tz)]
    lab = labels.set_index("location_id")
    d1 = lab["direction_1"].map(COMPASS)
    fwd = forward_deg.reindex(d1.index)
    diff = np.abs(((d1 - fwd) + 180) % 360 - 180)
    d1_is_fwd = (diff < 90).rename("d1_is_fwd")
    c = c.join(d1_is_fwd, on="location_id")
    c = c[c["d1_is_fwd"].notna()]
    c["hour"] = pd.to_datetime(c["ts_local"]).dt.hour
    c["fwd"] = np.where(c["d1_is_fwd"].astype(bool), c["direction_1"], c["direction_2"])
    c["tot"] = c["direction_1"] + c["direction_2"]
    g = c.groupby(["location_id", "segment_id", "is_weekend", "hour"])
    out = g.agg(
        fwd=("fwd", "sum"), tot=("tot", "sum"), hours=("tot", "size")
    ).reset_index()
    out = out[(out["hours"] >= min_hours) & (out["tot"] > 0)]
    out["split"] = out["fwd"] / out["tot"]
    return out[["location_id", "segment_id", "is_weekend", "hour", "split", "hours"]]
