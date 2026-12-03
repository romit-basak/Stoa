"""POST /storefronts/compare: candidate storefronts side by side, pass-by and exposure.

For each candidate point the API snaps to the nearest face point of the site build's
visibility links (src/viewshed/links.py), takes the storefront as the face points around it
that face the same way, and reports:

- the segment the storefront fronts (the face point's nearest segment, found as the closure
  engine joins an entrance to a path: the nearest walkable segment) and its predicted
  pass-by per hour, with the model's 80% range;
- exposure per hour (src/viewshed/exposure.py): predicted pass-by on every segment that can
  see the storefront, weighted by how much of the segment has it in view, how far away it is
  and whether it is ahead of the walker. The range comes from the segments' lower and upper
  pass-by;
- totals over the day or week, and the candidates ranked by exposure and by pass-by.

No ray is cast at request time: the links table is built once per site (`viewshed` extra) and
the API only sums over it. Exposure is visible impressions, not predicted customers (core
rule 8); every response carries the caveats in src/viewshed/exposure.py CAVEATS.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from src.ingest.common import REPO_ROOT
from src.viewshed import exposure as ex

MAX_CANDIDATES = 10
COMPASS_WORDS = [
    "north",
    "north-east",
    "east",
    "south-east",
    "south",
    "south-west",
    "west",
    "north-west",
]


class Candidate(BaseModel):
    lon: float = Field(..., ge=-180, le=180)
    lat: float = Field(..., ge=-90, le=90)
    label: str | None = Field(None, max_length=80)


class CompareRequest(BaseModel):
    candidates: list[Candidate] = Field(
        ...,
        min_length=1,
        max_length=MAX_CANDIDATES,
        examples=[[{"lon": 144.9647, "lat": -37.8140, "label": "candidate A"}]],
    )
    date: dt.date | None = Field(None, description="One day (24 hours, local clock)")
    week_start: dt.date | None = Field(
        None, description="Seven days from this date (168 hours, local clock)"
    )
    variant: Literal["rich", "portable"] = "rich"
    directional: bool = Field(
        True,
        description="Count a face only when it is ahead of the walker (false: either way)",
    )

    @model_validator(mode="after")
    def _one_period(self) -> CompareRequest:
        if (self.date is None) == (self.week_start is None):
            raise ValueError("give exactly one of date or week_start")
        return self

    def hours(self) -> list[pd.Timestamp]:
        start = pd.Timestamp(self.date or self.week_start)
        n = 24 if self.date is not None else 168
        return list(pd.date_range(start, periods=n, freq="h"))


@dataclass
class StorefrontTables:
    """One site's visibility links, face points and measured direction splits."""

    site: str
    area: str
    crs: int
    faces: pd.DataFrame
    links: pd.DataFrame  # segment links, indexed by face_point_id
    splits: pd.DataFrame  # segment_id, is_weekend, hour, split
    settings: dict[str, Any]
    meta: dict[str, Any]

    @classmethod
    def load(cls, site: str, cfg: dict[str, Any] | None = None) -> StorefrontTables:
        """The area `serving.<site>` names, from links.out_dir."""
        from src.viewshed.surface import viewshed_config

        cfg = cfg or viewshed_config()
        area = cfg["serving"][site]
        base = REPO_ROOT / cfg["links"]["out_dir"]
        return cls.from_dir(
            site, area, base / area, base / site / "direction_splits.parquet", cfg
        )

    @classmethod
    def from_dir(
        cls, site: str, area: str, d: Path, splits_path: Path, cfg: dict[str, Any]
    ) -> StorefrontTables:
        if not (d / "visibility_links.parquet").exists():
            raise FileNotFoundError(f"no visibility links for {area} in {d}")
        meta = json.loads((d / "links_meta.json").read_text())
        splits = (
            pd.read_parquet(splits_path)
            if splits_path.exists()
            else pd.DataFrame(columns=["segment_id", "is_weekend", "hour", "split"])
        )
        return cls(
            site=site,
            area=area,
            crs=int(meta["crs"]),
            faces=pd.read_parquet(d / "face_points.parquet"),
            links=pd.read_parquet(d / "visibility_links.parquet").set_index(
                "face_point_id"
            ),
            splits=splits,
            settings=cfg["exposure"],
            meta=meta,
        )

    def to_site_xy(self, lon: float, lat: float) -> tuple[float, float]:
        from pyproj import Transformer

        t = Transformer.from_crs(4326, self.crs, always_xy=True)
        return t.transform(lon, lat)


def model_predictor(
    tables: Any,
    model: Any,
    weather_for: Callable[[list[pd.Timestamp]], pd.DataFrame],
    variant: str,
) -> Callable[[list[str], list[pd.Timestamp]], pd.DataFrame]:
    """predict(segment_ids, hours) with the flow model, built as /predict builds features.
    Segments the site's tables don't hold are left out."""
    from src.api.features import build_features

    def predict(segment_ids: list[str], hours: list[pd.Timestamp]) -> pd.DataFrame:
        known = [s for s in segment_ids if s in tables.segments.index]
        if not known:
            return pd.DataFrame(
                columns=["segment_id", "hour", "predicted", "lower", "upper"]
            )
        rows, x, _ = build_features(tables, known, hours, weather_for(hours), variant)
        out = model.predict(x)
        return pd.DataFrame(
            {
                "segment_id": rows["segment_id"].to_numpy(),
                "hour": pd.to_datetime(rows["ts_local"])
                .dt.tz_localize(None)
                .to_numpy(),
                "predicted": out["predicted"].to_numpy(),
                "lower": out["lower"].to_numpy(),
                "upper": out["upper"].to_numpy(),
            }
        )

    return predict


def segment_labels(site: str) -> Callable[[str], str]:
    """Readable segment names from the site's graph ("High Street (footway)"), or the
    segment ID where the graph isn't held."""
    path = REPO_ROOT / "data/interim/osm" / site / "graph/edges.parquet"
    if not path.exists():
        return str
    names = pd.read_parquet(path, columns=["segment_id", "name", "highway"]).set_index(
        "segment_id"
    )

    def label(segment_id: str) -> str:
        if segment_id not in names.index:
            return segment_id
        row = names.loc[segment_id]
        name = row["name"] if isinstance(row["name"], str) and row["name"] else None
        kind = row["highway"] or "path"
        return f"{name} ({kind})" if name else f"unnamed {kind} {segment_id}"

    return label


def compass_word(deg: float) -> str:
    return COMPASS_WORDS[int(((deg + 22.5) % 360) // 45)]


def split_for(splits: pd.DataFrame, passby: pd.DataFrame, default: float) -> np.ndarray:
    """The measured share walking each row's segment in its drawn direction for that hour,
    else the default."""
    if splits.empty or passby.empty:
        return np.full(len(passby), default)
    h = pd.to_datetime(passby["hour"])
    key = pd.DataFrame(
        {
            "segment_id": passby["segment_id"].to_numpy(),
            "is_weekend": (h.dt.dayofweek >= 5).to_numpy(),
            "hour": h.dt.hour.to_numpy(),
        }
    )
    s = splits.groupby(["segment_id", "is_weekend", "hour"])["split"].mean()
    got = key.join(s, on=["segment_id", "is_weekend", "hour"])["split"]
    return got.fillna(default).to_numpy()


def _curve(df: pd.DataFrame, value: str) -> list[dict[str, Any]]:
    return [
        {
            "hour": pd.Timestamp(r["hour"]).strftime("%Y-%m-%dT%H:%M"),
            value: round(float(r[value]), 1),
            "lower": round(float(r["lower"]), 1),
            "upper": round(float(r["upper"]), 1),
        }
        for _, r in df.iterrows()
    ]


def _total(df: pd.DataFrame, value: str) -> dict[str, float]:
    return {c: round(float(df[c].sum()), 1) for c in (value, "lower", "upper")}


def compare(
    tables: StorefrontTables,
    req: CompareRequest,
    predict: Callable[[list[str], list[pd.Timestamp]], pd.DataFrame],
    segment_label: Callable[[str], str] = str,
    has_sensor: Callable[[str], bool] = lambda s: False,
) -> dict[str, Any]:
    """The comparison. `predict(segment_ids, hours)` returns segment_id, hour, predicted,
    lower, upper (the flow model, as /predict serves it)."""
    s = tables.settings
    faces = tables.faces
    hours = req.hours()
    found: list[dict[str, Any]] = []
    for k, c in enumerate(req.candidates):
        x, y = tables.to_site_xy(c.lon, c.lat)
        hit = ex.snap(faces, x, y, float(s["max_snap_m"]))
        if hit is None:
            found.append(
                {
                    "index": k,
                    "label": c.label,
                    "input": [c.lon, c.lat],
                    "error": f"no building face within {s['max_snap_m']} m in the "
                    f"area this site's visibility links cover ({tables.area})",
                }
            )
            continue
        row, snap_m = hit
        rows = ex.frontage(
            faces, row, float(s["frontage_radius_m"]), float(s["frontage_normal_deg"])
        )
        found.append(
            {
                "index": k,
                "label": c.label,
                "input": [c.lon, c.lat],
                "row": row,
                "snap_m": snap_m,
                "rows": rows,
            }
        )

    ok = [f for f in found if "error" not in f]
    face_ids = sorted(
        {int(i) for f in ok for i in faces["face_point_id"].to_numpy()[f["rows"]]}
    )
    links = tables.links.loc[tables.links.index.intersection(face_ids)].reset_index()
    fronting = {str(faces["segment_id"].iloc[f["row"]]) for f in ok}
    segs = sorted(set(links["segment_id"]) | fronting)
    passby = (
        predict(segs, hours)
        if segs
        else pd.DataFrame(columns=["segment_id", "hour", "predicted", "lower", "upper"])
    )
    passby = passby.copy()
    passby["split"] = split_for(tables.splits, passby, float(s["default_split"]))
    measured = set(tables.splits["segment_id"]) if not tables.splits.empty else set()
    expo = ex.face_exposure(links, passby, directional=req.directional)

    out: list[dict[str, Any]] = []
    for f in found:
        if "error" in f:
            out.append(f)
            continue
        fr = faces.iloc[f["row"]]
        ids = faces["face_point_id"].to_numpy()[f["rows"]]
        seg = str(fr["segment_id"])
        pb = passby[passby["segment_id"] == seg].sort_values("hour")
        e = expo[expo["face_point_id"].isin(ids)]
        # The storefront's exposure: the mean over its face points, hour by hour (a face
        # point no segment sees counts as zero).
        e = (
            (e.groupby("hour")[["exposure", "lower", "upper"]].sum() / len(ids))
            .reindex(pd.Index(hours, name="hour"), fill_value=0.0)
            .reset_index()
        )
        seen_by = links[links["face_point_id"].isin(ids)]["segment_id"].unique()
        out.append(
            {
                "index": f["index"],
                "label": f["label"],
                "input": f["input"],
                "snapped": {
                    "face_point_id": int(fr["face_point_id"]),
                    "lon": float(fr["lon"]),
                    "lat": float(fr["lat"]),
                    "snap_m": round(f["snap_m"], 1),
                    "faces": compass_word(float(fr["normal_deg"])),
                    "frontage_face_points": len(ids),
                    "building_height_m": round(float(fr["building_height_m"]), 1),
                },
                "fronting_segment": {
                    "segment_id": seg,
                    "label": segment_label(seg),
                    "distance_m": round(float(fr["segment_dist_m"]), 1),
                    "has_sensor": bool(has_sensor(seg)),
                },
                "passby": {
                    "hourly": _curve(pb, "predicted"),
                    "total": _total(pb, "predicted"),
                },
                "exposure": {
                    "hourly": _curve(e, "exposure"),
                    "total": _total(e, "exposure"),
                    "seen_from_segments": len(seen_by),
                    "segments_with_measured_split": len(set(seen_by) & measured),
                },
            }
        )

    good = [c for c in out if "error" not in c]
    by_exp = sorted(good, key=lambda c: -c["exposure"]["total"]["exposure"])
    by_pass = sorted(good, key=lambda c: -c["passby"]["total"]["predicted"])
    for r, c in enumerate(by_exp, 1):
        c["rank_exposure"] = r
    for r, c in enumerate(by_pass, 1):
        c["rank_passby"] = r
    return {
        "site": tables.site,
        "area": tables.area,
        "period": {
            "start": hours[0].strftime("%Y-%m-%dT%H:%M"),
            "end": hours[-1].strftime("%Y-%m-%dT%H:%M"),
            "hours": len(hours),
        },
        "variant": req.variant,
        "directional": req.directional,
        "candidates": out,
        "ranking_by_exposure": [c["index"] for c in by_exp],
        "settings": {
            "half_distance_m": s["half_distance_m"],
            "cone_deg": s["cone_deg"] if req.directional else None,
            "default_split": s["default_split"],
            "cutoff_m": tables.meta["links_settings"]["cutoff_m"],
            "face_height_m": tables.meta["links_settings"]["face_height_m"],
            "eye_height_m": tables.meta["links_settings"]["eye_height_m"],
            "frontage_radius_m": s["frontage_radius_m"],
        },
        "sources": {
            "passby": "the flow model's predicted pedestrians per hour, with its 80% range",
            "exposure": (
                "predicted pass-by on the segments that see the storefront, weighted by "
                "the share of each segment with it in view, distance and direction of travel"
            ),
            "direction_split": (
                "measured at count sensors where a linked segment has one; elsewhere an "
                f"even {s['default_split']} split (a labelled default)"
            ),
            "visibility": (
                f"site build {tables.meta.get('built_at', '?')}: buildings as mapped, "
                "no trees, signs or awnings"
            ),
        },
        "caveats": list(ex.CAVEATS),
        "note": (
            "Planning guidance: visible impressions and predicted passers-by, not "
            "predicted customers or sales."
        ),
    }
