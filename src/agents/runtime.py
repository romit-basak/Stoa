"""The real `Runtime` behind the agent's tools: the flow model, the site's tables, and the
closure engine (src/scenarios/closures.py).

Predictions are made exactly as the API makes them (src/api/features.py build_features, then
the model). With confirmed closures, the closure engine first recomputes the network features
they change; the closed segments themselves are reported as closed, not predicted. Confirmed
adjustments are applied last, beside the base figures (src/agents/adjust.py).

Trips are conserved around a closure (configs/agents.yaml, `closures.conserve_trips`). The flow
model predicts each segment from its surroundings and doesn't keep the number of trips fixed:
closing a busy path lowers the whole area's total. A closure changes where people walk, not how
many come, so for each hour the open segments the closure affected (those whose features
changed, within `conserve_radius_m` of a closed segment) are scaled together so that their
total equals the base total over the same area, closed segments included. The model still
decides which streets gain and which lose; the scaling is a labelled assumption. Recomputed
tables are cached per edit list, so only the first run of a scenario's closures pays for the
recompute.
"""

from __future__ import annotations

import datetime as dt
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import geopandas as gpd
import pandas as pd

from src.agents.adjustment_spec import AdjustmentSpec
from src.agents.event_spec import EventSpec
from src.agents.places import PlaceQuery
from src.agents.scenario import NetworkEdit
from src.ingest.common import REPO_ROOT


class FlowRuntime:
    def __init__(
        self,
        tables: Any,
        model: Any,
        variant: str = "rich",
        weather: Any = None,
    ) -> None:
        """From tables and a model already loaded (the API's). `weather`, if given, is the
        API's ForecastWeather; without it, past days use the archive (as replays do)."""
        self.tables = tables
        self.site = tables.site
        self.variant = variant
        self.model = model
        self.model_label = model.label
        self._forecast = weather
        self._names = pd.read_parquet(
            REPO_ROOT / "data/interim/osm" / self.site / "graph/edges.parquet",
            columns=["segment_id", "name", "highway"],
        ).set_index("segment_id")
        self._gaz: gpd.GeoDataFrame | None = None
        self._weather: dict[dt.date, pd.DataFrame] = {}
        from src.agents.event_spec import agents_config

        ccfg = agents_config().get("closures", {})
        self.conserve_trips = bool(ccfg.get("conserve_trips", True))
        self.conserve_radius_m = ccfg.get("conserve_radius_m", 400)
        self._cache_size = int(ccfg.get("cache_size", 8))
        self._edited: OrderedDict[tuple, Any] = OrderedDict()
        self.cache_hits = 0

    @classmethod
    def load(
        cls, model_uri: str, site: str | None = None, variant: str = "rich"
    ) -> FlowRuntime:
        """Load the site's tables and the model from scratch (outside the API)."""
        from src.api import model as model_mod
        from src.api.features import SiteTables

        return cls(SiteTables.load(site), model_mod.load(variant, model_uri), variant)

    def gazetteer(self) -> gpd.GeoDataFrame:
        """The pipeline's copy when there is one, else built from the extract."""
        from src.agents import gazetteer

        if self._gaz is None:
            built = self.tables.feats / "gazetteer.parquet"
            self._gaz = (
                gpd.read_parquet(built)
                if built.exists()
                else gazetteer.build(self.site)
            )
        return self._gaz

    def has_segment(self, segment_id: str) -> bool:
        return segment_id in self.tables.segments.index

    def segment_label(self, segment_id: str) -> str:
        if segment_id not in self._names.index:
            return segment_id
        row = self._names.loc[segment_id]
        name = row["name"] if isinstance(row["name"], str) and row["name"] else None
        kind = row["highway"] or "path"
        return f"{name} ({kind})" if name else f"unnamed {kind} {segment_id}"

    def _weather_for(self, hours: list[pd.Timestamp]) -> pd.DataFrame:
        from src.api.features import localize
        from src.simulation.forecast_run import weather_for

        day = hours[0].date()
        if self._forecast is not None and day >= dt.date.today():
            times = localize(hours, self.tables.timezone)
            return self._forecast.for_hours(times["ts_utc"])
        if day not in self._weather:
            self._weather[day] = weather_for(self.tables, day)
        return self._weather[day]

    def edited_tables(self, edits: Sequence[NetworkEdit]) -> Any:
        """The closure engine's tables for an edit list, cached (the recompute takes ~35 s)."""
        from src.scenarios.closures import Edit, apply_edits

        key = tuple((e.kind, tuple(e.segment_ids)) for e in edits)
        if key in self._edited:
            self._edited.move_to_end(key)
            self.cache_hits += 1
            return self._edited[key]
        edited = apply_edits(
            self.tables, [Edit(kind=e.kind, segment_ids=e.segment_ids) for e in edits]
        )
        self._edited[key] = edited
        while len(self._edited) > self._cache_size:
            self._edited.popitem(last=False)
        return edited

    def _predict(
        self, tables: Any, segment_ids: list[str], hours: list[pd.Timestamp]
    ) -> pd.DataFrame:
        from src.api.features import build_features

        if not segment_ids:
            return pd.DataFrame(
                columns=["segment_id", "hour", "predicted", "lower", "upper"]
            )
        weather = self._weather_for(hours)
        rows, feats, _ = build_features(
            tables, segment_ids, hours, weather, self.variant
        )
        pred = self.model.predict(feats)
        return pd.DataFrame(
            {
                "segment_id": rows["segment_id"].to_numpy(),
                "hour": pd.to_datetime(rows["ts_local"])
                .dt.tz_localize(None)
                .to_numpy(),
                "predicted": pred["predicted"].to_numpy(),
                "lower": pred["lower"].to_numpy(),
                "upper": pred["upper"].to_numpy(),
            }
        )

    def predict(
        self,
        edits: Sequence[NetworkEdit],
        segment_ids: list[str],
        hours: list[pd.Timestamp],
        adjustments: Sequence[AdjustmentSpec] = (),
        event: EventSpec | None = None,
    ) -> pd.DataFrame:
        """The base predictions; with adjustments, also the adjusted columns beside them
        (src/agents/adjust.py apply), applied after any trip conservation."""
        pred = self._predict_edited(edits, segment_ids, hours)
        if not adjustments:
            return pred
        from src.agents.adjust import apply

        return apply(pred, self.hour_context(hours), adjustments, event)

    def hour_context(self, hours: list[pd.Timestamp]) -> pd.DataFrame:
        """Sun elevation, precipitation and temperature per hour, the values the model reads
        for those hours (adjust.HOUR_CONTEXT), indexed by the naive local hour."""
        from src.api.features import localize
        from src.features import counts_hourly as ch

        t = self.tables
        cfg = t.fcfg["counts_hourly"]
        times = localize(hours, t.timezone)
        sun = ch.time_features(times, t.holidays, t.school, t.uni, t.center, cfg)
        wx = ch.weather_for_counts(
            times["ts_utc"], self._weather_for(hours), cfg["weather_interval_vars"]
        ).reindex(columns=["wx_precipitation", "wx_temperature_2m"])
        return pd.DataFrame(
            {
                "sun_elevation_deg": sun["sun_elevation_deg"].to_numpy(float),
                "precipitation_mm": wx["wx_precipitation"].to_numpy(float),
                "temperature_c": wx["wx_temperature_2m"].to_numpy(float),
            },
            index=pd.DatetimeIndex(hours),
        )

    def _predict_edited(
        self,
        edits: Sequence[NetworkEdit],
        segment_ids: list[str],
        hours: list[pd.Timestamp],
    ) -> pd.DataFrame:
        if not edits:
            return self._predict(self.tables, segment_ids, hours)
        edited = self.edited_tables(edits)
        if not self.conserve_trips or not edited.closed:
            return self._predict(edited, segment_ids, hours)
        return conserve(
            lambda ids: self._predict(self.tables, ids, hours),
            lambda ids: self._predict(edited, ids, hours),
            set(edited.closed),
            self.near_closure(edited),
            segment_ids,
        )

    def near_closure(self, edited: Any) -> set[str]:
        """Segments whose features the closure changed, within conserve_radius_m of a closed
        segment (straight line, in the site's metric CRS); all of them when it's null.

        Betweenness shifts a little on nearly every segment within the 1,600 m metric radius,
        so the whole changed area is about 13,000 segments for one CBD closure. Scaling all of
        them would put most of the closure's trips back a kilometre away; within 400 m (the
        smallest metric radius) they come back on the nearby streets."""
        changed = set(edited.changed["segment_id"])
        if self.conserve_radius_m is None or not changed:
            return changed
        cache = getattr(self, "_near", {})
        key = (frozenset(edited.closed), float(self.conserve_radius_m))
        if key not in cache:
            geom = self._geometry()
            ids = [x for x in changed if x in geom.index]
            closed = geom.loc[[x for x in edited.closed if x in geom.index]].union_all()
            d = geom.loc[ids].distance(closed)
            cache[key] = set(d[d <= float(self.conserve_radius_m)].index)
            self._near = cache
        return cache[key]

    def _geometry(self) -> gpd.GeoSeries:
        if getattr(self, "_geom", None) is None:
            self._geom = gpd.read_parquet(
                REPO_ROOT / "data/interim/osm" / self.site / "graph/edges.parquet",
                columns=["segment_id", "geometry"],
            ).set_index("segment_id")["geometry"]
        return self._geom

    def find_places(self, query: PlaceQuery) -> list[dict[str, Any]]:
        from src.agents.event_spec import agents_config
        from src.agents.resolve_place import clear_winner, resolve

        cfg = agents_config()
        north = cfg.get("sites", {}).get(self.site, {}).get("grid_north_deg", 0.0)
        cands = resolve(query, self.gazetteer(), cfg, grid_north_deg=north)
        top = cands[: cfg["places"].get("max_candidates", 5)]
        clear = clear_winner(cands, cfg["places"]["clear_margin"])
        return [
            {
                "place_id": c.place_id,
                "name": c.name,
                "kind": c.kind,
                "reason": c.reason,
                "point": [c.lon, c.lat],
                "clear": clear and i == 0,
            }
            for i, c in enumerate(top)
        ]


def conserve(base, edited, closed: set[str], changed: set[str], segment_ids: list[str]):
    """Edited predictions for `segment_ids`, with the affected area's total kept at its base
    total in every hour.

    `base(ids)` and `edited(ids)` predict on the base and edited tables. The affected area is
    the closed segments plus the segments whose features changed. Each hour, the open affected
    segments' predictions (and their ranges) are scaled by base total over the whole area,
    closed segments included, divided by the edited total over the open ones. Segments outside
    the area are predicted on the edited tables and left as they are.
    """
    area = sorted(closed | changed)
    open_area = [s for s in area if s not in closed]
    b = base(area).groupby("hour")["predicted"].sum()
    e_area = edited(open_area)
    e = e_area.groupby("hour")["predicted"].sum()
    factor = (b / e).replace([float("inf")], 1.0).fillna(1.0)
    inside = [s for s in segment_ids if s in changed and s not in closed]
    outside = [s for s in segment_ids if s not in changed and s not in closed]
    scaled = e_area[e_area["segment_id"].isin(inside)].copy()
    f = scaled["hour"].map(factor).to_numpy()
    for c in ("predicted", "lower", "upper"):
        scaled[c] = scaled[c].to_numpy() * f
    out = pd.concat([scaled, edited(outside)], ignore_index=True)
    order = {s: i for i, s in enumerate(segment_ids)}
    return out.sort_values(
        ["segment_id", "hour"],
        key=lambda c: c.map(order) if c.name == "segment_id" else c,
    ).reset_index(drop=True)
