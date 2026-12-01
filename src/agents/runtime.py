"""The real `Runtime` behind the agent's tools: the flow model, the site's tables, and the
closure engine (src/scenarios/closures.py).

Predictions are made exactly as the API makes them (src/api/features.py build_features, then
the model). With confirmed closures, the closure engine first recomputes the network features
they change; the closed segments themselves are reported as closed, not predicted.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import geopandas as gpd
import pandas as pd

from src.agents.places import PlaceQuery
from src.agents.scenario import NetworkEdit
from src.ingest.common import REPO_ROOT


class FlowRuntime:
    def __init__(self, model_uri: str, site: str | None = None, variant: str = "rich"):
        from src.api import model as model_mod
        from src.api.features import SiteTables

        self.tables = SiteTables.load(site)
        self.site = self.tables.site
        self.variant = variant
        self.model = model_mod.load(variant, model_uri)
        self.model_label = self.model.label
        edges = pd.read_parquet(
            REPO_ROOT / "data/interim/osm" / self.site / "graph/edges.parquet",
            columns=["segment_id", "name", "highway"],
        ).set_index("segment_id")
        self._names = edges
        self._gaz: gpd.GeoDataFrame | None = None
        self._weather: dict[dt.date, pd.DataFrame] = {}

    def has_segment(self, segment_id: str) -> bool:
        return segment_id in self.tables.segments.index

    def segment_label(self, segment_id: str) -> str:
        if segment_id not in self._names.index:
            return segment_id
        row = self._names.loc[segment_id]
        name = row["name"] if isinstance(row["name"], str) and row["name"] else None
        kind = row["highway"] or "path"
        return f"{name} ({kind})" if name else f"unnamed {kind} {segment_id}"

    def _weather_for(self, day: dt.date) -> pd.DataFrame:
        from src.simulation.forecast_run import weather_for

        if day not in self._weather:
            self._weather[day] = weather_for(self.tables, day)
        return self._weather[day]

    def predict(
        self,
        edits: Sequence[NetworkEdit],
        segment_ids: list[str],
        hours: list[pd.Timestamp],
    ) -> pd.DataFrame:
        from src.api.features import build_features

        tables = self.tables
        if edits:
            from src.scenarios.closures import Edit, apply_edits

            tables = apply_edits(
                self.tables,
                [Edit(kind=e.kind, segment_ids=e.segment_ids) for e in edits],
            )
        weather = self._weather_for(hours[0].date())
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

    def find_places(self, query: PlaceQuery) -> list[dict[str, Any]]:
        from src.agents import gazetteer
        from src.agents.event_spec import agents_config
        from src.agents.resolve_place import resolve

        if self._gaz is None:
            # The pipeline's copy when there is one, else built from the extract.
            built = self.tables.feats / "gazetteer.parquet"
            self._gaz = (
                gpd.read_parquet(built)
                if built.exists()
                else gazetteer.build(self.site)
            )
        cfg = agents_config()
        north = cfg.get("sites", {}).get(self.site, {}).get("grid_north_deg", 0.0)
        return [
            {"place_id": c.place_id, "name": c.name, "kind": c.kind, "reason": c.reason}
            for c in resolve(query, self._gaz, cfg, grid_north_deg=north)
        ][: cfg["places"].get("max_candidates", 5)]
