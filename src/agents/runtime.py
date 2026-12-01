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
