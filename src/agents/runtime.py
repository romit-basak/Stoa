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

The runtime also answers the graph tools: walking routes between places under a scenario's
edits (scipy's Dijkstra on the stored graph with the edits applied, built once per edit
list), where an entrance would join the network, and why the model predicted a number
(LightGBM's own Tree SHAP, `pred_contrib`, on the run's feature rows, recomputed).
Entrances and added paths are conserved like closures: they change how people spread, not how
many come. Detected path candidates (src/models/segmentation) load from the site's
`detected_paths.parquet` when it exists, for the map and for a planner to confirm one.
"""

from __future__ import annotations

import datetime as dt
import itertools
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from src.agents.adjustment_spec import AdjustmentSpec
from src.agents.event_spec import EventSpec
from src.agents.places import PlaceQuery
from src.agents.scenario import NetworkEdit
from src.features.network_metrics import KERNEL_LOCK
from src.ingest.common import REPO_ROOT
from src.scenarios.new_ids import is_new_id

# One closure-engine recompute at a time per process (FlowRuntime.edited_tables), shared
# with the site builds' network metrics, whose kernels can't run beside these either.
_RECOMPUTE = KERNEL_LOCK


class FlowRuntime:
    def __init__(
        self,
        tables: Any,
        model: Any,
        variant: str = "rich",
        weather: Any = None,
    ) -> None:
        """From tables and a model already loaded (the API's). `weather`, if given, is the
        API's ForecastWeather; without it, the runtime makes its own."""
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
        self._past: pd.DataFrame | None = None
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
                gazetteer.with_detected(gpd.read_parquet(built), self.site)
                if built.exists()
                else gazetteer.build(self.site)
            )
        return self._gaz

    def has_segment(self, segment_id: str) -> bool:
        return segment_id in self.tables.segments.index

    def segment_label(self, segment_id: str) -> str:
        new = getattr(self, "_new_labels", {})
        if segment_id in new:
            return new[segment_id]
        if segment_id not in self._names.index:
            return segment_id
        row = self._names.loc[segment_id]
        name = row["name"] if isinstance(row["name"], str) and row["name"] else None
        kind = row["highway"] or "path"
        return f"{name} ({kind})" if name else f"unnamed {kind} {segment_id}"

    def _weather_for(self, hours: list[pd.Timestamp]) -> pd.DataFrame:
        """Weather covering the hours: the forecast for the last 92 days and the next 16,
        else the archive the release holds (src.api.weather.covering). Hours neither covers
        raise BadHours (a ValueError), which the tools and routes report; they are never
        predicted with the weather missing."""
        from src.api.features import localize
        from src.api.weather import ForecastWeather, covering

        if self._forecast is None:  # outside the API (scripts, replays)
            self._forecast = ForecastWeather(
                self.tables.data_cfg, self.site, interval_vars=self._interval_vars
            )
        times = localize(hours, self.tables.timezone)
        return covering(
            times["ts_utc"], self._forecast, self._archive, self._interval_vars
        )

    @property
    def _interval_vars(self) -> list[str]:
        return self.tables.fcfg["counts_hourly"]["weather_interval_vars"]

    def _archive(self) -> pd.DataFrame:
        """The release's past weather, read once (it never changes in an image)."""
        from src.api.weather import read_archive

        if self._past is None:
            folder = REPO_ROOT / self.tables.data_cfg["raw_dir"] / "weather"
            self._past = read_archive(folder, self.site)
        return self._past

    def edited_tables(self, edits: Sequence[NetworkEdit]) -> Any:
        """The closure engine's tables for an edit list, cached (the recompute takes ~35 s).

        One recompute runs at a time per process. The network kernels are numba
        `parallel=True` functions, and numba's workqueue threading layer (the one left when
        neither TBB nor OpenMP loads, as on macOS) aborts the whole process when two threads
        launch them at once. Each recompute also peaks at a few GB, so running them side by
        side would multiply the memory a request needs (docs/api/resource_use.md).
        """
        from src.scenarios.closures import apply_edits

        key = edits_key(edits)
        if key in self._edited:
            return self._named(self._hit(key), edits)
        with _RECOMPUTE:
            if key in self._edited:  # made while this request waited
                return self._named(self._hit(key), edits)
            edited = apply_edits(self.tables, engine_edits(edits))
            self._edited[key] = edited
            while len(self._edited) > self._cache_size:
                self._edited.popitem(last=False)
            return self._named(edited, edits)

    def _named(self, edited: Any, edits: Sequence[NetworkEdit]) -> Any:
        """Name the new segments from this edit list's labels (the cache key has none)."""
        if getattr(edited, "added", None) is not None and len(edited.added):
            self._name_new(edited, edits)
        return edited

    def _hit(self, key: tuple) -> Any:
        self._edited.move_to_end(key)
        self.cache_hits += 1
        return self._edited[key]

    def _predict(
        self,
        tables: Any,
        segment_ids: list[str],
        hours: list[pd.Timestamp],
        events_off: bool = False,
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
        if events_off:
            from src.simulation.forecast import without_events

            cap = float(self.tables.fcfg["events"].get("max_distance_m", 3000))
            feats = without_events(feats, cap)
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
        events_off: bool = False,
    ) -> pd.DataFrame:
        def pred(tables: Any, ids: list[str]) -> pd.DataFrame:
            if events_off:
                return self._predict(tables, ids, hours, events_off=True)
            return self._predict(tables, ids, hours)

        if not edits:
            return pred(self.tables, segment_ids)
        edited = self.edited_tables(edits)
        segment_ids = with_new_segments(edited, segment_ids)
        new = new_in_graph(edited)
        removed = set(getattr(edited, "removed", edited.closed))
        if not self.conserve_trips or not (removed or new):
            return pred(edited, segment_ids)
        return conserve(
            lambda ids: pred(self.tables, ids),
            lambda ids: pred(edited, ids),
            removed,
            self.near_closure(edited),
            segment_ids,
            new=new,
        )

    def background(
        self,
        edits: Sequence[NetworkEdit],
        segment_ids: list[str],
        hours: list[pd.Timestamp],
    ) -> pd.DataFrame:
        """As `predict`, with every event flag off: the background the event's walkers are
        added to (run_walkers), so the event crowd isn't counted twice. Edits are handled as
        in `predict` (closures and entrances, trips conserved); only the segments asked for
        are returned."""
        out = self._predict_edited(edits, segment_ids, hours, events_off=True)
        return out[out["segment_id"].isin(segment_ids)].reset_index(drop=True)

    def forecast_walkers(
        self,
        spec: Any,
        edits: Sequence[NetworkEdit],
        today: dt.date,
        adjustments: Sequence[AdjustmentSpec] = (),
    ) -> Any:
        """The forecast mode's walkers for a confirmed event spec, routed around the closed
        segments and, with confirmed adjustments, with their segments' route costs changed
        where their conditions hold (src/agents/forecast_walkers.py). The site's routing
        graph and transit layer load on the first call."""
        from src.agents.forecast_walkers import SiteLayers, run_forecast

        if getattr(self, "_layers", None) is None:
            self._layers = SiteLayers(self.site)
        return run_forecast(
            self._layers,
            spec,
            edits,
            today,
            self.tables.timezone,
            adjustments=adjustments,
            context=self.hour_context,
        )

    def near_closure(self, edited: Any) -> set[str]:
        """Segments whose features the edits changed, within conserve_radius_m of an edit (a
        closed or split segment, or a new one; straight line, in the site's metric CRS); all
        of them when it's null.

        Betweenness shifts a little on nearly every segment within the 1,600 m metric radius,
        so the whole changed area is about 13,000 segments for one CBD closure. Scaling all of
        them would put most of the closure's trips back a kilometre away; within 400 m (the
        smallest metric radius) they come back on the nearby streets."""
        changed = set(edited.changed["segment_id"])
        if self.conserve_radius_m is None or not changed:
            return changed
        removed = frozenset(getattr(edited, "removed", edited.closed))
        new = frozenset(new_in_graph(edited))
        cache = getattr(self, "_near", {})
        key = (removed, new, float(self.conserve_radius_m))
        if key not in cache:
            geom = self._geometry()
            added = getattr(edited, "added", None)
            if added is not None and len(added):
                geom = pd.concat([geom, added.set_index("segment_id")["geometry"]])
            ids = [x for x in changed if x in geom.index]
            sites = [x for x in removed | new if x in geom.index]
            where = geom.loc[sites].union_all()
            d = geom.loc[ids].distance(where)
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

    # ---------------------------------------------------------------- the graph tools

    def _graph_edges(self) -> gpd.GeoDataFrame:
        """The stored graph with the columns new segments copy (loaded once)."""
        if getattr(self, "_gedges", None) is None:
            from shapely import STRtree

            from src.features.common import site_settings

            self._gedges = gpd.read_parquet(
                site_settings(self.site).graph_dir / "edges.parquet"
            )
            self._gtree = STRtree(list(self._gedges.geometry))
            served = self._gedges["segment_id"].isin(self.tables.segments.index)
            in_metric = (
                self._gedges["in_metric_graph"].to_numpy(dtype=bool)
                if "in_metric_graph" in self._gedges
                else np.ones(len(self._gedges), dtype=bool)
            )
            self._attachable = in_metric & served.to_numpy()
            self._states: OrderedDict[tuple, Any] = OrderedDict()
            self._routing: OrderedDict[tuple, RouteGraph] = OrderedDict()
        return self._gedges

    def network_state(self, edits: Sequence[NetworkEdit]) -> Any:
        """The network after the edits, structure only (fast; no features recomputed)."""
        from src.scenarios.closures import entrance_settings, network_after

        edges = self._graph_edges()
        key = edits_key(edits)
        if key not in self._states:
            state = network_after(
                edges,
                engine_edits(edits),
                entrance_settings(self.tables.fcfg),
                attachable=self._attachable,
                tree=self._gtree,
            )
            self._states[key] = state
            while len(self._states) > 16:
                self._states.popitem(last=False)
        self._states.move_to_end(key)
        # Named on every call: the key leaves labels out, so a preview's state (no label)
        # is reused once the user confirms the edit with one.
        self._name_new(self._states[key], edits)
        return self._states[key]

    def _name_new(self, state: Any, edits: Sequence[NetworkEdit]) -> None:
        labels = {e.ref: e.label or e.ref.replace("-", " ") for e in edits if e.ref}
        names = getattr(self, "_new_labels", {})
        for r in state.added.itertuples():
            ent = labels.get(r.entrance, r.entrance)
            if r.kind == "link":
                names[r.segment_id] = f"new entrance link ({ent})"
            elif r.kind == "path":
                names[r.segment_id] = f"new path ({ent})"
            else:
                part = "first" if r.part == 0 else "second"
                names[r.segment_id] = (
                    f"{self.segment_label(r.template)}, {part} part, split at {ent}"
                )
        self._new_labels = names

    def entrance_preview(
        self, edits: Sequence[NetworkEdit], point: tuple[float, float], ref: str
    ) -> dict[str, Any]:
        """Where an entrance at `point` would join the network after `edits`: the segment it
        joins, the link's length and whether it splits that segment. Raises EntranceTooFar."""
        state = self.network_state(
            [*edits, NetworkEdit(kind="add_entrance", point=point, ref=ref)]
        )
        link = state.added.set_index("segment_id").loc[ref]
        joins = link["joins"]
        split = bool((state.added["entrance"] == ref).sum() > 1)
        parent = link["template"] if split else joins
        return {
            "joins": joins,
            "joins_label": self.segment_label(parent),
            "link_m": float(link["length_m"]),
            "split": split,
        }

    def path_preview(
        self,
        edits: Sequence[NetworkEdit],
        line: Sequence[tuple[float, float]],
        ref: str,
    ) -> dict[str, Any]:
        """Where a path along `line` would join the network after `edits`: its length and,
        for each end in the line's order, the segment it joins (None for a free dead end),
        that segment's label, the gap from the drawn end and whether it splits that segment.
        Raises PathNotJoined (an EntranceTooFar) when neither end joins."""
        state = self.network_state(
            [*edits, NetworkEdit(kind="add_path", line=tuple(line), ref=ref)]
        )
        p = state.added.set_index("segment_id").loc[ref]
        ends = []
        for x in state.paths()[ref]:
            joins = x["joins"]
            parent = None
            if joins is not None:
                row = state.added.set_index("segment_id")
                parent = row.loc[joins, "template"] if joins in row.index else joins
            ends.append(
                {
                    "joins": joins,
                    "joins_label": self.segment_label(parent) if parent else None,
                    "gap_m": float(x["gap_m"]),
                    "split": bool(x["split"]),
                }
            )
        return {"length_m": float(p["length_m"]), "ends": ends}

    def detected_paths(self) -> gpd.GeoDataFrame:
        """The site's detected path candidates (src/models/segmentation vectorize), in WGS84:
        candidate_id, length_m, mean_probability, model_version, imagery, imagery_date,
        geometry. Empty when the site has none. These are model output for a planner to
        check; nothing here adds one to a scenario."""
        if getattr(self, "_detected", None) is None:
            self._detected = load_detected_paths(self.site)
        return self._detected

    def detected_line(self, candidate_id: str) -> list[tuple[float, float]] | None:
        """A detected candidate's line ([lon, lat] points), or None if there's no such id."""
        d = self.detected_paths()
        hit = d[d["candidate_id"] == candidate_id]
        if hit.empty:
            return None
        return [(float(x), float(y)) for x, y, *_ in hit.geometry.iloc[0].coords]

    def new_geometries(self, edits: Sequence[NetworkEdit]) -> dict[str, Any]:
        """GeoJSON geometry (WGS84) of the new segments after the edits."""
        from shapely.geometry import mapping

        added = self.network_state(edits).added
        if not len(added):
            return {}
        g = added.set_index("segment_id").geometry.to_crs(4326)
        return {s: mapping(x) for s, x in g.items()}

    def route_graph(self, edits: Sequence[NetworkEdit]) -> RouteGraph:
        edges = self._graph_edges()
        key = edits_key(edits)
        if key not in self._routing:
            state = self.network_state(edits)
            kept = edges[~edges["segment_id"].isin(state.removed)]
            g = RouteGraph.build(
                pd.concat([kept, state.in_graph()[edges.columns]], ignore_index=True),
                main=None if not edits else self.route_graph([]).main_nodes,
            )
            self._routing[key] = g
            while len(self._routing) > 16:
                self._routing.popitem(last=False)
        self._routing.move_to_end(key)
        return self._routing[key]

    def route(
        self,
        edits: Sequence[NetworkEdit],
        origin: dict[str, Any],
        destination: dict[str, Any],
    ) -> dict[str, Any]:
        """The shortest walk between two endpoints after the edits.

        An endpoint is {"segment_id": ...} (the walk starts or ends at its nearer end) or
        {"point": [lon, lat]} (snapped to the nearest node of the network's main part, or of
        a new segment, within routes.max_snap_m). Returns connected, length_m, segment_ids
        and each end's snap distance; an endpoint that isn't in this network gives
        connected=None.
        """
        from src.agents.event_spec import agents_config

        max_snap = float(agents_config().get("routes", {}).get("max_snap_m", 150))
        g = self.route_graph(edits)
        ends = []
        for which, end in (("origin", origin), ("destination", destination)):
            if "segment_id" in end:
                nodes = g.segment_nodes(end["segment_id"])
                if not nodes and edits:
                    # Closed or split here: its ends, if they're still in this network.
                    base = self.route_graph([])
                    ids = base.node_ids[base.segment_nodes(end["segment_id"])]
                    nodes = g.positions(ids)
                ends.append((nodes, 0.0))
            else:
                xy = (
                    gpd.GeoSeries(
                        gpd.points_from_xy([end["point"][0]], [end["point"][1]]),
                        crs=4326,
                    )
                    .to_crs(self._graph_edges().crs)
                    .iloc[0]
                )
                node, d = g.snap((xy.x, xy.y))
                if d > max_snap:
                    raise PointTooFar(
                        f"the {which} is {d:.0f} m from the nearest walkable path; "
                        f"routes start within {max_snap:.0f} m of one"
                    )
                ends.append(([node], d))
        (src, d0), (dst, d1) = ends
        out = {"snap_m": [d0, d1], "speed_mps": walking_speed()}
        if not src or not dst:
            return {**out, "connected": None, "length_m": None, "segment_ids": []}
        length, segs = g.shortest(src, dst)
        return {
            **out,
            "connected": length is not None,
            "length_m": length,
            "segment_ids": segs,
        }

    def segment_name(self, segment_id: str) -> str | None:
        """The street name of a stored segment, if it has one."""
        if segment_id not in self._names.index:
            return None
        name = self._names.at[segment_id, "name"]
        return name if isinstance(name, str) and name else None

    def explain(
        self, edits: Sequence[NetworkEdit], segment_id: str, hour: pd.Timestamp
    ) -> dict[str, Any]:
        """Tree SHAP contributions (LightGBM's `pred_contrib`) of the mean model for one
        segment and hour, on the features the run used (the edits' tables).

        The mean model is Poisson, so contributions are on the log scale: the prediction is
        exp(bias + their sum). Returns columns, values, contributions, bias and predicted.
        """
        from src.api.features import build_features

        mean = getattr(getattr(self.model, "predictor", None), "bundle", None)
        mean = getattr(mean, "mean", None)
        if mean is None or not hasattr(mean, "booster_"):
            raise NotImplementedError("explanations need the LightGBM flow model")
        tables = self.edited_tables(edits) if edits else self.tables
        _, feats, _ = build_features(
            tables, [segment_id], [hour], self._weather_for([hour]), self.variant
        )
        x = feats[self.model.columns].to_numpy(dtype="float32")
        contrib = np.asarray(mean.predict(x, pred_contrib=True))[0]
        return {
            "columns": list(self.model.columns),
            "values": x[0].astype(float),
            "contributions": contrib[:-1].astype(float),
            "bias": float(contrib[-1]),
            "predicted": float(np.exp(contrib.sum())),
        }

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


def conserve(
    base,
    edited,
    closed: set[str],
    changed: set[str],
    segment_ids: list[str],
    new: set[str] = frozenset(),
):
    """Edited predictions for `segment_ids`, with the affected area's total kept at its base
    total in every hour.

    `base(ids)` and `edited(ids)` predict on the base and edited tables. The affected area is
    the closed segments plus the segments whose features changed. Each hour, the open affected
    segments' predictions (and their ranges) are scaled by base total over the whole area,
    closed segments included, divided by the edited total over the open ones. Segments outside
    the area are predicted on the edited tables and left as they are. `closed` also holds
    segments split by an entrance (out of the network, like closed ones); `new` the segments
    that exist only in the edited network (an entrance's link and pieces), which are in the
    edited total only.
    """
    area = sorted(closed | changed | set(new))
    open_area = [s for s in area if s not in closed]
    # The base network has none of the new segments, including a piece split again later
    # (out of the edited network, so in `closed` rather than `new`).
    b = (
        base([s for s in area if s not in new and not is_new_id(s)])
        .groupby("hour")["predicted"]
        .sum()
    )
    e_area = edited(open_area)
    e = e_area.groupby("hour")["predicted"].sum()
    factor = (b / e).replace([float("inf")], 1.0).fillna(1.0)
    inside = [s for s in segment_ids if s in open_area]
    outside = [s for s in segment_ids if s not in area]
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


# --------------------------------------------------------------------------------------------
# Edits, new segments and routes
# --------------------------------------------------------------------------------------------


class PointTooFar(ValueError):
    """A route endpoint too far from the walking network."""


def edits_key(edits: Sequence[NetworkEdit]) -> tuple:
    """A hashable key for an edit list (the caches). A path's line is part of it: two paths
    with the same ref but different lines are different networks."""
    return tuple(
        (
            e.kind,
            tuple(e.segment_ids),
            e.point,
            e.ref,
            _line(getattr(e, "line", None)),
        )
        for e in edits
    )


def _line(line: Any) -> tuple[tuple[float, float], ...] | None:
    return None if line is None else tuple(tuple(map(float, p)) for p in line)


def engine_edits(edits: Sequence[NetworkEdit]) -> list[Any]:
    from src.scenarios.closures import Edit

    return [
        Edit(
            kind=e.kind,
            segment_ids=tuple(e.segment_ids),
            point=getattr(e, "point", None),
            ref=getattr(e, "ref", None),
            label=getattr(e, "label", None),
            line=_line(getattr(e, "line", None)),
            candidate_id=getattr(e, "candidate_id", None),
        )
        for e in edits
    ]


def new_in_graph(edited: Any) -> set[str]:
    """The new segments (entrance links and pieces) in the edited network."""
    added = getattr(edited, "added", None)
    if added is None or not len(added):
        return set()
    removed = set(getattr(edited, "removed", edited.closed))
    return {s for s in added["segment_id"] if s not in removed}


def with_new_segments(edited: Any, segment_ids: list[str]) -> list[str]:
    """The ids to predict: a segment an entrance or a path split is replaced by its open
    pieces, and every entrance link and added path in the network is added (a run should
    show them)."""
    split = getattr(edited, "split", {}) or {}
    new = new_in_graph(edited)
    if not split and not new:
        return segment_ids

    def leaves(s: str) -> list[str]:
        if s in split:
            return [x for p in split[s] for x in leaves(p)]
        return [s]

    out = [x for s in segment_ids for x in leaves(s) if x not in edited.closed]
    links = [
        s
        for s in edited.added["segment_id"]
        if s in new and s.startswith(("entrance-", "path-"))
    ]
    return list(dict.fromkeys(out + links))


DETECTED_COLUMNS = [
    "candidate_id",
    "length_m",
    "mean_probability",
    "model_version",
    "imagery",
    "imagery_date",
    "geometry",
]


def load_detected_paths(site: str) -> gpd.GeoDataFrame:
    """`<processed>/detected_paths.parquet` for the site, in WGS84, or an empty frame."""
    from src.features.common import site_settings

    path = site_settings(site).processed / "detected_paths.parquet"
    if not path.exists():
        return gpd.GeoDataFrame(
            {c: [] for c in DETECTED_COLUMNS if c != "geometry"},
            geometry=[],
            crs=4326,
        )
    d = gpd.read_parquet(path)
    keep = [c for c in DETECTED_COLUMNS if c in d.columns]
    return d[keep].to_crs(4326).reset_index(drop=True)


def walking_speed() -> float:
    """The forecast mode's walking speed (configs/simulation.yaml forecast.speed_mps)."""
    import yaml

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "simulation.yaml").read_text())
    return float(cfg["forecast"]["speed_mps"])


class RouteGraph:
    """An undirected walking graph for shortest routes (scipy), keeping the shortest of
    parallel segments, as the transit and venue distances do."""

    def __init__(
        self,
        matrix: Any,
        node_ids: np.ndarray,
        xy: np.ndarray,
        seg_ends: dict[str, tuple[int, int]],
        pair_seg: dict[tuple[int, int], str],
        main_nodes: set[int],
        snap_nodes: np.ndarray,
    ) -> None:
        from scipy.spatial import cKDTree

        self.matrix = matrix
        self.node_ids = node_ids
        self.xy = xy
        self.seg_ends = seg_ends
        self.pair_seg = pair_seg
        self.main_nodes = main_nodes
        self.snap_nodes = snap_nodes
        self.tree = cKDTree(xy[snap_nodes])

    @classmethod
    def build(cls, edges: pd.DataFrame, main: set[int] | None = None) -> RouteGraph:
        """From edges with u, v, length_m and geometry. Points snap to nodes in `main` (node
        ids; default this graph's largest connected part) or on a new segment (negative
        node ids)."""
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        u = edges["u"].to_numpy(dtype=np.int64)
        v = edges["v"].to_numpy(dtype=np.int64)
        node_ids, inv = np.unique(np.concatenate([u, v]), return_inverse=True)
        ui, vi = inv[: len(u)], inv[len(u) :]
        xy = np.zeros((len(node_ids), 2))
        first = np.array([g.coords[0][:2] for g in edges.geometry])
        last = np.array([g.coords[-1][:2] for g in edges.geometry])
        xy[ui], xy[vi] = first, last
        w = np.maximum(edges["length_m"].to_numpy(dtype=np.float64), 1e-3)
        df = pd.DataFrame(
            {
                "a": np.minimum(ui, vi),
                "b": np.maximum(ui, vi),
                "w": w,
                "s": edges["segment_id"].to_numpy(),
            }
        )
        df = df[df["a"] != df["b"]].sort_values(["w", "s"])
        best = df.drop_duplicates(["a", "b"])
        n = len(node_ids)
        rows = np.concatenate([best["a"], best["b"]])
        cols = np.concatenate([best["b"], best["a"]])
        matrix = csr_matrix((np.tile(best["w"].to_numpy(), 2), (rows, cols)), (n, n))
        pair_seg = dict(zip(zip(best["a"], best["b"]), best["s"]))
        seg_ends = dict(zip(edges["segment_id"], zip(ui.tolist(), vi.tolist())))
        if main is None:
            _, labels = connected_components(matrix, directed=False)
            big = np.argmax(np.bincount(labels))
            main = set(node_ids[labels == big].tolist())
        snap = np.flatnonzero(np.isin(node_ids, list(main)) | (node_ids < 0))
        return cls(matrix, node_ids, xy, seg_ends, pair_seg, set(main), snap)

    def segment_nodes(self, segment_id: str) -> list[int]:
        return list(self.seg_ends.get(segment_id, ()))

    def positions(self, node_ids: np.ndarray) -> list[int]:
        """Positions of the node ids that are in this graph."""
        i = np.searchsorted(self.node_ids, node_ids)
        ok = (i < len(self.node_ids)) & (
            self.node_ids[np.minimum(i, len(self.node_ids) - 1)] == node_ids
        )
        return i[ok].tolist()

    def snap(self, xy: tuple[float, float]) -> tuple[int, float]:
        d, i = self.tree.query(xy)
        return int(self.snap_nodes[i]), float(d)

    def shortest(
        self, src: list[int], dst: list[int]
    ) -> tuple[float | None, list[str]]:
        """Length and segments of the shortest walk from any of `src` to any of `dst`
        (node positions); (None, []) when they aren't connected."""
        from scipy.sparse.csgraph import dijkstra

        dist, pred, _ = dijkstra(
            self.matrix,
            directed=False,
            indices=list(dict.fromkeys(src)),
            min_only=True,
            return_predecessors=True,
        )
        best = min(dst, key=lambda j: dist[j])
        if not np.isfinite(dist[best]):
            return None, []
        path = [best]
        while pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        path.reverse()
        segs = [
            self.pair_seg[(min(a, b), max(a, b))] for a, b in itertools.pairwise(path)
        ]
        return float(dist[best]), segs
