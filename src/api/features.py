"""The flow model's input features for any segment and hour, built as training builds them.

A model sees its features only through this module at serving time and only through
src/features/training_frame.py at training time, so the two must agree column for column
(tests/api/test_parity.py checks it on real training rows). Wherever possible this module
calls the training code itself rather than re-implementing it:

- segment features (network, amenities, land use): sensor_osm_features in training, which
  is rows of osm_segment_features; here osm_segment_features by segment_id;
- calendar, sun, COVID and Metro Tunnel flags: counts_hourly.time_features, same calendars;
- weather: counts_hourly.weather_for_counts, on the archive in training, the forecast here;
- shade and events: training_frame.shade_columns and event_columns;
- slope and elevation (rich): sensor_steepness per sensor in training, segment_steepness
  per segment here (the sensor's own values where one sits on the segment);
- the Metro Tunnel stations' distance before they opened: training_frame.design_matrix's cap.

Every response says where its inputs came from (CLAUDE.md core rule 3): the weather source,
calendar years the school and university calendars don't cover, and how each segment's slope
was found.

Any built site can be served, not only the training site. Its school and university calendars
come from `calendars.terms` in configs/data.yaml, and `sites.<site>.serve_variants` limits the
variants it serves: a site without Melbourne's own layers or slope table is served with the
portable model only, and its predictions are an unvalidated transfer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.api import event_inputs as ei
from src.api.timing import stage
from src.features import counts_hourly as ch
from src.features import training_frame as tf
from src.features.common import load_features_config
from src.ingest.common import REPO_ROOT, load_config

STEEPNESS = ["slope_pct", "slope_pct_local_mean", "elevation_m"]
VARIANTS = ("rich", "portable")
CALENDAR_FLAGS = {
    "school": ["school_term"],
    "university": ["uni_teaching", "uni_exams"],
}


class UnknownSegments(LookupError):
    def __init__(self, segments: list[str]) -> None:
        super().__init__(f"unknown segment_id: {', '.join(segments[:10])}")
        self.segments = segments


class BadHours(ValueError):
    pass


class VariantNotServed(ValueError):
    pass


def named_semester_ranges(
    path: Path, prefixes: list[str] | None = None
) -> tuple[dict[str, list[tuple[str, str]]], set[int]]:
    """counts_hourly.uni_ranges for a calendar keyed by semester name (fall_2026: {...}).

    Keeps semesters whose name starts with one of `prefixes` (all when None). The years are
    left empty: such a calendar bounds what it describes with `covers` (site_calendars).
    """
    sems = yaml.safe_load(path.read_text())["semesters"]
    out: dict[str, list[tuple[str, str]]] = {"teaching": [], "break": [], "exams": []}
    for name, sem in sems.items():
        if prefixes and not str(name).startswith(tuple(prefixes)):
            continue
        for key, ranges in out.items():
            if key in sem:
                start, end = sem[key]
                ranges.append((str(start), str(end)))
    return out, set()


def site_calendars(
    site: str, data_cfg: dict[str, Any]
) -> tuple[tuple, tuple, set[int], dict[str, tuple[str, str]]]:
    """(school, uni, years both cover, covers) for a site, from `calendars.terms`.

    school and uni are what counts_hourly.time_features takes. `covers` maps "school" and
    "university" to the date range a file describes, for files that give one; the flags are
    missing outside it. A site with no entry gets empty calendars, so its flags are missing.
    """
    spec = data_cfg.get("calendars", {}).get("terms", {}).get(site, {})
    school: tuple = ([], set())
    uni: tuple = ({"teaching": [], "break": [], "exams": []}, set())
    covers: dict[str, tuple[str, str]] = {}
    for kind in ("school", "university"):
        c = spec.get(kind)
        if not c:
            continue
        path = REPO_ROOT / c["file"]
        if kind == "school":
            school = ch.school_term_ranges(path)
        elif c.get("format", "by_year") == "named":
            uni = named_semester_ranges(path, c.get("semesters"))
        else:
            uni = ch.uni_ranges(path)
        rng = yaml.safe_load(path.read_text()).get("covers")
        if rng:
            covers[kind] = (str(rng[0]), str(rng[1]))
            # Every year the range touches, so time_features keeps the flags; the range
            # itself then masks the dates outside it (features_for_rows).
            span = set(range(int(str(rng[0])[:4]), int(str(rng[1])[:4]) + 1))
            if kind == "school":
                school = (school[0], set(school[1]) | span)
            else:
                uni = (uni[0], set(uni[1]) | span)
    years = set(school[1]) & set(uni[1])
    return school, uni, years, covers


def mask_uncovered(
    time: pd.DataFrame, covers: dict[str, tuple[str, str]]
) -> pd.DataFrame:
    """time_features' output with each calendar's flags missing outside its `covers` range."""
    day = time["date_local"]
    for kind, (start, end) in covers.items():
        outside = (day < pd.Timestamp(start)) | (day > pd.Timestamp(end))
        for col in CALENDAR_FLAGS[kind]:
            time[col] = time[col].mask(outside)
    return time


@dataclass
class SiteTables:
    """Everything a site's features need that doesn't change between requests."""

    site: str
    data_cfg: dict[str, Any]
    fcfg: dict[str, Any]
    feats: Path
    segments: pd.DataFrame  # segment features, float32, indexed by segment_id
    steepness: pd.DataFrame  # STEEPNESS + place_source, indexed by segment_id
    shade: pd.DataFrame | None
    holidays: pd.Series
    school: tuple[list, set[int]]
    uni: tuple[dict, set[int]]
    center: tuple[float, float]
    timezone: str
    station_cap_m: float
    calendar_years: set[int] = field(default_factory=set)
    # Date ranges (inclusive) a calendar describes, for calendars given that way.
    calendar_covers: dict[str, tuple[str, str]] = field(default_factory=dict)
    variants: tuple[str, ...] = VARIANTS

    # Read once per instance, on first use. Not dataclass fields, so the scenario engine's
    # edited copies (src/scenarios/closures.py), which point fcfg at their own venue
    # distances, read theirs instead of inheriting these.
    @cached_property
    def events(self) -> ei.EventInputs | None:
        """event_inputs.event_inputs for this site: the event log expanded to venue hours
        and days, and the venue distances. Rebuilding them took most of a request's time."""
        return ei.event_inputs(self.site, self.data_cfg, self.fcfg)

    @cached_property
    def _shade_by_segment(
        self,
    ) -> tuple[pd.DataFrame, dict[str, tuple[int, int]]] | None:
        """The shade table sorted by segment, and each segment's (start, stop) rows in it."""
        if self.shade is None:
            return None
        table = self.shade.sort_values("segment_id", kind="stable").reset_index(
            drop=True
        )
        seg = table["segment_id"].to_numpy(dtype=object)
        starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
        stops = np.r_[starts[1:], len(seg)]
        return table, dict(zip(seg[starts], zip(starts.tolist(), stops.tolist())))

    def shade_rows(self, segment: pd.Series) -> pd.DataFrame | None:
        """The shade table's rows for these segments: what shade_columns keeps of the whole
        table (1.7 million rows for Melbourne), found by position instead of a scan."""
        if self._shade_by_segment is None:
            return None
        table, spans = self._shade_by_segment
        parts = [np.arange(*spans[s]) for s in segment.dropna().unique() if s in spans]
        pos = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        return table.iloc[pos].reset_index(drop=True)

    @cached_property
    def _columns(self) -> dict[str, tuple[list[str], list[str]]]:
        # training_frame's column lists re-read the configs on every call.
        return {
            v: (
                tf.row_features(v) + tf.derived_features(v),
                tf.segment_features(v),
            )
            for v in VARIANTS
        }

    def columns(self, variant: str) -> tuple[list[str], list[str]]:
        """(row and derived feature columns, segment feature columns) for a variant."""
        if variant not in self._columns:
            raise ValueError(f"unknown variant {variant!r}: one of {VARIANTS}")
        return self._columns[variant]

    @classmethod
    def load(cls, site: str | None = None) -> SiteTables:
        """The tables for `site` (default the training site, counts_hourly.site).

        Serving reads a site's built tables only; it never trains, so training's check_site
        doesn't apply. A site without segment_steepness.parquet (no slope survey or sensors)
        gets missing slope and is served portable only.
        """
        data_cfg, fcfg = load_config(), load_features_config()
        site = site or fcfg["counts_hourly"]["site"]
        if site not in data_cfg["sites"]:
            raise ValueError(
                f"unknown site {site!r}: one of {sorted(data_cfg['sites'])}"
            )
        s = data_cfg["sites"][site]
        variants = tuple(s.get("serve_variants", VARIANTS))
        feats = REPO_ROOT / fcfg["processed_dir"] / "features" / site
        wanted = tf.segment_features("rich" if "rich" in variants else "portable")
        segments = pd.read_parquet(
            feats / "osm_segment_features.parquet", columns=["segment_id", *wanted]
        ).set_index("segment_id")
        segments = segments[wanted].astype("float32")
        steep_path = feats / "segment_steepness.parquet"
        if steep_path.exists():
            steepness = pd.read_parquet(
                steep_path, columns=["segment_id", *STEEPNESS, "place_source"]
            ).set_index("segment_id")
        elif "rich" in variants:
            raise FileNotFoundError(
                f"{steep_path} is missing; the rich variant needs it "
                f"(or set sites.{site}.serve_variants to [portable])"
            )
        else:
            steepness = pd.DataFrame(
                {c: pd.Series(dtype="float32") for c in STEEPNESS}
                | {"place_source": pd.Series(dtype=object)},
                index=pd.Index([], name="segment_id"),
            )
        shade_path = feats / "osm_segment_shade.parquet"
        raw = REPO_ROOT / data_cfg["raw_dir"]
        school, uni, calendar_years, covers = site_calendars(site, data_cfg)
        return cls(
            site=site,
            data_cfg=data_cfg,
            fcfg=fcfg,
            feats=feats,
            segments=segments,
            steepness=steepness,
            shade=pd.read_parquet(shade_path) if shade_path.exists() else None,
            holidays=pd.to_datetime(
                pd.read_csv(raw / "calendars" / f"{site}_public_holidays.csv")["date"]
            ),
            school=school,
            uni=uni,
            center=tuple(s["center"]),
            timezone=s["timezone"],
            station_cap_m=float(fcfg["built_form"]["max_distance_m"]),
            calendar_years=calendar_years,
            calendar_covers=covers,
            variants=variants,
        )


def localize(hours: list[pd.Timestamp], tz: str) -> pd.DataFrame:
    """ts_local and ts_utc for naive local hours, as counts_hourly.localize does it.

    Refused rather than guessed: a time with a UTC offset (hours are the site's local
    clock), a time that isn't on the hour, and a clock hour that doesn't exist (the
    spring-forward hour).
    """
    stamps = [pd.Timestamp(h) for h in hours]
    if any(t.tzinfo is not None for t in stamps):
        raise BadHours("give hours as local clock times without a UTC offset")
    if any(t != t.floor("h") for t in stamps):
        raise BadHours("give whole hours (HH:00): predictions are per clock hour")
    naive = pd.Series(pd.to_datetime(stamps))
    out, dropped = ch.localize(pd.DataFrame({"ts_local_naive": naive}), tz)
    if dropped:
        raise BadHours(
            f"{dropped} hour(s) don't exist on the local clock (clocks go forward)"
        )
    return out.reset_index(drop=True)


def grid(segment_ids: list[str], times: pd.DataFrame) -> pd.DataFrame:
    """One row per (segment, hour), segments outermost."""
    n = len(times)
    rows = times.loc[np.tile(np.arange(n), len(segment_ids))].reset_index(drop=True)
    rows.insert(0, "segment_id", np.repeat(segment_ids, n))
    return rows


def build_features(
    tables: SiteTables,
    segment_ids: list[str],
    hours: list[pd.Timestamp],
    weather: pd.DataFrame,
    variant: str = "rich",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """(rows, features, sources) for every segment at every hour.

    `weather` is indexed by UTC hour with Open-Meteo's variable names, as
    counts_hourly.read_weather returns it (src/api/weather.py gives the forecast in that
    shape). `rows` holds segment_id, ts_local and ts_utc; `features` the variant's columns
    as float32, in training order.
    """
    if variant not in tables.variants:
        raise VariantNotServed(
            f"{tables.site} is served with {', '.join(tables.variants)} only, not {variant}"
        )
    unknown = [s for s in dict.fromkeys(segment_ids) if s not in tables.segments.index]
    if unknown:
        raise UnknownSegments(unknown)
    with stage("features"):
        rows = grid(list(segment_ids), localize(hours, tables.timezone))
        x = features_for_rows(tables, rows, weather, variant)
        with stage("features.sources"):
            src = sources(tables, rows, weather)
    return rows, x, src


def features_for_rows(
    tables: SiteTables, rows: pd.DataFrame, weather: pd.DataFrame, variant: str
) -> pd.DataFrame:
    """Features for rows with segment_id, ts_local and ts_utc (the parity test calls this
    with training rows)."""
    cfg = tables.fcfg["counts_hourly"]
    # Time and weather depend on the hour only, so they're built once per distinct hour and
    # repeated for each segment (a request is segments x hours).
    codes, _ = pd.factorize(rows["ts_utc"])
    hours = rows.iloc[np.unique(codes, return_index=True)[1]].reset_index(drop=True)
    with stage("features.time"):
        time = ch.time_features(
            hours, tables.holidays, tables.school, tables.uni, tables.center, cfg
        )
        time = mask_uncovered(time, tables.calendar_covers)
        time = time.iloc[codes].set_axis(rows.index)
    with stage("features.weather"):
        wx = ch.weather_for_counts(
            hours["ts_utc"], weather, cfg["weather_interval_vars"]
        )
        wx = wx.iloc[codes].set_axis(rows.index)
    seg = rows["segment_id"]
    with stage("features.shade"):
        steep = tables.steepness.reindex(seg.to_numpy())[STEEPNESS]
        steep.index = rows.index
        shade = tf.shade_columns(
            seg,
            time["sun_elevation_deg"],
            time["sun_azimuth_deg"],
            tables.feats,
            table=tables.shade_rows(seg),
        )
    with stage("features.events"):
        events = ei.event_columns(
            rows["ts_local"],
            seg,
            tables.site,
            tables.data_cfg,
            tables.fcfg,
            inputs=tables.events,
        )
    with stage("features.segments"):
        table = pd.concat([time, wx, steep, shade, events], axis=1)
        row_cols, seg_cols = tables.columns(variant)
        out = table[row_cols].astype("float32")
        segs = tables.segments.reindex(seg.to_numpy())[seg_cols]
        if "recent_station_dist_m" in segs.columns:
            # As training_frame.design_matrix: before the Metro Tunnel opened, its stations
            # weren't there.
            before = ~time["post_metro_tunnel"].to_numpy(dtype=bool)
            segs.loc[before, "recent_station_dist_m"] = tables.station_cap_m
        segs.index = rows.index
        return pd.concat([out, segs.astype("float32")], axis=1)


def sources(
    tables: SiteTables, rows: pd.DataFrame, weather: pd.DataFrame
) -> dict[str, Any]:
    if tables.calendar_covers:
        day = rows["ts_local"].dt.tz_localize(None).dt.normalize()
        inside = pd.Series(True, index=rows.index)
        year = rows["ts_local"].dt.year
        for kind, calendar in (("school", tables.school), ("university", tables.uni)):
            if kind in tables.calendar_covers:
                start, end = tables.calendar_covers[kind]
                inside &= (day >= pd.Timestamp(start)) & (day <= pd.Timestamp(end))
            else:
                inside &= year.isin(calendar[1])
        years = sorted(set(rows.loc[~inside, "ts_local"].dt.year))
    else:
        years = sorted(set(rows["ts_local"].dt.year) - tables.calendar_years)
    place = tables.steepness["place_source"].reindex(rows["segment_id"].unique())
    out = {
        "weather": weather.attrs.get("source", "unknown"),
        "calendar_years_not_covered": years,
        "steepness": {k: str(v) if pd.notna(v) else "none" for k, v in place.items()},
        "segment_features": tables.data_cfg["sites"]
        .get(tables.site, {})
        .get("segment_sources", "OpenStreetMap (ODbL) and City of Melbourne open data"),
    }
    if tables.calendar_covers:
        out["calendar_covers"] = {k: list(v) for k, v in tables.calendar_covers.items()}
    return out
