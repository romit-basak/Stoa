"""A store-siting case study: candidates compared over a week, with sensitivity and a sensor
check.

    python -m src.viewshed.case_study --config configs/case_studies/<study>.yaml \\
        --model-uri <published rich variant folder or models:/ URI> --out <dir>

Runs POST /storefronts/compare's own code (src/api/storefronts.py compare) on the study's
candidates for its week, with archive weather, then:

- sensitivity: the weekly exposure and its ranking again with each setting varied alone (the
  links rebuilt for other cutoffs and face heights, about 10 s each with the `viewshed`
  extra; the weights recomputed from the eye-level links for the cone, distance discount and
  direction split);
- the sensor check: where a candidate's fronting segment carries a count sensor, the
  predicted pass-by against the counts that week (totals per day, hourly correlation).

Writes <out>/results.json and <out>/hourly.parquet (pass-by and exposure per candidate and
hour). Exposure is visible impressions, not predicted customers.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau, spearmanr

from src.api import storefronts as sf
from src.ingest.common import REPO_ROOT
from src.viewshed import exposure as ex
from src.viewshed.surface import viewshed_config

log = logging.getLogger("stoa.viewshed")


class CachedPredict:
    """The flow model's pass-by, predicted once per segment for the study's hours."""

    def __init__(self, predict: Any) -> None:
        self.predict = predict
        self.cache: dict[str, pd.DataFrame] = {}

    def __call__(
        self, segment_ids: list[str], hours: list[pd.Timestamp]
    ) -> pd.DataFrame:
        missing = [s for s in segment_ids if s not in self.cache]
        if missing:
            got = self.predict(missing, hours)
            for s, g in got.groupby("segment_id"):
                self.cache[s] = g
            for s in missing:
                self.cache.setdefault(s, got.iloc[0:0])
        parts = [self.cache[s] for s in segment_ids]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def totals(body: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for c in body["candidates"]:
        if "error" in c:
            rows.append({"index": c["index"], "label": c["label"], "error": c["error"]})
            continue
        rows.append(
            {
                "index": c["index"],
                "label": c["label"],
                "passby": c["passby"]["total"]["predicted"],
                "passby_lower": c["passby"]["total"]["lower"],
                "passby_upper": c["passby"]["total"]["upper"],
                "exposure": c["exposure"]["total"]["exposure"],
                "exposure_lower": c["exposure"]["total"]["lower"],
                "exposure_upper": c["exposure"]["total"]["upper"],
                "rank_exposure": c["rank_exposure"],
                "rank_passby": c["rank_passby"],
                "seen_from_segments": c["exposure"]["seen_from_segments"],
                "fronting_segment": c["fronting_segment"]["segment_id"],
                "fronting_label": c["fronting_segment"]["label"],
                "has_sensor": c["fronting_segment"]["has_sensor"],
                "faces": c["snapped"]["faces"],
                "snap_m": c["snapped"]["snap_m"],
            }
        )
    return pd.DataFrame(rows)


def hourly(body: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for c in body["candidates"]:
        if "error" in c:
            continue
        pb = {h["hour"]: h for h in c["passby"]["hourly"]}
        for h in c["exposure"]["hourly"]:
            p = pb.get(h["hour"], {})
            rows.append(
                {
                    "index": c["index"],
                    "label": c["label"],
                    "hour": pd.Timestamp(h["hour"]),
                    "passby": p.get("predicted", np.nan),
                    "passby_lower": p.get("lower", np.nan),
                    "passby_upper": p.get("upper", np.nan),
                    "exposure": h["exposure"],
                    "exposure_lower": h["lower"],
                    "exposure_upper": h["upper"],
                }
            )
    return pd.DataFrame(rows)


def rank_change(base: pd.Series, other: pd.Series) -> dict[str, Any]:
    tau = kendalltau(base.to_numpy(), other.to_numpy()).statistic
    return {
        "kendall_tau_vs_base": None if np.isnan(tau) else round(float(tau), 3),
        "same_top": bool(base.idxmin() == other.idxmin()),
        "same_order": bool((base == other).all()),
    }


def sensor_check(
    site: str, body: dict[str, Any], hours: list[pd.Timestamp]
) -> list[dict[str, Any]]:
    """Predicted pass-by on each fronting segment that has a count sensor, against the
    counts that week."""
    from src.features.common import load_features_config

    fcfg = load_features_config()
    feats = REPO_ROOT / fcfg["processed_dir"] / "features" / site
    counts = pd.read_parquet(
        feats / "counts_hourly.parquet",
        columns=[
            "location_id",
            "sensor_description",
            "segment_id",
            "ts_local",
            "pedestriancount",
        ],
    )
    t = pd.to_datetime(counts["ts_local"]).dt.tz_localize(None)
    week = counts[(t >= hours[0]) & (t <= hours[-1])].copy()
    week["hour"] = t[week.index]
    out = []
    for c in body["candidates"]:
        if "error" in c:
            continue
        seg = c["fronting_segment"]["segment_id"]
        obs = week[week["segment_id"] == seg]
        if obs.empty:
            continue
        pred = pd.DataFrame(c["passby"]["hourly"]).assign(
            hour=lambda d: pd.to_datetime(d["hour"])
        )
        for loc, o in obs.groupby("location_id"):
            m = o.merge(pred, on="hour")
            m["day"] = m["hour"].dt.date.astype(str)
            daily = m.groupby("day")[["pedestriancount", "predicted"]].sum()
            out.append(
                {
                    "index": c["index"],
                    "label": c["label"],
                    "segment_id": seg,
                    "location_id": int(loc),
                    "sensor": str(o["sensor_description"].iloc[0]),
                    "hours": len(m),
                    "observed_total": int(m["pedestriancount"].sum()),
                    "predicted_total": round(float(m["predicted"].sum()), 0),
                    "predicted_over_observed": round(
                        float(
                            m["predicted"].sum() / max(m["pedestriancount"].sum(), 1)
                        ),
                        3,
                    ),
                    "in_80pct_range_share": round(
                        float(
                            (
                                (m["pedestriancount"] >= m["lower"])
                                & (m["pedestriancount"] <= m["upper"])
                            ).mean()
                        ),
                        3,
                    ),
                    "hourly_pearson_log": round(
                        float(
                            np.corrcoef(
                                np.log1p(m["pedestriancount"]), np.log1p(m["predicted"])
                            )[0, 1]
                        ),
                        3,
                    ),
                    "hourly_spearman": round(
                        float(
                            spearmanr(m["pedestriancount"], m["predicted"]).statistic
                        ),
                        3,
                    ),
                    "daily": {
                        d: {
                            "observed": int(r["pedestriancount"]),
                            "predicted": round(float(r["predicted"]), 0),
                        }
                        for d, r in daily.iterrows()
                    },
                }
            )
    return out


def run(cfg_path: Path, model_uri: str, out: Path) -> dict[str, Any]:
    from src.api import model as model_mod
    from src.api.features import SiteTables
    from src.features import counts_hourly as ch

    study = yaml.safe_load(cfg_path.read_text())
    vcfg = viewshed_config()
    site, variant = study["site"], study.get("variant", "rich")
    tables = SiteTables.load(site)
    model = model_mod.load(variant, model_uri)
    archive = ch.read_weather(REPO_ROOT / tables.data_cfg["raw_dir"] / "weather", site)
    predict = CachedPredict(
        sf.model_predictor(tables, model, lambda hours: archive, variant)
    )
    req = sf.CompareRequest(
        candidates=[
            sf.Candidate(lon=c["lon"], lat=c["lat"], label=c["label"])
            for c in study["candidates"]
        ],
        week_start=study["week_start"],
        variant=variant,
    )
    hours = req.hours()
    labels = sf.segment_labels(site)
    st = tables.steepness

    def has_sensor(s: str) -> bool:
        return (
            st is not None and s in st.index and st.loc[s, "place_source"] == "sensor"
        )

    base_tables = sf.StorefrontTables.load(site, vcfg)
    base = sf.compare(base_tables, req, predict, labels, has_sensor)
    base["model_version"] = model.label
    out.mkdir(parents=True, exist_ok=True)
    hourly(base).to_parquet(out / "hourly.parquet", index=False)
    base_tot = totals(base).set_index("label")

    # Sensitivity, one setting at a time.
    area = vcfg["serving"][site]
    links_dir = REPO_ROOT / vcfg["links"]["out_dir"]
    eye_links = pd.read_parquet(links_dir / area / "eye_links.parquet")
    eyes = pd.read_parquet(links_dir / area / "eye_points.parquet")
    splits_path = links_dir / site / "direction_splits.parquet"
    sens = study.get("sensitivity", {})
    variants: list[tuple[str, Any, sf.StorefrontTables, bool]] = []

    def rebuilt(key: str, value: float) -> sf.StorefrontTables:
        """The links rebuilt with one setting changed, in a child process: torch and the
        flow model's LightGBM each bring an OpenMP runtime, and the two deadlock in one
        process."""
        c = copy.deepcopy(vcfg)
        c["links"][key] = value
        d = links_dir / "_sensitivity" / f"{key}_{value}"
        if not (d / area / "visibility_links.parquet").exists():
            d.mkdir(parents=True, exist_ok=True)
            (d / "viewshed.yaml").write_text(yaml.safe_dump(c))
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.viewshed.links",
                    "--area",
                    area,
                    "--config",
                    str(d / "viewshed.yaml"),
                    "--out-dir",
                    str(d),
                ],
                check=True,
                cwd=REPO_ROOT,
            )
        return sf.StorefrontTables.from_dir(site, area, d / area, splits_path, c)

    for v in sens.get("cutoff_m", []):
        if v != vcfg["links"]["cutoff_m"]:
            variants.append(("cutoff_m", v, rebuilt("cutoff_m", v), True))
    for v in sens.get("face_height_m", []):
        if v != vcfg["links"]["face_height_m"]:
            variants.append(("face_height_m", v, rebuilt("face_height_m", v), True))
    ecfg = vcfg["exposure"]
    for key in ("cone_deg", "half_distance_m"):
        for v in sens.get(key, []):
            if v == ecfg[key]:
                continue
            kw = {key: v}
            links = ex.segment_links(eye_links, eyes, ecfg, **kw).set_index(
                "face_point_id"
            )
            t = copy.copy(base_tables)
            t.links = links
            # With no cone, direction is ignored (w_any) as the API's directional=false.
            variants.append((key, v, t, not (key == "cone_deg" and v is None)))
    if "even" in sens.get("split", []):
        t = copy.copy(base_tables)
        t.splits = t.splits.iloc[0:0]
        variants.append(("split", "even", t, True))

    rows = []
    for key, v, t, directional in variants:
        r = req.model_copy(update={"directional": directional})
        body = sf.compare(t, r, predict, labels, has_sensor)
        tot = totals(body).set_index("label")
        rows.append(
            {
                "setting": key,
                "value": v,
                **{
                    f"exposure::{lab}": round(float(tot.loc[lab, "exposure"]), 0)
                    for lab in tot.index
                },
                **{
                    f"rank::{lab}": int(tot.loc[lab, "rank_exposure"])
                    for lab in tot.index
                },
                **rank_change(base_tot["rank_exposure"], tot["rank_exposure"]),
            }
        )
        log.info("sensitivity %s=%s done", key, v)

    result = {
        "study": str(cfg_path),
        "model": model.label,
        "week": base["period"],
        "settings": base["settings"],
        "totals": totals(base).to_dict(orient="records"),
        "sensitivity": rows,
        "sensor_check": sensor_check(site, base, hours),
        "links_meta": base_tables.meta,
        "caveats": base["caveats"],
    }
    (out / "results.json").write_text(json.dumps(result, indent=1, default=str))
    return result


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-uri", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = run(Path(args.config), args.model_uri, Path(args.out))
    print(pd.DataFrame(res["totals"]).to_string())


if __name__ == "__main__":
    main()
