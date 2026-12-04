"""Calibration by density tier, and the final scoring of the NYC fixes study.

Usage: python -m src.models.flow.nyc_calibrate tiers NAME
       python -m src.models.flow.nyc_calibrate final --a NAME --b NAME [--b-tiers] --final

Tiers (fix 5): quiet, medium and busy are terciles of each location's predicted log total
(mean over the three windows) among the selection half's street locations, so placing a
location in a tier needs only the model's prediction. Each tier's scale is the mean log ratio
(predicted against observed) of its calibration locations, used when it has at least
`min_per_tier` of them; otherwise the city-wide scale stands in (configs/transfer.yaml,
fixes.tiers).

`tiers NAME` decides fix 5 for protocol B on the selection half alone: over random halves of
it, fit city-wide and tiered scales on one half and score the other.

`final` scores the two protocols' final candidates on the report half, once:
- protocol B: one city-wide scale and the tier scales fitted on every selection-half street
  location, applied to the report half;
- protocol A: uncalibrated on the report half and on all street locations, plus calibration
  curves on the report half with k random selection-half locations (city-wide and tiered);
- the registered model's original predictions (docs/models/nyc_transfer/totals.csv) on the
  same locations, for comparison.
NYC's counts fit only calibration scales here; no model is fitted on them.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from src.features import training_frame as tf
from src.features.common import log
from src.ingest.common import REPO_ROOT, load_config, setup_logging
from src.models.flow import candidates
from src.models.flow import data as flow_data
from src.models.flow import nyc_fixes as nf
from src.models.flow import transfer_nyc as tn

STREET = "both_sidewalks"
OUT = REPO_ROOT / "docs" / "models" / "nyc_fixes"


def streets(totals: pd.DataFrame) -> pd.DataFrame:
    t = totals[totals["kind"].eq(STREET)].copy()
    t["err"] = tn.log_error(t["predicted"].to_numpy(), t["observed"].to_numpy())
    return t


def predicted_level(t: pd.DataFrame) -> pd.Series:
    """Each location's mean predicted log total over its windows and rounds."""
    return np.log1p(t["predicted"]).groupby(t["loc"]).mean()


def tier_edges(level: pd.Series, n: int) -> np.ndarray:
    """Inner cut points of n equal-count tiers of predicted levels."""
    return np.quantile(level.to_numpy(), np.linspace(0, 1, n + 1)[1:-1])


def tier_of(level: pd.Series, edges: np.ndarray) -> pd.Series:
    return pd.Series(np.searchsorted(edges, level.to_numpy()), index=level.index)


def fit_scales(
    t: pd.DataFrame, cal: np.ndarray, tiers: pd.Series, min_per_tier: int
) -> tuple[float, dict[int, float]]:
    """City-wide scale and per-tier scales (mean log ratio) from the calibration locations;
    a tier with fewer than min_per_tier of them gets the city-wide scale."""
    fit = t[t["loc"].isin(cal)]
    city = float(fit["err"].mean())
    per: dict[int, float] = {}
    tier_fit = fit["loc"].map(tiers)
    for k in sorted(tiers.unique()):
        m = tier_fit.eq(k).to_numpy()
        n_locs = fit.loc[m, "loc"].nunique()
        per[int(k)] = (
            float(fit.loc[m, "err"].mean()) if n_locs >= min_per_tier else city
        )
    return city, per


def apply_scales(
    t: pd.DataFrame, tiers: pd.Series, city: float, per: dict[int, float] | None
) -> np.ndarray:
    """Calibrated log errors: the city-wide scale, or each location's tier scale."""
    if per is None:
        return t["err"].to_numpy() - city
    s = t["loc"].map(tiers).map(per).fillna(city).to_numpy()
    return t["err"].to_numpy() - s


def calibrated_mae(
    t: pd.DataFrame, tiers: pd.Series, cal: np.ndarray, min_per_tier: int, tiered: bool
) -> float:
    city, per = fit_scales(t, cal, tiers, min_per_tier)
    score = t[~t["loc"].isin(cal)]
    return float(
        np.mean(np.abs(apply_scales(score, tiers, city, per if tiered else None)))
    )


def selection_halves(
    t: pd.DataFrame, tiers: pd.Series, cfg: dict[str, Any]
) -> dict[str, float]:
    """Protocol B's check of fix 5 within the selection half: fit on a random half of its
    locations, score the other half; median log MAE over the draws, city-wide against tiered."""
    tc = cfg["fixes"]["tiers"]
    rng = np.random.default_rng(tc["seed"])
    locs = t["loc"].unique()
    city, tiered = [], []
    for _ in range(tc["draws"]):
        cal = rng.choice(locs, size=len(locs) // 2, replace=False)
        city.append(calibrated_mae(t, tiers, cal, tc["min_per_tier"], False))
        tiered.append(calibrated_mae(t, tiers, cal, tc["min_per_tier"], True))
    return {
        "city_wide_median": float(np.median(city)),
        "tiered_median": float(np.median(tiered)),
        "tiered_better_share": float(np.mean(np.array(tiered) < np.array(city))),
    }


def curve(
    report: pd.DataFrame,
    selection: pd.DataFrame,
    tiers: pd.Series,
    cfg: dict[str, Any],
    ks: list[int],
) -> pd.DataFrame:
    """Report-half log MAE after scales fitted on k random selection-half locations, city-wide
    and tiered (median and quartiles over the draws)."""
    tc = cfg["fixes"]["tiers"]
    both = pd.concat([selection, report], ignore_index=True)
    sel_locs = selection["loc"].unique()
    rng = np.random.default_rng(cfg["calibration"]["seed"])
    rows = []
    for k in ks:
        vals: dict[str, list[float]] = {"city_wide": [], "tiered": []}
        for _ in range(cfg["calibration"]["draws"]):
            cal = rng.choice(sel_locs, size=k, replace=False)
            city, per = fit_scales(both, cal, tiers, tc["min_per_tier"])
            vals["city_wide"].append(
                float(np.mean(np.abs(apply_scales(report, tiers, city, None))))
            )
            vals["tiered"].append(
                float(np.mean(np.abs(apply_scales(report, tiers, city, per))))
            )
        for kind, v in vals.items():
            q = np.quantile(v, [0.25, 0.5, 0.75])
            rows.append(
                {"k": k, "scale": kind, "q25": q[0], "median": q[1], "q75": q[2]}
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Predictions from a saved candidate
# --------------------------------------------------------------------------------------------


class SavedModel:
    """A candidate's final LightGBM fit, read back from its model.txt."""

    def __init__(self, name: str):
        import lightgbm as lgb

        out = nf.output_root(flow_data.flow_config()) / name
        self.booster = lgb.Booster(model_file=str(out / "model.txt"))
        self.columns = json.loads((out / "columns.json").read_text())
        self.spec = nf.Spec.from_config(name, nf.load_specs())

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.booster.predict(x)


def base_columns() -> list[str]:
    osm = tf.sensor_features(
        pd.read_parquet(
            nf.features_dir(nf.train_site()) / "sensor_osm_features.parquet"
        ),
        nf.VARIANT,
    )
    return list(osm.columns)


def totals_for(name: str, prep: tn.Prepared) -> pd.DataFrame:
    m = SavedModel(name)
    seg_ids = pd.Index(prep.units["segment_id"].unique())
    seg_tab = nf.segment_table(prep.site, m.spec, base_columns(), seg_ids)
    x = tn.prepared_design(prep, m.columns, seg_tab)
    x["predicted"] = candidates.predict(m, x[m.columns].to_numpy(dtype="float32"))
    return tn.totals_for(x, prep, ["predicted"])


def selection_totals(name: str) -> pd.DataFrame:
    path = nf.output_root(flow_data.flow_config()) / name / "totals_selection.csv"
    return pd.read_csv(path)


def tiers_for(selection: pd.DataFrame, others: list[pd.DataFrame], n: int) -> pd.Series:
    """Tier of every location in the frames, with edges from the selection half."""
    edges = tier_edges(predicted_level(selection), n)
    level = pd.concat([predicted_level(f) for f in [selection, *others]])
    level = level[~level.index.duplicated()]
    return tier_of(level, edges)


def tiers_command(name: str) -> dict[str, Any]:
    cfg = tn.load_transfer_config()
    sel = streets(selection_totals(name))
    tiers = tiers_for(sel, [], cfg["fixes"]["tiers"]["n"])
    res = {"candidate": name, **selection_halves(sel, tiers, cfg)}
    gain = res["city_wide_median"] - res["tiered_median"]
    res["keep_b"] = bool(gain >= cfg["fixes"]["protocol_b"]["min_error_gain"])
    res["tier_sizes"] = tiers.value_counts().sort_index().to_dict()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tiers_selection_{name}.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def uncalibrated(t: pd.DataFrame) -> dict[str, float]:
    s = tn.scores(t, "predicted")
    return {
        "locations": s["n_locations"],
        "spearman": s["spearman_mean"],
        "log_mae": s["log_mae"],
        "median_log_ratio": s["median_log_ratio"],
    }


def final_command(
    a: str, b: str, b_tiers: bool, final: bool, extras: list[str] | None = None
) -> dict[str, Any]:
    """Both protocols' final candidates on the report half (and A on every street location),
    plus any `extras`: candidates outside the protocols, reported as post hoc."""
    cfg = tn.load_transfer_config()
    tn.locations_in(cfg, "report", final)
    weather = REPO_ROOT / load_config()["raw_dir"] / "weather"
    prep_rep = tn.prepare(weather, cfg=cfg, split="report", final=final)
    prep_all = tn.prepare(weather, cfg=cfg, split="all", final=final)
    n_tiers, min_per = cfg["fixes"]["tiers"]["n"], cfg["fixes"]["tiers"]["min_per_tier"]
    out: dict[str, Any] = {}
    curves = []
    runs = [("A", a), ("B", b)] + [(f"post_hoc:{n}", n) for n in extras or []]
    for proto, name in runs:
        sel = streets(selection_totals(name))
        rep = streets(totals_for(name, prep_rep))
        tiers = tiers_for(sel, [rep], n_tiers)
        res: dict[str, Any] = {"candidate": name, "report": uncalibrated(rep)}
        # Scales fitted on every selection-half street location (protocol B's story).
        both = pd.concat([sel, rep], ignore_index=True)
        city, per = fit_scales(both, sel["loc"].unique(), tiers, min_per)
        res["report_city_scale_from_selection"] = float(
            np.mean(np.abs(apply_scales(rep, tiers, city, None)))
        )
        res["report_tier_scales_from_selection"] = float(
            np.mean(np.abs(apply_scales(rep, tiers, city, per)))
        )
        res["scales"] = {"city": city, "tiers": per}
        if proto == "B":
            res["report_final"] = (
                res["report_tier_scales_from_selection"]
                if b_tiers
                else res["report_city_scale_from_selection"]
            )
        c = curve(rep, sel, tiers, cfg, [k for k in cfg["calibration"]["k"] if k < 40])
        c.insert(0, "protocol", proto)
        c.insert(1, "candidate", name)
        curves.append(c)
        if proto == "A":
            every = streets(totals_for(name, prep_all))
            res["all_streets"] = uncalibrated(every)
            rng = np.random.default_rng(cfg["calibration"]["seed"])
            res["all_streets"]["log_mae_cal5_citywide"] = tn.calibrated(
                every, "predicted", 5, cfg["calibration"]["draws"], rng
            )["median"]
        out[proto] = res
    # The registered model's original run (21 November 2026), on the same locations.
    orig = pd.read_csv(REPO_ROOT / "docs" / "models" / "nyc_transfer" / "totals.csv")
    orig = orig[orig["year"] >= cfg["since_year"]]
    o_all = streets(orig)
    o_rep = o_all[o_all["loc"].isin(cfg["split"]["report"])]
    o_sel = o_all[o_all["loc"].isin(cfg["split"]["selection"])]
    tiers = tiers_for(o_sel, [o_rep], n_tiers)
    both = pd.concat([o_sel, o_rep], ignore_index=True)
    city, per = fit_scales(both, o_sel["loc"].unique(), tiers, min_per)
    rng = np.random.default_rng(cfg["calibration"]["seed"])
    out["registered_v2"] = {
        "report": uncalibrated(o_rep),
        "report_city_scale_from_selection": float(
            np.mean(np.abs(apply_scales(o_rep, tiers, city, None)))
        ),
        "report_tier_scales_from_selection": float(
            np.mean(np.abs(apply_scales(o_rep, tiers, city, per)))
        ),
        "all_streets": {
            **uncalibrated(o_all),
            "log_mae_cal5_citywide": tn.calibrated(
                o_all, "predicted", 5, cfg["calibration"]["draws"], rng
            )["median"],
        },
    }
    c = curve(o_rep, o_sel, tiers, cfg, [k for k in cfg["calibration"]["k"] if k < 40])
    c.insert(0, "protocol", "registered_v2")
    c.insert(1, "candidate", "registered_v2")
    curves.append(c)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "final.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    pd.concat(curves).to_csv(OUT / "final_curves.csv", index=False, float_format="%.4f")
    return out


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("tiers")
    t.add_argument("name")
    f = sub.add_parser("final")
    f.add_argument("--a", required=True, help="protocol A's final candidate")
    f.add_argument("--b", required=True, help="protocol B's final candidate")
    f.add_argument("--b-tiers", action="store_true", help="protocol B kept fix 5")
    f.add_argument("--final", action="store_true", help="score the report half (once)")
    f.add_argument(
        "--extra", nargs="*", default=[], help="post-hoc candidates, labelled as such"
    )
    args = ap.parse_args()
    if args.command == "tiers":
        print(json.dumps(tiers_command(args.name), indent=2))
    else:
        print(
            json.dumps(
                final_command(args.a, args.b, args.b_tiers, args.final, args.extra),
                indent=2,
            )
        )
    log.info("done")


if __name__ == "__main__":
    main()
