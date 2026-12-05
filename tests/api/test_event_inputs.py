"""The API's event columns must equal training's (src/api/event_inputs.py)."""

import copy

import pandas as pd

from src.api import event_inputs as ei
from src.features import training_frame as tf
from src.features.common import load_features_config
from src.ingest.common import load_config


def _site_with_distances(tmp_path):
    data_cfg, fcfg = load_config(), copy.deepcopy(load_features_config())
    fcfg["processed_dir"] = str(tmp_path)
    site = fcfg["events"]["sites"][0]
    feats = tmp_path / "features" / site
    feats.mkdir(parents=True)
    # The MCG has logged cricket on 11 November 2026 (configs/events.yaml).
    pd.DataFrame(
        {
            "segment_id": ["a-0", "a-0", "b-0", "c-0"],
            "venue": ["mcg", "marvel_stadium", "mcg", "mcg"],
            "dist_m": [400.0, 1200.0, 2500.0, 900.0],
        }
    ).to_parquet(feats / "osm_segment_venue_dist.parquet", index=False)
    return site, data_cfg, fcfg


def test_event_columns_from_inputs_read_once_equal_training_frame(tmp_path):
    site, data_cfg, fcfg = _site_with_distances(tmp_path)
    hours = pd.date_range("2026-11-11 06:00", periods=18, freq="h")
    ts = pd.Series(hours.tz_localize("Australia/Melbourne").repeat(3))
    seg = pd.Series(["a-0", "b-0", "z-9"] * len(hours))  # z-9 has no distances

    inputs = ei.event_inputs(site, data_cfg, fcfg)
    assert inputs is not None
    training = tf.event_columns(ts, seg, site, data_cfg, fcfg)
    served = ei.event_columns(ts, seg, site, data_cfg, fcfg, inputs)
    pd.testing.assert_frame_equal(training, served)
    assert training["event_during"].any()
    assert (training.loc[seg == "z-9", "event_dist_m"] == inputs.cap).all()


def test_no_inputs_without_venue_distances(tmp_path):
    fcfg = copy.deepcopy(load_features_config())
    fcfg["processed_dir"] = str(tmp_path)
    site = fcfg["events"]["sites"][0]
    assert ei.event_inputs(site, load_config(), fcfg) is None
    ts = pd.Series(pd.date_range("2026-11-11", periods=2, freq="h", tz="UTC"))
    out = ei.event_columns(
        ts, pd.Series(["a-0", "a-0"]), site, load_config(), fcfg, None
    )
    assert not out["event_during"].any()
