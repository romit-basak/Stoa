"""A site drawn as a box is served portable only, with none of Melbourne's own layers."""

import numpy as np
import pandas as pd

from src.api import features as api_features
from src.features import training_frame as tf
from src.sites.derive import derive


def test_site_tables_load_without_steepness(site_dir, lookup, tmp_path, monkeypatch):
    record = derive([-71.0952, 42.3354, -71.0832, 42.3442], lookup=lookup)
    record.write()
    root = tmp_path / "repo"
    feats = root / "data" / "processed" / "features" / record.site_id
    feats.mkdir(parents=True)
    cols = tf.segment_features("portable")
    df = pd.DataFrame({c: np.zeros(3) for c in cols})
    df.insert(0, "segment_id", ["1-0", "1-1", "2-0"])
    df.to_parquet(feats / "osm_segment_features.parquet")
    hol = root / "data" / "raw" / "calendars"
    hol.mkdir(parents=True)
    (hol / f"{record.site_id}_public_holidays.csv").write_text("date,name\n")
    monkeypatch.setattr(api_features, "REPO_ROOT", root)

    tables = api_features.SiteTables.load(record.site_id)
    assert tables.variants == ("portable",)
    assert list(tables.segments.index) == ["1-0", "1-1", "2-0"]
    assert tables.steepness.empty
    assert tables.holidays.empty
    assert tables.timezone == "America/New_York"
    assert not (feats / "segment_steepness.parquet").exists()


def test_portable_features_need_no_melbourne_layer():
    portable = set(tf.segment_features("portable")) | set(tf.row_features("portable"))
    portable |= set(tf.derived_features("portable"))
    melbourne_only = {"canopy_cover", "clue_jobs_400", "businesses_200", "shade_rich"}
    assert not portable & (melbourne_only | set(api_features.STEEPNESS))
