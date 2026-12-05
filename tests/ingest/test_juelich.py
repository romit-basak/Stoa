import json

import pytest

from src.ingest import juelich

SAMPLE = """\
# description: HERMES corridor
# framerate: 16 fps
# PersID	Frame	X	Y	Z
1	30	-194.198	408.001	163.111
1	31	-194.274	407.951	163.111
2	31	10.0	-20.0	170.0
"""


def test_trajectories_are_read_in_metres():
    df = juelich.read_trajectories(SAMPLE)
    assert list(df.columns) == ["person", "frame", "x", "y", "z"]
    assert len(df) == 3
    assert df.loc[0, "x"] == pytest.approx(-1.94198)
    assert df.loc[2, "y"] == pytest.approx(-0.2)
    assert df["person"].tolist() == [1, 1, 2]


def test_run_names_match_the_metadata():
    assert juelich.run_name("uo-180-180-120.txt") == "uo-180-180-120"
    assert juelich.run_name("traj/ao-240-400.txt") == "ao-240-400"
    assert juelich.run_name("uo-080-300-300v2.txt") == "uo-080-300-300v2"


def test_runs_table_keeps_geometry_and_parameters(tmp_path):
    meta = tmp_path / "m.json"
    meta.write_text(
        json.dumps(
            {
                "experiment": {
                    "run": [
                        {
                            "run_name": "ao-240-400",
                            "number_participants": 400,
                            "wkt_geometry": "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))\n",
                            "parameter": {"b_Exit [m]": "2.4"},
                            "status": "published",
                        }
                    ]
                }
            }
        )
    )
    table = juelich.runs(meta)
    assert table.loc[0, "run"] == "ao-240-400"
    assert table.loc[0, "wkt"].endswith(")")
    assert json.loads(table.loc[0, "parameters"]) == {"b_Exit [m]": "2.4"}


def test_config_names_both_datasets_and_their_licence():
    cfg = juelich.load_config()["juelich"]
    assert cfg["license"] == "CC BY 4.0"
    assert set(cfg["datasets"]) == {"corridor", "bottleneck"}
    for ds in cfg["datasets"].values():
        assert ds["doi"].startswith("10.34735/")
        assert any(f.endswith(".zip") for f in ds["files"])
