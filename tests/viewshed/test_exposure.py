import pandas as pd
import pytest

from src.viewshed import exposure as ex

ECFG = {"half_distance_m": 25, "cone_deg": 60}


def eye_table():
    # Segment a has two eyes walking east; segment b one eye.
    return pd.DataFrame(
        {
            "eye_id": [0, 1, 2],
            "segment_id": ["a", "a", "b"],
            "tx": [1, 1, 0],
            "ty": [0, 0, 1],
        }
    )


def test_segment_weights_average_over_the_segments_eyes():
    links = pd.DataFrame(
        {
            "eye_id": [0, 2],
            "face_point_id": [7, 7],
            "dist_m": [0.0, 25.0],
            "ahead_deg": [30.0, 150.0],
        }
    )
    seg = ex.segment_links(links, eye_table(), ECFG).set_index("segment_id")
    # Eye 0 sees it ahead going the drawn way, at 0 m; segment a has two eyes.
    assert seg.loc["a", "vis_frac"] == 0.5
    assert seg.loc["a", "w_fwd"] == pytest.approx(0.5)
    assert seg.loc["a", "w_bwd"] == 0.0
    # Eye 2 sees it ahead going the other way, at 25 m (half weight).
    assert seg.loc["b", "w_fwd"] == 0.0
    assert seg.loc["b", "w_bwd"] == pytest.approx(0.5)


def test_exposure_falls_with_distance_and_is_zero_without_a_link():
    near = pd.DataFrame(
        {"eye_id": [0], "face_point_id": [1], "dist_m": [5.0], "ahead_deg": [10.0]}
    )
    far = near.assign(face_point_id=2, dist_m=60.0)
    links = ex.segment_links(pd.concat([near, far]), eye_table(), ECFG)
    passby = pd.DataFrame(
        {
            "segment_id": ["a"],
            "hour": ["h"],
            "predicted": [100.0],
            "lower": [60.0],
            "upper": [150.0],
        }
    )
    out = ex.face_exposure(links, passby, split=1.0).set_index("face_point_id")
    assert out.loc[1, "exposure"] > out.loc[2, "exposure"] > 0
    assert out.loc[1, "lower"] < out.loc[1, "exposure"] < out.loc[1, "upper"]
    # Everyone walking the other way has it behind them.
    back = ex.face_exposure(links, passby, split=0.0)
    assert (back["exposure"] == 0).all()
    assert 3 not in out.index


def test_the_split_mixes_the_two_directions():
    links = pd.DataFrame(
        {
            "segment_id": ["a"],
            "face_point_id": [1],
            "w_fwd": [0.8],
            "w_bwd": [0.2],
            "w_any": [1.0],
        }
    )
    passby = pd.DataFrame(
        {
            "segment_id": ["a"],
            "hour": ["h"],
            "predicted": [100.0],
            "lower": [100.0],
            "upper": [100.0],
        }
    )
    got = ex.face_exposure(links, passby, split=pd.Series({"a": 0.25}))
    assert got["exposure"].iloc[0] == pytest.approx(100 * (0.25 * 0.8 + 0.75 * 0.2))
    assert ex.face_exposure(links, passby, directional=False)["exposure"].iloc[0] == 100


def test_a_frontage_is_the_nearby_faces_looking_the_same_way():
    faces = pd.DataFrame(
        {
            "x": [0.0, 4.0, 8.0, 4.0, 30.0],
            "y": [0.0, 0.0, 0.0, 0.5, 0.0],
            "nx": [0.0, 0.0, 0.0, 1.0, 0.0],
            "ny": [-1.0, -1.0, -1.0, 0.0, -1.0],
        }
    )
    assert ex.frontage(faces, 1, 6, 45).tolist() == [0, 1, 2]
    assert ex.snap(faces, 29, -3, 30)[0] == 4
    assert ex.snap(faces, 200, 200, 30) is None


def test_the_measured_split_follows_the_compass_labels():
    ts = pd.date_range("2023-01-02", periods=300, freq="D", tz="Australia/Melbourne")
    counts = pd.DataFrame(
        {
            "location_id": 1,
            "segment_id": "a",
            "ts_local": ts,
            "is_weekend": False,
            "direction_1": 30.0,  # North
            "direction_2": 70.0,  # South
        }
    )
    labels = pd.DataFrame(
        {"location_id": [1], "direction_1": ["North"], "direction_2": ["South"]}
    )
    # The segment is drawn southward (bearing 180), so the drawn direction is direction_2.
    got = ex.axis_split(counts, labels, pd.Series({1: 180.0}), "2022-11-01", 100)
    assert got["split"].iloc[0] == pytest.approx(0.7)
    got = ex.axis_split(counts, labels, pd.Series({1: 10.0}), "2022-11-01", 100)
    assert got["split"].iloc[0] == pytest.approx(0.3)
