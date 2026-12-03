import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, box

from src.viewshed import points as pt
from src.viewshed import surface as sf
from src.viewshed.surface import viewshed_config

CFG = viewshed_config()


def street_scene():
    """Two buildings side by side (a party wall between them) north of an east-west street."""
    transform, h, w = sf.grid((-50, -50, 150, 100), 1.0)
    ground = np.zeros((h, w), dtype=np.float32)
    b = gpd.GeoDataFrame(
        {
            "top_m": [20.0, 20.0],
            "height_m": [20.0, 20.0],
            "solid": [True, True],
            "face": [True, True],
        },
        geometry=[box(0, 10, 40, 30), box(40, 10, 80, 30)],
    )
    surface = sf.Surface(ground, sf.burn(ground, transform, b), transform, 28355, b)
    edges = gpd.GeoDataFrame(
        {"segment_id": ["street", "lane"], "is_indoor": [False, True]},
        geometry=[LineString([(-20, 0), (100, 0)]), LineString([(20, 20), (60, 20)])],
    )
    return surface, edges


def test_faces_point_outward_and_party_walls_get_none():
    surface, edges = street_scene()
    faces, stats = pt.face_points(surface, edges, (-50, -50, 150, 100), CFG)
    south = faces[faces["ny"] < -0.99]
    # The south wall runs 80 m: 20 points at 4 m, 1 m out from the wall, on the street.
    assert len(south) == 20
    assert np.allclose(south["y"], 9.0)
    assert (south["segment_id"] == "street").all()
    assert not ((faces["x"] > 38) & (faces["x"] < 42) & (faces["y"] > 12)).any()
    assert stats["face_points"] == len(faces)


def test_eyes_follow_the_segment_and_skip_indoor_ones():
    surface, edges = street_scene()
    eyes, stats = pt.eye_points(edges, surface, CFG)
    assert set(eyes["segment_id"]) == {"street"}
    assert len(eyes) == 120 // CFG["links"]["eye_spacing_m"]
    assert np.allclose(eyes["tx"], 1.0) and np.allclose(eyes["z"], 1.6)
    assert stats["segments_skipped_indoor_tunnel"] == 1


def test_walkable_edges_drop_tunnels_and_underground_layers():
    e = pd.DataFrame(
        {
            "tunnel": [None, "yes", None],
            "layer": [None, None, "-1"],
            "is_indoor": [False] * 3,
        }
    )
    assert pt.walkable_edges(e, True).tolist() == [True, False, False]
