"""Links and exposure end to end on a synthetic street (needs torch: the `viewshed` extra)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.viewshed import exposure as ex  # noqa: E402
from src.viewshed import links as lk  # noqa: E402
from src.viewshed.engine import HeightfieldScene  # noqa: E402
from src.viewshed.points import eye_points, face_points  # noqa: E402
from tests.viewshed.test_points import CFG, street_scene  # noqa: E402


def built():
    surface, edges = street_scene()
    eyes, _ = eye_points(edges, surface, CFG)
    faces, _ = face_points(surface, edges, (-50, -50, 150, 100), CFG)
    i, j, d = lk.candidate_pairs(eyes, faces, CFG["links"]["cutoff_m"])
    scene = HeightfieldScene(
        surface.surface, surface.transform, None, torch.device("cpu"), step=0.2
    )
    vis = lk.cast(scene, eyes, faces, i, j, 10_000)
    i, j, d = i[vis], j[vis], d[vis]
    ahead, _ = lk.angles(eyes, faces, i, j)
    eye_links = pd.DataFrame(
        {
            "eye_id": eyes["eye_id"].to_numpy()[i],
            "face_point_id": faces["face_point_id"].to_numpy()[j],
            "dist_m": d,
            "ahead_deg": ahead,
        }
    )
    return faces, ex.segment_links(eye_links, eyes, CFG["exposure"])


def test_the_street_sees_the_front_and_never_the_back():
    faces, links = built()
    seen = set(links["face_point_id"])
    front = set(faces.loc[faces["ny"] < -0.99, "face_point_id"])
    back = set(faces.loc[faces["ny"] > 0.99, "face_point_id"])
    assert front <= seen
    assert not back & seen


def test_exposure_is_zero_behind_the_building_and_falls_with_distance():
    faces, links = built()
    passby = pd.DataFrame(
        {
            "segment_id": ["street"],
            "hour": [0],
            "predicted": [100.0],
            "lower": [50.0],
            "upper": [200.0],
        }
    )
    e = ex.face_exposure(links, passby, directional=False).set_index("face_point_id")
    got = e["exposure"].reindex(faces["face_point_id"]).fillna(0).to_numpy()
    assert (got[faces["ny"].to_numpy() > 0.99] == 0).all()
    # Side walls: the farther up the wall from the street, the lower the exposure.
    east = faces[faces["nx"] > 0.99].sort_values("y")
    side = e["exposure"].reindex(east["face_point_id"]).fillna(0).to_numpy()
    assert side[0] > side[-1]
    assert np.all(np.diff(side) <= 1e-9)
