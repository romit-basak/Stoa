import shapely

from src.sites import bbbike_index as bi

LISTING = (
    '<a href="../">..</a><a href="Aachen/">Aachen/</a><a href="Madrid/">Madrid/</a>'
)
POLY = """Madrid
1
   -4.07  40.17
   -3.23  40.17
   -3.23  40.65
   -4.07  40.65
END
!2
   -3.80  40.30
   -3.70  40.30
   -3.70  40.40
END
END
"""


def test_city_names_from_the_listing():
    assert bi.city_names(LISTING) == ["Aachen", "Madrid"]


def test_poly_with_a_hole():
    shape = bi.parse_poly(POLY)
    assert shape.bounds == (-4.07, 40.17, -3.23, 40.65)
    assert not shape.contains(shapely.Point(-3.72, 40.32))
    assert shape.contains(shapely.Point(-3.5, 40.5))


def test_simplified_boundary_has_few_points_and_never_shrinks():
    circle = shapely.Point(0, 0).buffer(1, quad_segs=64)
    small = bi.simplify(circle)
    assert shapely.get_num_coordinates(small) <= bi.MAX_POINTS
    assert small.contains(circle)
    rec = bi.record("Round", small)
    assert rec["name"] == "Round" and len(rec["poly"]) == 1
    assert rec["bbox"][0] <= -1 and rec["bbox"][2] >= 1
