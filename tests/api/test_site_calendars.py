"""Calendars per served site (src/api/features.py site_calendars)."""

from __future__ import annotations

import pandas as pd
import pytest
import yaml

from src.api import features as api_features
from src.features import counts_hourly as ch
from src.ingest.common import REPO_ROOT, load_config

CFG = load_config()


def test_melbourne_serves_the_calendars_training_reads():
    terms = CFG["calendars"]["terms"]["melbourne"]
    source = (REPO_ROOT / "src" / "features" / "counts_hourly.py").read_text()
    for kind in ("school", "university"):
        name = terms[kind]["file"].rsplit("/", 1)[-1]
        assert f'"{name}"' in source, name
    school, uni, years, covers = api_features.site_calendars("melbourne", CFG)
    cal = REPO_ROOT / "configs" / "calendars"
    assert school == ch.school_term_ranges(cal / "vic_school_terms.yaml")
    assert uni == ch.uni_ranges(cal / "unimelb_teaching_periods.yaml")
    assert covers == {} and years == school[1] & uni[1]


def test_named_semesters_keep_the_listed_prefixes(tmp_path):
    path = tmp_path / "cal.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "covers": ["2026-01-01", "2026-12-31"],
                "semesters": {
                    "spring_2026": {
                        "teaching": ["2026-01-07", "2026-04-19"],
                        "break": ["2026-03-02", "2026-03-08"],
                    },
                    "summer_2026": {"teaching": ["2026-05-06", "2026-08-09"]},
                    "fall_2026": {
                        "teaching": ["2026-09-09", "2026-12-13"],
                        "exams": ["2026-12-14", "2026-12-20"],
                    },
                },
            }
        )
    )
    ranges, years = api_features.named_semester_ranges(path, ["fall", "spring"])
    assert sorted(ranges["teaching"]) == [
        ("2026-01-07", "2026-04-19"),
        ("2026-09-09", "2026-12-13"),
    ]
    assert ranges["break"] == [("2026-03-02", "2026-03-08")]
    assert ranges["exams"] == [("2026-12-14", "2026-12-20")]
    assert years == set()


def test_neu_flags_inside_and_outside_their_calendars():
    from src.features.common import load_features_config

    school, uni, _, covers = api_features.site_calendars("neu_boston", CFG)
    assert set(covers) == {"school", "university"}
    days = pd.Series(
        pd.to_datetime(["2026-09-08 13:00", "2026-09-15 13:00", "2026-03-04 13:00"])
    ).dt.tz_localize("America/New_York")
    rows = pd.DataFrame({"ts_local": days, "ts_utc": days.dt.tz_convert("UTC")})
    time = ch.time_features(
        rows,
        pd.Series([], dtype="datetime64[ns]"),
        school,
        uni,
        (-71.09, 42.34),
        load_features_config()["counts_hourly"],
    )
    time = api_features.mask_uncovered(time, covers)
    # Fall Fest (8 September 2026): Boston schools have started, Northeastern's classes
    # haven't (they start on the 9th).
    assert bool(time["school_term"].iloc[0])
    assert not bool(time["uni_teaching"].iloc[0])
    assert bool(time["uni_teaching"].iloc[1])
    # Spring break 2026: no teaching; the school calendar doesn't cover March 2026.
    assert not bool(time["uni_teaching"].iloc[2])
    assert pd.isna(time["school_term"].iloc[2])


@pytest.mark.parametrize("site", ["nyc"])
def test_a_site_without_calendars_gets_missing_flags(site):
    school, _uni, years, covers = api_features.site_calendars(site, CFG)
    assert school == ([], set()) and years == set() and covers == {}
