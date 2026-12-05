"""Calendars: public holidays per site, plus the Vic Government Important Dates dataset.

Usage: python -m src.ingest.calendars [--site SITE]

Without --site, every site's holidays are written. With it, only that site's, and the Vic
dates only when the site is in Victoria. A site whose country isn't known (a drawn box whose
place lookup failed) gets an empty holidays file, recorded as such.

School terms and university teaching periods are hand-maintained facts in configs/calendars/
(the University of Melbourne's website terms forbid scraping). See docs/data_cards/calendars.md.
"""

from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
from pathlib import Path
from typing import Any

import holidays

from src.ingest.common import (
    REPO_ROOT,
    download,
    load_config,
    raw_dir,
    record,
    setup_logging,
)

SOURCE = "calendars"


def site_holidays(
    country: str, subdiv: str, first: int, last: int, language: str | None = None
) -> list[dict[str, str]]:
    # Without an explicit language, `holidays` names follow the machine's locale (LANGUAGE,
    # LC_ALL, LC_MESSAGES, LANG), so a US-English machine writes "Labor Day" for Victoria's
    # "Labour Day" and the file changes with whoever ran the pull.
    days = holidays.country_holidays(
        country, subdiv=subdiv, years=range(first, last + 1), language=language
    )
    return [
        {"date": d.isoformat(), "name": name}
        for d, name in sorted(days.items())
        # Commemorative only, not a day off.
        if "Susan B. Anthony" not in name
    ]


def write_holidays(site: str, spec: dict[str, Any], years, out: Path) -> Path:
    """The site's public holidays as <site>_public_holidays.csv (empty without a country)."""
    first, last = years
    dest = out / f"{site}_public_holidays.csv"
    country = spec.get("country")
    rows = (
        site_holidays(country, spec.get("subdiv"), first, last, spec.get("language"))
        if country
        else []
    )
    with open(dest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "name"])
        w.writeheader()
        w.writerows(rows)
    note = spec.get("note") or (None if country else "no country known: no holidays")
    record(
        out,
        dest,
        "python package `holidays`",
        holidays_version=version("holidays"),
        country=country,
        subdiv=spec.get("subdiv"),
        language=spec.get("language"),
        years=[first, last],
        license="MIT (package); holiday dates are public facts",
        **({"note": note} if note else {}),
    )
    return dest


def run(site: str | None = None, cfg: dict[str, Any] | None = None) -> list[Path]:
    """Write holidays for one site (or all) and, when needed, the Vic dates."""
    cfg = cfg or load_config()
    cal = cfg["calendars"]
    out = raw_dir(cfg, SOURCE)
    specs = cal["holidays"] if site is None else {site: cal["holidays"][site]}
    written = [write_holidays(s, spec, cal["years"], out) for s, spec in specs.items()]

    in_victoria = any(
        spec.get("country") == "AU" and spec.get("subdiv") == "VIC"
        for spec in specs.values()
    )
    if site is None or in_victoria:
        dest = out / "vic_important_dates.csv"
        download(cal["vic_important_dates"], dest)
        record(out, dest, cal["vic_important_dates"], license="CC-BY-4.0")
        written.append(dest)

    if not (REPO_ROOT / "configs" / "calendars").is_dir():
        raise SystemExit("configs/calendars/ is missing (hand-maintained term dates)")
    return written


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", help="only this site (default: every site)")
    args = ap.parse_args()
    run(args.site)


if __name__ == "__main__":
    main()
