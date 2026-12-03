# MBTA Gated Station Entries (Ruggles, Massachusetts Avenue, Symphony)

| | |
|---|---|
| **Role** | Context and a rough check for the NEU Boston demonstration (`docs/case_studies/neu_boston.md`): a rank comparison with predicted flow near the stations, and a lower-bound check on the Fall Fest crowd. Not a model feature, and not a pedestrian count. |
| **Provider** | Massachusetts Bay Transportation Authority, MBTA open data hub |
| **Page** | https://mbta-massdot.opendata.arcgis.com/datasets/001c177f07594e7c99f193dde32284c9 (hub item `001c177f07594e7c99f193dde32284c9`, hosted table `GSE`) |
| **License** | CC0 (the item's licence field, checked 2026-12-02). No attribution required; we credit "MBTA open data" anyway. |
| **Access** | `python -m src.ingest.mbta_gated` pages through the hosted table for the stations under `mbta_gated.stations` in `configs/data.yaml` and writes `data/raw/mbta_gated/gated_entries.parquet`, with its size, SHA-256, query and date range in `MANIFEST.json`. `--start` and `--end` override the service dates. |
| **Coverage** | The hosted table holds about the last two years: service dates 1 November 2024 to 31 October 2026 when pulled on 2 December 2026. Older years are yearly CSV files on the same page (not pulled). |
| **Stations kept** | Ruggles (Orange Line, `place-rugg`), Massachusetts Avenue (Orange Line, `place-masta`), Symphony (Green Line, `place-symcl`). Northeastern University on the Green Line E branch is a surface stop with no faregates, so it has no entries. |

## Fields

One row per station, line, service date and 30-minute period:
- `service_date`: the MBTA's service day, which runs from 03:00 to 02:59 the next morning.
- `period_start_local`: when the 30-minute period starts, on the local clock (America/New_York, naive). A period before 03:00 is placed on the next calendar morning. It stays naive because the hour the clocks go back happens twice and the table doesn't say which.
- `station_name`, `stop_id`, `route_or_line`.
- `gated_entries`: successful card taps and ticket insertions at the faregates. Split stations (serving two lines) carry one decimal; these three aren't split.

## What the entries are and aren't

From the MBTA's description:
- Entries are unscaled. Children and other free riders, fare evasion, and gates held open (events, emergencies) aren't counted, so true entries are higher.
- Employee taps are included.
- Entries cover only the hours a station is open.
- They are not total ridership, and no stop or date is guaranteed complete.

For this project:
- An entry is a person going into a station, not a person walking past it. Exits aren't recorded at all. A comparison with predicted pedestrian flow can only be a rank comparison, never a level one.
- Fall Fest attendees who arrived by the Green Line E (Northeastern stop) are invisible here.

## Known issues

- **Symphony stops at 1 June 2026.** Entries are normal (about 600 to 1,100 a day) until 29 May, then 15, 2 and 1 on 30 May to 1 June, and no rows after that. The cause isn't stated in the data. So the Fall Fest check in September 2026 covers Ruggles and Massachusetts Avenue only.
- **Periods loaded twice.** 54 periods appear twice with slightly different counts (for example Massachusetts Avenue on 19 and 20 September 2025 and 29 October 2026): a day re-issued later. The ingest keeps the later load (higher `ObjectId`).
- **Missing days.** Massachusetts Avenue has no rows for 4 March 2026; Symphony is missing 5 days besides its June stop.
- The hosted table is rolling, so a later pull will lose the oldest months. The Parquet file keeps what was pulled.

## Verification (pulled 2026-12-02)

- 82,476 rows: Ruggles 30,700, Massachusetts Avenue 29,376, Symphony 22,400.
- Daily totals on Wednesday 7 October 2026: Ruggles 7,436 and Massachusetts Avenue 4,452, matching the totals noted when the source was approved.
- Weekdays in September and October 2026 (44 days): Ruggles median 9,067 a day, Massachusetts Avenue 5,248.
- `tests/ingest/test_mbta_gated.py` checks the clock placement (including a period after midnight and a date after the clocks change), the duplicate rule and the paging, on fixtures.

## Not used

The MBTA's "Fall 2024 Rail Ridership by Hour" dataset would give hourly boardings and alightings by station, but its licence field is empty, so it stays out (CLAUDE.md rule 5).
