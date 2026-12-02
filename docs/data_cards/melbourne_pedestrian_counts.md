# City of Melbourne Pedestrian Counting System (hourly counts)

| | |
|---|---|
| **Role** | **Target variable.** Training and validation for the flow model; all accuracy claims rest here. |
| **Provider** | City of Melbourne Open Data (`pedestrian-counting-system-monthly-counts-per-hour`, `pedestrian-counting-system-sensor-locations`) |
| **License** | Sensor locations: CC BY 4.0. Counts: CC BY 4.0 under the portal-wide terms ("Our open data is provided under a creative commons licence … free to share and adapt our data for any purpose, provided you give the appropriate credit", About our data page; confirmed 2026-10-04). The dataset's own licence field is empty; every other CoM dataset lists CC BY 4.0. Credit "Source: City of Melbourne Open Data". |
| **Access** | `python -m src.ingest.melbourne_portal --only pedestrian-counting-system-monthly-counts-per-hour pedestrian-counting-system-sensor-locations` (also fetches the two Wayback copies) |
| **Update cadence** | Daily (rolling window); the archive and the Wayback copies are static. The portal's description still says "updated on a monthly basis" and that directional counts aren't included; both are out of date (on 24 October 2026 the previous day was complete and the current day already had rows, and every live row has directions). |
| **Wayback copy** | The live window had already moved past November 2022 to October 2024, so those months come from the portal's own CSV export as the Internet Archive saved it on 2025-05-02 (`melbourne_portal.wayback` in `configs/data.yaml`). The same ingest command downloads it once and keeps it. It matched the archive on about 98.5% of overlapping hours (`docs/bias/bias_slicing.md`, "Trade-offs"). How the three sources are combined: `docs/features/counts_hourly.md`, "Count sources". A second Wayback copy, of the sensor table on 2022-10-24, gives the 18 retired sensors their locations ("Known issues", item 3). |

## Files (`data/raw/melbourne_portal/`)

| File | Rows | Coverage |
|---|---|---|
| `pedestrian-counting-system-monthly-counts-per-hour.parquet` | 1,624,373 | 2024-10-04 → 2026-10-03, 103 sensors, ~90% of sensor-hours present |
| `counts_per_hour_2009-05_to_2022-12-14.csv.zip` (423 MB unzipped) | 4,562,230 | **2009-05-01 → 2022-10-31** (despite the filename), 82 sensors |
| `counts_per_hour_wayback_2025-05-02.csv` (171 MB, `;`-separated, same columns as the live table) | 2,288,804 | 2021-07-01 → 2025-05-02, 98 sensors. The hourly table uses it only between the archive's last hour and the live table's first: in the team's data version of 23 October 2026, 2022-11-01 → 2024-10-03 (1,180,314 rows, 94 sensors). A fresh clone, whose live window starts later, uses a little more of it (1,218,441 rows in a clone of the same day) |
| `pedestrian-counting-system-sensor-locations.geojson` | 134 | 100 outdoor, 34 indoor; all status `A` |
| `sensor_locations_wayback_2022-10-24.json` (Wayback copy of the sensor table from the portal's old Socrata API, snapshot `20221024034400`) | 91 | Status A/R/I. Gives the locations and direction labels of the 18 archive sensors today's table no longer lists |

Both Wayback copies are the City's own files, so the City's CC BY 4.0 applies (`docs/data_licenses.md`). Their URLs and snapshot times are in `configs/data.yaml` (`wayback`) and `MANIFEST.json`.

`data/raw/melbourne_pedestrian/` holds the original hand-downloaded CSVs. That counts CSV is a **~9% sparse subset** (148,500 rows) and is superseded by the parquet above. Do not train on it.

## Schemas

**Current (API) export:** `id`, `location_id`, `sensing_date` (local date), `hourday` (0–23, local), `direction_1`, `direction_2`, `pedestriancount` (= dir1 + dir2 on every row), `sensor_name`, `location` (lat/lon).

**Archive:** `ID`, `Date_Time` (text, local), `Year`, `Month` (name), `Mdate`, `Day`, `Time` (0–23), `Sensor_ID`, `Sensor_Name`, `Hourly_Counts`. There are no directional counts.

**Direction:** labels are per sensor in the locations file (`direction_1`/`direction_2`): 53 sensors North/South, 47 East/West, indoor sensors none. Directional counts exist on every live-window row and in the Wayback copy, but **not at all in the archive**, so directional data starts 2022-11-01 (checked in `counts_hourly.parquet`: 2,913,304 rows with directions).

**Active periods:** the locations file lists only active sensors (all status `A`; installation date present for 98%). Retired sensors' active periods must be inferred from their first and last count dates.

`Sensor_ID` in the archive equals `location_id` in the current export (spot-checked by name, e.g. 2 = Bourke Street Mall (South), 61 = RMIT Building 14).

## Coverage

| Period | Sensors | Notes |
|---|---|---|
| 2009–2012 | 18 | Core CBD only |
| 2013–2016 | 32–43 | |
| 2017–2022 | 52–73 | |
| **2022-11 → 2024-10** | 94 | **From the Wayback copy** (1,180,314 rows in the team's data version): in neither the archive nor the current API window |
| 2024-10 → now | 103 | 67 of these also appear in the archive; 15 archive sensors are retired |

- 57 sensors have ≥5 years of history in the archive.
- In the current window, 48,791 sensor-days are complete (24 h). The rest are partial outages.
- Spatial extent: lon 144.929–144.986, lat -37.826 to -37.789 (CBD, Southbank, Docklands, Carlton, North Melbourne). This is **not** Greater Melbourne.

## Distribution (current window)

- Hourly mean ≈ 394, median 160, max 6,632. Right-skewed, so model on log1p or use a Poisson/Tweedie loss.
- Daily profile: low at 04:00 (~21/h), lunch peak at 12–13 (~745), evening peak at 17:00 (~800).
- Busiest: Swanston St (Swa123_T, Swa31), Southbank, QV North, Elizabeth/Flinders.
- Zeros: ~0.007% of rows (true zeros are possible; see the portal note).

## Known issues and handling

- **Clock:** both tables use local time with daylight saving. The skipped October hour (02:00) still appears in the archive (370 rows), and the repeated April hour appears once. `src/features/counts_hourly.py` drops the first and reads the second as daylight time.
- **September 2010 in the archive:** every hour of every day is stamped 12:00 AM, so each sensor has 24 different counts at midnight (12,240 rows, 510 sensor-days). The rows are still in hour order by `ID`, so `counts_hourly` numbers each sensor-day's 24 rows 0–23 by `ID` (`rehour_midnight_days`; Arshmehar's fix from `notebooks/02_combine.ipynb`).
0. **The live table is a rolling ~2-year window.** On 2026-10-04 the portal started at 2024-10-05, a day later than our 2026-10-03 pull. Re-pulls are merged into the held rows (`rolling_window` in `configs/data.yaml`), never overwritten. A dated copy of the first pull is in `data/raw/melbourne_portal/snapshots/`. Once DVC is set up, every pull is a version.

1. **The 23-month gap** (November 2022 to October 2024) is filled from a Wayback Machine copy of the portal's own export, archived on 2025-05-02 (Arshmehar, PR #16). It matched the archive and live table on about 98.5% of overlapping hours; the hourly table's `source` column says which rows came from it.
2. **Archive duplicates:** the 11,730 extra (sensor, date, hour) keys are all September 2010's midnight stamps, recovered as above. Any other duplicate would be dropped and counted in `dropped_unplaceable_duplicates`.
3. **Retired sensors:** today's sensor table has dropped 18 sensors that the archive counts (17.5% of its rows). Their locations and direction labels come from the October 2022 copy of the same table, typed Outdoor (all street sensors by name), with `location_source = wayback_2022-10-24` in the sensor tables. For the 31 North/South sensors in both tables, the 2022 copy says direction 1 = South where today's says North, so the retired sensors' direction labels may use the older convention.
4. **Sensor relocations/replacements:** the location `note` field records device swaps (e.g. 11 replaced 2019-03-22). Check for level shifts at replacement dates.
5. **Outages** appear as missing rows, not zeros. Never impute missing hours as zero.
6. **COVID (2020-03 → 2021-11)** lockdowns are a regime shift. Flag them as a feature or exclude them from the main training set, and report results with and without.
   - 24% of archive rows fall in 2020–21. Only 43 sensors have 5+ non-COVID years. North Melbourne's archive sensors (70, 76, 85–87) start in 2020–22, so that transfer precinct has almost no normal pre-gap history.
   - Live-window completeness (share of hours present over each sensor's active span): median 99%. Five sensors are under 70%: IDs 1, 123, 124, 138, 140. Down-weight or exclude them.
7. **Split by location (rule 2):** with ~100 outdoor sites, use grouped K-fold over sensors (spatially blocked, so neighbouring sensors on the same street don't straddle folds). Never split by time alone.
8. Indoor sensors (34: libraries, Fitzroy Gardens, 510–516 Elizabeth St) have no counts in this dataset and are out of scope anyway (no venue interiors).

## Structural break: Metro Tunnel (from 2025-11-30)

The Metro Tunnel opened on 2025-11-30, with the full timetable from 2026-02-01. Stations: Arden, Parkville (Grattan St, by the University of Melbourne), State Library and Town Hall (both on the Swanston St corridor), and Anzac. Town Hall's Swanston St / Flinders St entrance opened on 2026-01-29.

- Expect level shifts at Swanston St sensors and at the **University of Melbourne edge sensors (42-44, Grattan St / Swanston St)**, which are also a transfer test area.
- The 2019 CoM pedestrian network has no station entrances. Add them, with opening dates, to the graph and transit features. Otherwise post-opening flows look unexplained.
- Report results before and after the opening separately, or include a station-access feature that changes on those dates.
