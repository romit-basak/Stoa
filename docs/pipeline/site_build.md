# Site builds

Melbourne's graph and features are built by the daily `stoa_pipeline`, which also needs its counts. Every other site the app serves, or the transfer test needs, is built by `stoa_site_build` (`dags/stoa_site_build.py`), triggered by hand with `site` set:

| Site | Why | Extra layers |
|---|---|---|
| `neu_boston` | The demonstration (no local counts) | City of Boston building heights, NAIP 2023 and MassGIS 2025 imagery |
| `nyc` | The cross-city transfer test (NYC DOT counts are evaluation only) | None |

Tasks: pull OSM, DEM, WorldCover, weather, calendars and the site's extra layers (`sites.<site>.extra_ingest` in `configs/data.yaml`); run the OSM stages (extract, graph, features, shade; each skipped when nothing it reads changed); write the small tables serving reads in place of the extract (`src/features/osm_tables.py`: venue outlines, transit lines, walker destinations; [osm_features.md](../features/osm_features.md#tables-for-serving-without-the-extract)), then the gazetteer, which reads the venue outlines from them; check the segment table; version the data. A site is configured in five places, and `tests/test_site_config.py` checks they agree: `sites`, `osm.extracts`, `worldcover.tiles` and `calendars.holidays` in `configs/data.yaml`, and `sites` in `configs/features.yaml`.

## Sites from a drawn box (`src/sites/`)

Explore lets a visitor draw a box of at most 1 km² anywhere and get a site built from it, with no hand-edited config. `python -m src.sites.build --bbox minLon,minLat,maxLon,maxLat` (or `build_site(bbox, progress=...)` in-process) does it:

1. `src/sites/derive.py` writes the site record. The id is `box-` and 8 hex characters of a hash of the box rounded to 4 decimal places, so the same box drawn again is the same site. The area is geodesic; boxes over 1 km², across the antimeridian or beyond 80 degrees of latitude are refused with a sentence saying why. The build extent is the box plus 1,700 m (the largest metric radius plus 100 m), so segments in the box get exact network metrics. The UTM zone and time zone (timezonefinder) are computed. A Nominatim reverse lookup of the box's centre (cached, at most one request a second, the project's generic client name) gives the country and subdivision for public holidays, the DEM and a short label. If the lookup fails, the site has no holidays and its record says so. The DEM is USGS 3DEP at 10 m in the US, the GA 5 m DEM in Australia and SRTM 1 arc-second elsewhere. The site is served with the portable model only.
2. The record is written to `$STOA_SITE_DIR/<site_id>/site.yaml` (default `data/sites/`, git-ignored). `load_config()` and `load_features_config()` merge it into the five places `tests/test_site_config.py` checks, plus the site's surroundings paths. A record only adds keys, so it can't change a configured site. With no records, the configs are exactly the files.
3. The stages run in the order of the contract's `stage` list: osm, dem, landcover, weather, calendars, extract, graph, features, shade, tables, venues, gazetteer, checks. DEM, land cover, weather and calendars run in threads while OSM is fetched. A failed DEM, land cover or weather pull is marked skipped and the column stays missing; any other failure stops the build with a message for a person. Weather is only the last 30 days of the archive, because serving predicts from the Open-Meteo forecast. `venues` calls `src.features.osm_tables.detect_venues(site)` once it exists.
4. `site.yaml` holds the record with its metering (area, segments in the box, build seconds); `build.json` holds the stages and their seconds. The layers go where any site's go.

The osm stage takes the box from the first source that has it, and its stage entry names that source (`source`). First comes a held extract that covers the build extent (a configured site's pinned extract, or one saved in `data/raw/osm/fallback/`): `held:<file>`. Next is the BBBike city whose boundary contains it, from `configs/bbbike_cities.yaml` (238 cities, written by `python -m src.sites.bbbike_index`, one request a second): `bbbike:<city>`. Its extract is downloaded once to `data/raw/osm/bbbike_cache/` and reused for every later box in that city. Last is Overpass: overpass-api.de, then the Private.coffee instance (also reachable as overpass.kumi.systems, so those two fail together), each with a 40 s query timeout, one retry, and no endpoint started after 120 s: `overpass:<host>`. If none answers, the build fails with "No map source answered for this area. Try a city centre, or again in a minute."

An extract is cut in one pass in which untagged nodes never reach Python, then a pass for the nodes and ways they reference. Cuts and Overpass both keep buildings and POIs only within 500 m of the box (`osm.overpass.detail_m`): POIs count within 400 m along the network and buildings within 25 m. The one approximation is shade from towers more than 500 m away at a sun under 10 degrees. Everything is written as `.osm.pbf`, so every reader stays the same.

Overpass against BBBike, NEU box, 5 December 2026: the same box built from Overpass and from the BBBike CambridgeMa extract gave the same 2,182 in-box segments, with the same ids and geometry. Over the whole build extent, 4 of about 27,900 segments differed: OSM edits made between the BBBike snapshot (28 November) and the live Overpass data. In-box metrics agree to a median relative difference of 0.03%. Angular choice at 1,600 m differs by more than 1% on 252 segments, since the edits change routes through them.

Times measured on 5 December 2026 (laptop, 10 cores, numba kernels cached; OSM cut from BBBike city extracts held in `fallback/`, because the public Overpass servers were overloaded or broken that day):

| Stage (seconds) | NEU Boston | Paris, 4th arrondissement | Shibuya, Tokyo |
|---|---|---|---|
| osm | 11.0 | 34.1 | 14.5 |
| dem, landcover, weather, calendars (in parallel with osm) | 1.2, 1.3, 0.9, 0.1 | 15.1, 1.2, 0.9, 0.1 | 14.5, 1.2, 0.9, 0.1 |
| extract, graph | 2.5, 1.8 | 7.4, 6.8 | 2.1, 1.2 |
| features | 20.1 | 85.9 | 10.6 |
| shade | 2.3 | 6.6 | 5.2 |
| tables, gazetteer, checks | 0.7, 0.4, 0.8 | 1.4, 0.4, 0.9 | 0.6, 0.2, 0.8 |
| **Total** | **39.5** | **143.5** | **35.2** |
| Segments in the box / in the build | 2,182 / 27,936 | 4,227 / 56,404 | 2,694 / 19,676 |

A box only BBBike covers (Sol, Madrid, 0.98 km², 1,684 segments in the box and 25,407 in the build) took 55.5 s from a cold cache. That includes the osm stage at 20.3 s, of which 4 s was downloading the 78 MB Madrid extract. Built again with the extract cached, it took 51.2 s, with the osm stage at 16.5 s.

All segment checks pass. Paris's time is mostly angular choice at 1,600 m over the dense buffer. The NEU box fetched from Overpass took 108 s for the osm stage alone (one 504 and a retry), so a box no held extract covers depends on how busy the public servers are.

## Segment checks (`src/pipeline/validate_segments.py`)

Errors fail the task, so a broken table is never versioned: the columns and types in `src/features/schema.py`; unique `segment_id`; betweenness and reach present for every segment in the metric graph; reach that never shrinks as the radius grows; lengths, coverage, counts and distances in range. A warning: under 80% of segment length in the main connected network. The report is `data/processed/validation/<site>/segments_validation.json`.

## NEU Boston, 25 October 2026

| | |
|---|---|
| Walkable ways in the bbox | 4,330 |
| Segments | 9,345 (with 3 inferred crossings and the plaza edges) |
| Length in the main network | 99.9% |
| Separate-sidewalk roads left out of the metrics | 332 of 409 (77 kept as the only link somewhere) |
| Entrances | 198 (61 linked in the routing graph, 23 edges split) |
| Build time | about 25 s for the OSM stages |

Massachusetts Avenue and Ruggles Street lead angular choice, as expected for the campus edge.

Rebuilt on 2 December 2026 with the Green Line E halts counted as tram stops (3 stops; segments unchanged). See `docs/data_cards/neu_boston.md`.

## NYC, 25 October 2026

The transfer test needs features only at NYC DOT's 114 count locations, so the build is clipped (`sites.nyc.feature_mask` in `configs/features.yaml`). The extract keeps everything within 1.9 km of a count location: the 200 m mask radius, plus the largest metric radius (1,600 m), plus 100 m. A segment inside the mask therefore gets the same network metrics it would get from a city-wide graph. Segments in the mask are flagged `in_feature_mask`, and shade is computed only for them. NYC's DEM is USGS 3DEP at 10 m, fetched in tiles of at most 2,500 pixels a side.

| | |
|---|---|
| Walkable ways in the clip | 251,306 |
| Segments | 594,712, of which 33,013 are in the mask |
| Length in the main network | 90.5% (the clip cuts the network into islands at its edge) |
| Left out of the metric graph | 19,690 segments |
| Inferred crossings, plaza edges | 68, 13,146 |
| Entrances | 6,201 (3,984 linked in the routing graph, 2,080 edges split) |
| OSM building heights | 583,669 tagged, 843 from levels, 9,893 at the 9 m default |

| Stage | Time | Peak memory |
|---|---|---|
| Extract | 104 s | 3.1 GB |
| Graph | 102 s | 1.6 GB |
| Features | 12 min (angular choice at 1,600 m takes 7 of them) | 4.8 GB |
| Shade | 5 min | 3.1 GB |

Memory doesn't follow segment count: Melbourne's 111,465 segments peak at 3.3 GB in the features stage, because its dense centre reaches more segments within 1,600 m. So the stage's preflight is a plain limit, `network_metrics.max_segments` (800,000). A site over it stops at once and needs a feature mask or a larger machine.

All segment checks pass. The NYC counts are never read by the training frame (`check_site` rejects every site except the one the hourly table is built for, Melbourne).

## Boston and Manhattan, 5 December 2026

These are the Explore demo's prebuilt cities (`boston` and `manhattan` in `configs/data.yaml`), both served with the portable model only. They are an unvalidated transfer, and every result says so (core rule 10). Manhattan is an Explore site only: the NYC DOT counts are never read here.

The two builds ran from a clean copy of main on a laptop (Apple M4, 16 GB), with every step `stoa_site_build` runs. They left out Boston's building heights, which the real build adds for shade.

| | Boston (whole city) | Manhattan |
|---|---|---|
| Box | -71.191, 42.227 to -70.986, 42.400 | -74.020, 40.698 to -73.907, 40.882 |
| Segments | 241,282 | 231,175 |
| Length in the main network | 98.9% | 99.3% |
| Downloads (OSM, DEM, land cover, weather, calendars) | 47 s | 94 s |
| Extract | 63 s | 137 s |
| Graph | 20 s | 40 s |
| Features (angular choice at 1,600 m) | 201 s (97 s) | 302 s (155 s) |
| Shade | 148 s | 189 s |
| Tables, gazetteer, checks | 43 s | 39 s |
| Total | 8.7 min | 13.3 min |
| Peak memory | 3.3 GB | 4.6 GB |

All segment checks pass. Both cities have about 2.2 times Melbourne's segments. Their services get 12 GiB (`sites.<site>.serve_resources`, which `ops/gcp/deploy_api.sh` reads), since a Melbourne closure already peaks near 3.9 GB.

To deploy one: run `stoa_site_build` with `site` set, then `python -m src.serving.publish --site <site>`. The publish starts `deploy-api.yml` with that site, which deploys `stoa-api-<site>` with `STOA_SITE` set.
