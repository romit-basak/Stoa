# Explore API (contract for the Explore map)

These are the routes the Explore page uses on top of the agent and map API in [agent_api.md](agent_api.md). Explore lets a visitor:
- pick a prebuilt city, look one up, or draw a box of at most 1 km² anywhere;
- add local knowledge;
- run an ordinary day or an event with their own entries and exits;
- watch the result animated, with a microsimulation at one chokepoint.

This file is the contract: the backend and the page are built against it at the same time. Status (5 December 2026): drafted; nothing below is built yet unless marked.

The conventions in agent_api.md still apply:
- WGS84 `[lon, lat]` and GeoJSON;
- local site times with no offset;
- `{"detail": ...}` errors;
- `{"value", "source", "evidence"}` on every filled value.

The "Rules for the UI" in agent_api.md bind this page too.

## Where the APIs are

The dashboard server answers `GET /api-config.json` with every API the page can reach:

```json
{
  "api_url": "https://stoa-api-….run.app",
  "sites": {
    "melbourne": {"url": "https://stoa-api-….run.app", "label": "Melbourne"},
    "boston": {"url": "https://stoa-api-boston-….run.app", "label": "Boston"},
    "manhattan": {"url": "https://stoa-api-manhattan-….run.app", "label": "Manhattan"}
  },
  "sandbox_url": "https://stoa-api-sandbox-….run.app",
  "replay_url": "https://storage.googleapis.com/…/dashboard/replays/"
}
```

- `api_url` stays for the existing dashboard.
- The server builds this from `STOA_EXPLORE_CONFIG`, a JSON string. A missing site or sandbox means it isn't offered.

**Site base URL.** Every route below that isn't under `/sites` is relative to a site's base URL:
- for a prebuilt site, its `url`;
- for a drawn box, `{sandbox_url}/sites/{site_id}`, once that site is ready.

The page treats both alike.

## Site information

### `GET /site`
Sent to a site's base URL:

```json
{
  "site": "boston", "label": "Boston",
  "bbox": [-71.191, 42.227, -70.986, 42.400], "center": [-71.06, 42.36],
  "timezone": "America/New_York", "variant": "portable", "validated": false,
  "caveats": ["Validated in Melbourne. Here this is a relative pattern from the portable model, not measured counts."],
  "counts": {"segments": 212345}
}
```

- `validated` is true only for Melbourne.
- When it's false, the page shows `caveats[0]` in a banner that can't be dismissed, on every result.

## Drawn boxes (sandbox only)

### `POST {sandbox_url}/sites`
`{"bbox": [minLon, minLat, maxLon, maxLat]}`

- **202:** `{"site_id": "box-3f9a1c2e", "status": "queued", "area_km2": 0.94}`.
- **The id is a hash of the rounded box,** so drawing the same box again returns the same id. If that site is already built, its status is `ready` at once.

Errors:
- **422** for a box over 1 km² (the area is geodesic), or one that crosses the antimeridian or a pole.
- **409** when two builds are already running: "Two areas are building; try again in a minute."

### `GET {sandbox_url}/sites/{site_id}`

```json
{
  "site_id": "box-3f9a1c2e", "status": "building", "stage": "features",
  "stages": [{"name": "osm", "seconds": 4.1}, {"name": "dem", "seconds": 6.0}, {"name": "extract", "seconds": 3.2}],
  "elapsed_s": 21.4, "bbox": [2.340, 48.853, 2.353, 48.861], "area_km2": 0.94,
  "error": null,
  "metering": {"area_km2": 0.94, "segments": null, "build_s": null}
}
```

- **`status`** is one of `queued`, `building`, `ready` or `failed`.
- **`stage`** is one of: `osm`, `dem`, `landcover`, `weather`, `calendars`, `extract`, `graph`, `features`, `shade`, `tables`, `venues`, `gazetteer`, `checks`, `load`.
- **When failed,** `error` is a sentence for a person, for example "OpenStreetMap has no walkable ways in this box."
- **`metering`** holds what pricing by area and graph density would use. The page shows the segment count and build time only.
- **Polling:** the page polls every 2 s.

### `GET {sandbox_url}/sites`
`{"sites": [{"site_id", "status", "bbox", "label"}]}` lists the boxes built or cached, most recent first, so a visitor can reopen one.

## An event from the form (no LLM)

### `POST /agent/sessions/{session_id}/event`
This sets the session's event from the page's form. Everything typed is the user's own input; everything clicked is `map`.

```json
{
  "name": "Product launch",
  "date": "2026-12-12",
  "gates_open": "17:30", "start": "19:00", "end": "21:30",
  "crowd": 1000,
  "venue": {"point": [-71.0892, 42.3398]},
  "gates": [
    {"point": [-71.0889, 42.3401], "role": "entry"},
    {"point": [-71.0897, 42.3395], "role": "exit"},
    {"point": [-71.0884, 42.3393], "role": "both"}
  ],
  "arrival_modes": {"walk": 0.5, "train": 0.3, "bus": 0.2}
}
```

**Fields:**
- **`venue`** is optional. Its forms:
  - `{"point": [...]}`;
  - `{"place_id": "venue/…"}` for a detected or listed venue;
  - left out, the venue is the centre of the gates, labelled as such.
- **`gates`:** at least one. `role` is `entry` (used on arrival), `exit` (used on departure) or `both`.
- **Required:** `date`, `start` and `crowd`.
- **Optional fields** get labelled defaults (source `default`, with the reason as `evidence`):
  - `gates_open` and `end` (from the event kind's defaults);
  - `arrival_modes` (`default_arrival_modes` in `src/agents/event_spec.py`).
- **`arrival_modes`** keys are `walk`, `train`, `tram`, `bus`, `car`, `rideshare` and `bike`. The shares must add up to 1 (within 0.006). Car and rideshare need parking or rideshare pins.

It returns the scenario (agent_api.md), with each field's source. Then call `POST /walkers` as in agent_api.md.

**One crowd simulation at a time.** Each API instance runs one `POST /walkers` or `POST /fair` at a time (`src/api/sim_slot.py`). Runs that overlapped used to share the CPU until one hit Cloud Run's 900 s timeout (issue #163). A request that arrives while another is running gets `429` straight away, with a `detail` the page shows and `Retry-After: 60`. A run from a page that was reloaded keeps the slot until it finishes.

## Local knowledge

### `POST /agent/sessions/{session_id}/knowledge`
`{"text": "Columbus Ave has no lights past the park, so no one walks it at night"}`

- **What it does:** it parses one statement into a pending adjustment, with no other LLM steps.
- **Rule 11:** the parser picks the places, the direction (more or fewer) and the conditions. It never picks a size.

```json
{
  "change_id": "chg-4",
  "statement": "Columbus Ave has no lights past the park, so no one walks it at night",
  "direction": "fewer",
  "conditions": {"light": "dark"},
  "places": [{"index": 0, "mention": "Columbus Ave past the park", "segment_ids": null,
              "candidates": [{"place_id": "street/Columbus Avenue", "label": "Columbus Avenue",
                              "segment_ids": ["29600101-3", "29600101-4"]}]}],
  "questions": []
}
```

**Then the existing flow:**
1. The user confirms the segments with `POST /places/confirm` (`field: "places"`, `change_id`, `index`, `segment_ids`).
2. The user confirms the change with `POST /changes/{change_id}/confirm` and `{"strength": "slight" | "moderate" | "strong"}`.

**Errors:**
- **422** when the text isn't a statement about where people walk ("Tell me which streets this is about and whether people walk there more or less").
- **503** when the parser is down. The page then offers a form: pick segments, more or fewer, an hour range and a strength. It sends that to the same route, with no LLM involved, as `{"form": {"statement": "…", "segment_ids": ["…"], "direction": "more" | "fewer", "from_hour": 18, "to_hour": 24, "strength": "slight" | "moderate" | "strong"}}` (`to_hour` is the hour after the last one). It answers like a parsed statement, with the places already holding `segment_ids`; the page shows it as a pending change with the strength the user picked, and the user still presses Confirm.

**What the adjustment does:**
- **Predictions:** confirmed adjustments change `/run` and `/predict` figures as labelled pairs ("model" and "with your statement").
- **Walkers:** a "fewer" adjustment also makes its segments costlier for walkers while its conditions hold. This is labelled as an assumption in the walker bundle's caveats.

## Animation

### `GET /agent/sessions/{session_id}/bundles/{bundle_id}/animation`

**For a run bundle (an ordinary day):**

```json
{
  "kind": "run", "hours": ["2026-12-12T06:00:00", "2026-12-12T07:00:00"],
  "segments": [{"segment_id": "123457-0", "total": [210.0, 340.5], "low": [150.0, 260.0], "high": [290.0, 455.0],
                "adjusted": null}],
  "unit": "people per hour", "caveats": ["…"]
}
```

`/run` takes `"from_hour": 0, "to_hour": 24` for a full day (`to_hour` is the hour after the last one).

**For a forecast bundle (an event):**

```json
{
  "kind": "forecast", "block_minutes": 5,
  "blocks": ["2026-12-12T17:30:00", "2026-12-12T17:35:00"],
  "speed_mps": 1.3,
  "people_per_dot": 5,
  "routes": [
    {"route_id": "r12", "phase": "arrival", "access": {"name": "Ruggles", "mode": "train"},
     "gate": 0, "length_m": 640.2,
     "geometry": {"type": "LineString", "coordinates": [[-71.0890, 42.3365], [-71.0889, 42.3401]]},
     "starts": [12.4, 30.1]}
  ],
  "segments": [{"segment_id": "123457-0", "walkers": [4.0, 9.5]}],
  "caveats": ["Each dot stands for 5 expected walkers on a sampled route. No individual is tracked.", "…"]
}
```

**Route fields:**
- **`routes[].starts`** is the expected number of walkers starting that route in each block. Each route runs from its access point (a stop, a station or a ring node) to the gate for arrivals, and from the gate for departures.
- **Totals add up:** the `starts` of one phase's routes, over all blocks, sum to the crowd. Arrivals and departures each carry the whole crowd, so all `starts` together come to twice the crowd. The `segments[].walkers` summed over a segment's blocks equal that segment's walker total in the bundle.
- **`people_per_dot`** is chosen so at most about 3,000 dots are on screen at once.

**How the page draws it:**
- moves dots along `geometry` at `speed_mps`;
- uses `segments` for a choropleth under the dots;
- uses the bundle's `hours` for the clock.

## Campus fairs

### `POST /agent/sessions/{session_id}/fair`
`{"event": "fall_fest_2026_boston", "crowd": 6000, "on_campus_share": 0.6, "passer_stop_chance": 0.05}`

Runs a campus fair's walkers (`src/api/fair_routes.py`, `src/simulation/campus_event.py`). A fair is a config under `configs/` with a `live` block whose `site` is the site this API serves; Boston has `fall_fest_2026_boston`. `crowd`, `on_campus_share`, `passer_stop_chance` (0 to 0.5, for a config with `behaviour.stalls`) and `seed` are optional and default to the config's values, labelled as defaults in `inputs`. The first call on an instance builds the fair's setup (about 30 s on Cloud Run, 7 s on a laptop); later calls take about 2 s.

Attendees start from residence halls, T stations and the streets about 1 km out, pick 2 to 5 zones in proportion to their tables with no interest in particular clubs, visit them nearest first, spend their time there at the stalls and leave after 1 to 2 hours. With `behaviour.stalls`, each zone's stalls stand evenly along its table paths, and at each stall an attendee walks past without having picked the zone, they stop with `passer_stop_chance` for `stop_minutes`, which delays the rest of their walk and comes out of their time in the zones they picked. The response:

- **`zones`**, sorted by `walked_through`. Each has `tables`, `categories` (tables per club category, our grouping), `mostly`, `path_m`, `chose_it` (attendees who picked the zone), `walked_through` (attendees who walked along its table paths without picking it), `stopped_in_passing` (those of them who stopped at a stall), `stalls` (one assumed spot per table, spread evenly), `peak_at_tables` with `peak_block`, `centre` and `paths` (GeoJSON MultiLineString).
- **`animation`**, the forecast animation's shape (`kind: "forecast"`) with one dot per person (`people_per_dot` is 1): `blocks`, `block_minutes`, `speed_mps`, `lines` (the path lines the routes share), and `routes`, one per distinct leg. Each route has its `phase` (arrival, between or departure), `length_m`, `segs` (its paths in walking order, as indices into `lines`; the page joins them end to end) and `start_blocks` ([block, people] pairs). Every walk is drawn unless the config sets `live.max_routes`, which keeps the busiest routes only; `routes_folded` and `walks_shown_share` say what that left out. A route where people stop at stalls carries `stops`: [path index, share of its walkers who stop there, average seconds of a stop]. The page picks which dots stop, the same ones on every frame, and each stands still for the whole stop. Then `segments`, with people on each path per block, walking or at the stalls, and `at_stalls`, people at each zone's stalls per block.
- **`geojson`**: those segments' lines.
- **`figures`**: attendees, people at the tables at the busiest moment, its time, and the zone count.
- **`caveats`**: planning guidance only (rule 7); the assumed attendance; the blind-walker behaviour; table placement inside zones; the stall stops and their chance; "walked through" as visible impressions, not visits (rule 8); the category grouping; origins; no counts to check against.

Further fields, used by events that aren't campus fairs (Boston has `boston_marathon_2026_boston`, the [marathon case study](../case_studies/boston_marathon_2026.md)):
- **`stations`**: people entering each station per 30 minutes (`slot_minutes`, `slots`, and per station `total`, `by_kind` with `attendee` and `finisher`, `per_slot`), from the walkers who leave by T. Closed stations (`origins.stations_closed`) get nobody.
- **`course`**: the closed course and the finish as GeoJSON, for a config with `closed_course`. The course is a barrier: walking edges within `buffer_m` of it are removed except at listed `crossings` and on bridges.
- **`words`**: the labels the page uses for this event (people, zones, "chose", "walked through"), from `live.words`.
- **`zones[].spots`**: where people in the zone are drawn, its stalls or else points every 6 m along its paths; `zones[].tables` is null when zones are weighted by path length (`zone_weights: path_length`).
- **`caveats`**: a config with its own `caveats` list (a race) uses it instead of the fair's, followed by the user's numbers and the no-counts line.

Configs can also set `origins.station_choice` (people use stations near the zones they arrive at and leave from, 1 / (1 + d / decay_m) within radius_m), leave out residence halls (no `campus_box`), and add `origins.finish`, a second stream leaving a meeting point at times from an assumed finish curve.

Refusals: 404 for a gone session or a name that isn't a live fair, 422 for a bad name, another site's fair or a crowd above `live.max_crowd`.

## Chokepoint microsimulation

### `POST /agent/sessions/{session_id}/bundles/{bundle_id}/chokepoint`
`{"point": [-71.0889, 42.3401], "radius_m": 150, "minutes": 15}`

The bundle must be a forecast bundle. The site API:
1. builds the walkable shape around the point from the bundle's routes, buffered to a labelled width with buildings cut out;
2. takes the busiest `minutes` of walkers on those routes;
3. sends both to the microsimulation service.

At a busy spot on Cloud Run it answers in about 90 s for 5 minutes and up to about 3 minutes for 15:

```json
{
  "kind": "microsim", "t0": "2026-12-12T21:35:00", "dt_s": 0.5,
  "area": {"type": "Polygon", "coordinates": [[[-71.0902, 42.3392], "…"]]},
  "agents": [{"id": 0, "t_start": 3.5, "track": [[-71.0891, 42.3396], [-71.0891, 42.3397]]}],
  "counts_5min": [{"block": "2026-12-12T21:35:00", "crossing": 182}],
  "figures": [{"key": "agents", "value": 640, "unit": "people", "text": "640"}],
  "caveats": [
    "Planning guidance only: a simulation of walking at this spot, not a crowd-safety assessment.",
    "At these settings the simulator moves dense crowds through narrow gaps about three times too slowly (checked against Jülich experiments).",
    "Walkway widths are an assumption (3 m), and the outdoor approach is simulated, never the venue's interior."
  ]
}
```

**Track fields:** `agents[].track` holds one position every `dt_s` from `t_start` (seconds after `t0`) until the agent leaves the area.

**Limits:** at most 2,000 agents and 15 simulated minutes.

**Errors:**
- **422** when no route passes within `radius_m` of the point.
- **503** when the microsimulation service is down. The page then offers the recorded replay, if there is one.

## Detected venues

`GET /map/venues` (agent_api.md) also returns venues detected from OpenStreetMap on sites that have no listed venues:

```json
{"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": ["…"]},
  "properties": {"place_id": "venue/way/123", "label": "Matthews Arena", "detected": true,
                 "gates": [{"point": [-71.0880, 42.3412], "osm": "node/456", "label": "entrance"}]}}]}
```

- **Detected venues are proposals.** The page shows them as suggestions; nothing is used until the user confirms the venue and gates in the event form.
- **No capacity:** a detected venue has none, so the user types the crowd.

## Replays

`?replay=<name>` makes the page read every response from `{replay_url}<name>/` instead of calling an API.
- **File names:** the method and the path with `/` replaced by `_`, for example `POST_agent_sessions_X_walkers.json`. Session and bundle ids are recorded as `X` and `B`, a drawn site's id as `S`, and the query string is dropped. Paths are relative to the base the call went to (the sandbox for `/sites`, else the site base URL).
- **Repeats:** a second call to the same file name is saved as `<name>.2.json`, a third as `.3.json`; the page asks for the same numbers and reuses the last file it read when one is missing.
- **Errors** are saved as `{"__status": <code>, "detail": ...}` and replayed as that error.
- **`manifest.json`** in the folder names the site (`site`, `label`, `kind`: `prebuilt` or `box`) so the page opens it at once.
- **Recording:** `python -m src.dashboard.record_replay --name <name> --script <steps.yaml>` runs the steps against live APIs and saves the files. The page plays them back with the network off.

The page itself, how to run it locally and how it behaves when a route is missing: [docs/dashboard/explore.md](../dashboard/explore.md).
