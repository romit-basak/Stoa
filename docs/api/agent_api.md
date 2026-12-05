# Agent and map API (draft for the dashboard)

The endpoints the dashboard needs to run the planning agent and an editable map. They sit in `stoa-api` next to `/predict`. Status (2 December 2026): every endpoint below is built (`src/api/agent_routes.py`, tests in `tests/api/test_agent_routes.py`, `tests/api/test_agent_graph_routes.py` and `tests/api/test_walkers_route.py`). The walkers endpoint answers 409 while the walker forecast is turned off (see its section). Two parts are stubs for now: `/messages` runs intake only, and a `note` annotation is stored but not yet turned into an adjustment. Both wait for the agent's loop (build plan step 6). Closures, entrances and added paths need the deployed image to have the graph tables they read (docs/features/closures.md). Added paths and the detected-paths layer were added on 3 December 2026. The agent runs on the site's first served variant (`sites.<site>.serve_variants` in `configs/data.yaml`): rich for Melbourne, portable for NEU Boston. The Explore page's routes (`GET /site`, the event form, local knowledge and the animation payloads) are in [explore_api.md](explore_api.md).

The agent behind them is in `src/agents/` (see [tools.md](../agents/tools.md)). Read "Rules for the UI" before building any screen, because several of them are core rules the API relies on the UI to keep.

## Conventions

- JSON in and out. Coordinates are WGS84 `[lon, lat]`, and map data is GeoJSON, so Leaflet's `L.geoJSON` can draw it as it comes.
- Times are the site's local clock, without a UTC offset: `"2026-12-05T19:00"`.
- IDs are opaque strings. Segment IDs (`"123456-0"`) are stable only within one OSM extract, so don't store them across deploys.
- Errors: HTTP 4xx with `{"detail": "..."}`, written for a person to read.
- Every value the agent fills carries its source, as `{"value", "source", "evidence"}`:

| `source` | Meaning | How to show it |
|---|---|---|
| `user_text` | The user's own words | Show `evidence`, the quoted span |
| `map` | The user picked or confirmed it on the map | A map pin icon |
| `default` | A labelled default | A "default" badge with `evidence`, e.g. "default length for an AFL game" |
| `public_data` | A public dataset | A "public data" badge with `evidence`, which names the source |

## The map

### `GET /map/segments?bbox=minLon,minLat,maxLon,maxLat`
The walkable segments in a box, for drawing and for picking. At most 5,000 features; a larger box returns 413, so zoom in first.

```json
{"type": "FeatureCollection", "features": [
  {"type": "Feature",
   "geometry": {"type": "LineString", "coordinates": [[144.9631, -37.8136], [144.9640, -37.8139]]},
   "properties": {"segment_id": "123456-0", "label": "Bourke Street (footway)", "highway": "footway"}}
]}
```

### `GET /map/places?q=marvel&kind=venue`
Search for named places: venues, gates and entrances, stations, stops, streets, plazas. Each result is a GeoJSON feature with `place_id`, `name` and `kind`. Use it for a search box; the agent uses the same table.

### `GET /map/venues`
The site's listed venues (`configs/events.yaml`, only those inside the site's box), with their capacity and its source where one is known. On a site with none listed, the venues detected from OpenStreetMap tags, with proposed gates and no capacity. Also as GeoJSON `features` ([explore_api.md](explore_api.md), "Detected venues").

### `GET /map/detected_paths`
Paths that the segmentation model found in aerial imagery and OpenStreetMap doesn't have (`docs/models/segmentation.md`), for a layer the user can turn on. They are model candidates: none is in any scenario until the user picks one and it is added as a path (below). A site without candidates returns an empty collection.

```json
{"type": "FeatureCollection",
 "caveats": ["Detected paths are a segmentation model's candidates from aerial imagery (each feature names its imagery and date): ..."],
 "features": [
  {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[-71.0905, 42.3410], ["..."]]},
   "properties": {"candidate_id": "seg-258083e0c2", "length_m": 67.4, "mean_probability": 0.87,
                  "model_version": "unet_ext_off_mean@9137b5e9", "imagery": "massgis_2025_leafoff",
                  "imagery_date": "2025-03-18/2025-04-23", "status": "candidate"}}
]}
```

Show the caveat with the layer, and style candidates apart from mapped paths.

## A session

### `POST /agent/sessions`
`{"site": "melbourne"}` returns `{"session_id": "ses-…", "scenario_id": "scn-1"}`. One session is one planner's conversation and one scenario. Sessions are kept on the server: in memory at first, so a session lives on one API instance and is lost on a restart. A shared store comes later. The example values in this doc are illustrative.

### `POST /agent/sessions/{session_id}/messages`
The user's message in, the agent's turn out.

```json
{"text": "Saturday's game at Marvel, 7:25pm start, about 40,000 people, half by train"}
```

```json
{
  "reply": {
    "text": "I've noted the date, start time, crowd and train share. Which gates will be open?",
    "from": "llm",
    "grounded": true
  },
  "pending_changes": [
    {"change_id": "chg-2", "kind": "event_fields", "summary": "Set the event's date, start, expected_crowd and arrival_modes"}
  ],
  "places_to_confirm": [
    {"field": "venue", "index": 0, "mention": "Marvel",
     "candidates": [
       {"place_id": "way/22971441", "name": "Marvel Stadium", "kind": "venue",
        "reason": "name match", "point": [144.9475, -37.8165]}
     ],
     "preselect": "way/22971441"}
  ],
  "questions": ["Which gates will be open?"],
  "bundles": [],
  "caveats": ["Planning guidance: predicted passersby, not a crowd-safety assessment."]
}
```

- `reply.from` is `"llm"` or `"template"`. A narration that fails the grounding check is replaced by the template text, which says the same numbers. Show both the same way; `grounded` is for logging. For now every reply is `"template"`: the model reads the message, and code writes the reply.
- `places_to_confirm`: show the candidates on the map. When `preselect` is set, one click confirms it. Otherwise the user picks one, or picks somewhere else on the map.
- `bundles`: the IDs of any results made this turn (see "Results").

While the agent's loop (build plan step 6) isn't built, this endpoint runs the intake step only: it fills the event spec, returns questions for what's missing, and makes no runs. Without a language model on the server (`STOA_AGENT_LLM=off`, or no Vertex AI credentials), it answers 503 with a message to use the form; every other endpoint still works, so the dashboard can fall back to the form and the map. When the model can't read the message, or reads nothing in it, the reply says so and nothing is proposed.

### `GET /agent/sessions/{session_id}/scenario`
The current state, for the side panel:

```json
{
  "scenario_id": "scn-1",
  "event": {
    "venue": {"value": {"query": {"mention": "Marvel"}, "confirmed": {"label": "Marvel Stadium", "osm": "way/22971441"}},
              "source": "user_text", "evidence": "Marvel"},
    "start": {"value": "19:25:00", "source": "user_text", "evidence": "7:25pm start"},
    "end": {"value": "22:25:00", "source": "default", "evidence": "default length for afl: 3 h"},
    "expected_crowd": {"value": 40000, "source": "user_text", "evidence": "about 40,000 people"}
  },
  "missing": ["gates", "arrival_modes"],
  "closed_segments": ["123456-0"],
  "entrances": [],
  "paths": [{"ref": "path-4", "label": "detected path seg-258083e0c2", "candidate_id": "seg-258083e0c2",
             "line": [[-71.0905, 42.3410], [-71.0899, 42.3406]]}],
  "adjustments": [{"statement": "Flinders Lane is always packed after games", "strength": "moderate",
                   "not_applied": null}],
  "pending_changes": [],
  "pending_adjustments": [
    {"change_id": "chg-7", "statement": "The underpass is quiet after dark", "direction": "fewer",
     "places": [{"index": 0, "mention": "The underpass", "segment_ids": null}]}
  ]
}
```

`adjustments[].not_applied` says why a confirmed adjustment isn't applied to runs yet (its places aren't confirmed, or were confirmed as points), or is null. `pending_adjustments` lists each adjustment waiting for the user, with its places: a place with `segment_ids: null` still needs confirming on the map (below) before the user picks a strength.

## Confirming: what only the user does

### `POST /agent/sessions/{session_id}/changes/{change_id}/confirm`
### `POST /agent/sessions/{session_id}/changes/{change_id}/reject`
Every change the agent proposes waits here. Show each pending change's `summary` with Confirm and Reject buttons, and for closures, highlight its segments on the map. An adjustment's confirm must carry the strength the user picked: `{"strength": "slight" | "moderate" | "strong"}`. Returns the scenario.

### `POST /agent/sessions/{session_id}/places/confirm`
The user confirmed where a mentioned place is:

```json
{"field": "gates", "index": 0, "place_id": "node/1234"}
```

Instead of `place_id`, send `"point": [lon, lat]` for a spot the user clicked, or `"segment_ids": [...]` for segments they picked. Returns the scenario.

For a place of a pending adjustment, add its `change_id` and use field `places` with the place's `index`:

```json
{"field": "places", "change_id": "chg-7", "index": 0, "segment_ids": ["123456-0", "123456-1"]}
```

An adjustment multiplies predictions on segments, so its places take `segment_ids` only (422 for a point or a place). Only a pending adjustment's places can be confirmed (409 after it's confirmed or rejected).

### `DELETE /agent/sessions/{session_id}/adjustments/{index}`
Removes a confirmed adjustment, by its position in the scenario's `adjustments`. Later runs no longer apply it. Returns the scenario; 404 for an index it doesn't have.

## Annotating the map: the user's own edits

### `POST /agent/sessions/{session_id}/annotations`
Edits the user draws themselves. They're the user's own input (source `map`), so they apply at once with no confirm step, and the agent sees them in the scenario.

```json
{"kind": "close", "segment_ids": ["123456-0", "123456-1"]}
```

| `kind` | Body | Draw it as |
|---|---|---|
| `close` / `reopen` | `segment_ids` | Pick segments on the map |
| `entrance` | `point`, optional `label` | A pin where the new entrance is. It joins the nearest walkable path within 30 m with a new link (see "Entrances") |
| `path` | `line` (2 to 500 `[lon, lat]` points) or `candidate_id` (from `/map/detected_paths`), optional `label` | A line the user draws, or a detected path the user picks. Each end joins the nearest walkable path within 30 m (see "Added paths") |
| `gate` / `parking` / `rideshare` | `point`, optional `label` | A pin |
| `note` | `segment_ids` or `point`, plus `text` | A pin with the user's words. It will go to the agent as a local-knowledge statement to turn into an adjustment, which the user then confirms with a strength. For now it is stored and listed in the scenario's `annotations` |

Returns the scenario, plus `annotation_id` so a later `DELETE /agent/sessions/{session_id}/annotations/{annotation_id}` can undo it. Pins need an event in the scenario first (409 otherwise). The scenario lists every annotation under `annotations`.

## Results

### `GET /agent/sessions/{session_id}/bundles/{bundle_id}`
A run or a comparison: every number the text may say, with the text it must say it in.

```json
{
  "bundle_id": "res-4", "kind": "comparison", "model": "stoa-flow-rich v4",
  "hours": ["2026-12-05T18:00", "2026-12-05T19:00"],
  "figures": [
    {"key": "change:123457-0", "value": 152.3, "unit": "people", "text": "150", "segment_id": "123457-0"},
    {"key": "change_pct:123457-0", "value": 49.5, "unit": "percent", "text": "+50%", "segment_id": "123457-0"}
  ],
  "places": [
    {"ref": "123457-0", "label": "Little Bourke Street (footway)", "kind": "segment"},
    {"ref": "123456-0", "label": "Bourke Street (footway)", "kind": "closed_segment"}
  ],
  "caveats": ["Planning guidance: predicted passersby, not a crowd-safety assessment.",
              "Closed segments are cut from the walking network; …"],
  "labels": ["closure"]
}
```

Use `figure.text` wherever a number is shown, so the map, the table and the agent's text always agree.

A run whose scenario has confirmed adjustments keeps the base figures and adds the adjusted ones beside them, only for the segments an adjustment changed ([adjustments.md](../agents/adjustments.md)):

```json
"figures": [
  {"key": "total:123457-0", "value": 2410.0, "unit": "people", "text": "2,400", "segment_id": "123457-0"},
  {"key": "adjusted_total:123457-0", "value": 2702.0, "unit": "people", "text": "2,700", "segment_id": "123457-0"},
  {"key": "adjusted_peak:123457-0", "value": 610.4, "unit": "people per hour", "text": "610",
   "segment_id": "123457-0", "hour": "2026-12-05T22:00:00"},
  {"key": "adjustment_effect:1", "value": 32.0, "unit": "percent", "text": "+32%"}
],
"caveats": ["Planning guidance: predicted passersby, not a crowd-safety assessment.",
            "The adjusted figures include your statement \"Flinders Lane is always packed after games\" at slight strength: +32% on the segments confirmed for it in the hours its conditions hold. …"],
"labels": ["adjustment"]
```

`adjusted_peak_low` and `adjusted_peak_high` give the adjusted interval at the adjusted peak hour. Show the base and the adjusted figures as a labelled pair ("model" and "with your statement"), never the adjusted one alone.

### `GET /agent/sessions/{session_id}/bundles/{bundle_id}/geojson`
The same result as segments for a choropleth. Each feature's properties hold `segment_id`, `label`, `kind`, and the figures for that segment by key (`total`, `peak`, `peak_low`, `peak_high`, with adjustments also `adjusted_total`, `adjusted_peak`, `adjusted_peak_low` and `adjusted_peak_high`, or `change` and `change_pct`; for a walker forecast `walkers_peak`, `walkers_total`, `background`, `background_low`, `background_high` and `with_event`), as `{"value", "text"}`. A walker forecast's per-hour figures are under `hourly`, by kind: `{"walkers": [{"hour", "value", "text"}, …], "background": [...]}`.

### `POST /agent/sessions/{session_id}/run`
A run straight from the UI, with no LLM: `{"segment_ids": [...], "date": "2026-12-05", "from_hour": 17, "to_hour": 23}`, or `"bbox"` instead of `segment_ids` (at most 200 segments, or 2,000 on a small site such as a drawn box). `to_hour` is the hour after the last, so a full day is `"from_hour": 0, "to_hour": 24`. It returns a bundle, like the agent's `run_prediction`. This is the form fallback: the dashboard must work with the LLM off (llm_agents.md, "Fallbacks").

### `POST /agent/sessions/{session_id}/walkers`
The event's own crowd walking to and from the venue (the forecast mode, [forecast.md](../simulation/forecast.md)), straight from the UI, as the agent's `run_walkers` does. The body is optional: `{}` reports the 10 segments with the most walkers, `{"segment_ids": [...]}` or `{"bbox": [minLon, minLat, maxLon, maxLat]}` (at most 200 segments) reports those. It runs on the scenario's confirmed event only, routed around its confirmed closures, and doesn't count against the agent's run budget.

It returns a bundle of kind `forecast`:

```json
{
  "bundle_id": "res-6", "kind": "forecast", "model": "forecast mode walkers; background stoa-flow-rich v4",
  "hours": ["2026-12-12T17:00:00", "2026-12-12T18:00:00"],
  "figures": [
    {"key": "crowd", "value": 30000, "unit": "people", "text": "30,000"},
    {"key": "share:train", "value": 50.0, "unit": "percent", "text": "50%"},
    {"key": "walkers_peak:123457-0", "value": 2012.4, "unit": "people per hour", "text": "2,000",
     "segment_id": "123457-0", "hour": "2026-12-12T18:00:00"},
    {"key": "background:123457-0", "value": 640.2, "unit": "people per hour", "text": "640",
     "segment_id": "123457-0", "hour": "2026-12-12T18:00:00"},
    {"key": "with_event:123457-0", "value": 2652.6, "unit": "people per hour", "text": "2,700",
     "segment_id": "123457-0", "hour": "2026-12-12T18:00:00"},
    {"key": "walkers@2026-12-12T17:00:00:123457-0", "value": 512.0, "unit": "people per hour",
     "text": "510", "segment_id": "123457-0", "hour": "2026-12-12T17:00:00"}
  ],
  "places": [
    {"ref": "123457-0", "label": "Bourke Street Footbridge (path)", "kind": "segment"},
    {"ref": "access:Southern Cross", "label": "Southern Cross", "kind": "place"}
  ],
  "caveats": ["Planning guidance: predicted passersby, not a crowd-safety assessment.",
              "Simulated walkers: one plausible set of movements …", "…"],
  "labels": ["forecast"]
}
```

Gates confirmed with a `role` (the event form, explore_api.md) are used on arrival (`entry`), on departure (`exit`) or both; gates without one are used both ways. Confirmed local-knowledge adjustments change the walkers' route costs where their conditions hold (forecast.md, "Local knowledge"). The animation for a walker bundle is `GET .../bundles/{bundle_id}/animation` (explore_api.md).

Errors: 409 while the walker forecast is turned off (`walkers.enabled` in `configs/agents.yaml`; on for the demo since 5 December 2026, still marked unvalidated, so every bundle carries the validation summary), and 422 with the reason when the event isn't ready: no confirmed event, the venue or a gate not confirmed on the map, the crowd, times or arrival shares missing, a sellout at a venue with no listed capacity, or a car share with no confirmed parking. Show the walkers' caveats with the map as for any bundle; they include that the walkers don't queue or slow down, so the numbers are not a crowd-safety, capacity or crowding assessment.

### `POST /agent/sessions/{session_id}/compare`
`{"before": "<bundle_id>", "after": "<bundle_id>"}`, two runs over the same hours, gives a comparison bundle (`change` and `change_pct` per segment), as the agent's `compare` does. Typically: run, draw a closure, run again, compare. Built.

## Routes, points, explanations and entrances

### `POST /agent/sessions/{session_id}/points`
A point the user placed on the map, so the agent can use it (`point_id`) for a route or an entrance. The agent never places one itself.

```json
{"point": [144.9658, -37.8171], "label": "new arcade entrance"}
```

```json
{"point_id": "pt-7", "label": "new arcade entrance", "point": [144.9658, -37.8171], "kind": "point", "confirmed": true}
```

### `POST /agent/sessions/{session_id}/route`
The walking route between two places under the scenario's confirmed closures and entrances, with no LLM (the agent's `query_graph`). Each end is exactly one of `segment_id`, `place_id` (from `/map/places`), `point_id` (from `/points`), or `point` with an optional `label` (a spot the user clicked).

```json
{"origin": {"point": [144.9671, -37.8183], "label": "Flinders Street Station"},
 "destination": {"segment_id": "1533378154-0"}}
```

It returns a bundle of kind `route`. With closures or entrances in the scenario, it also has the route without them and the difference (`detour_m` and `detour_min` when the edits make the walk longer, `shortcut_m` and `shortcut_min` when shorter). From the v4 release, with the pedestrian block of Degraves Street closed (trimmed):

```json
{
  "bundle_id": "res-9", "kind": "route", "model": "walking network (OpenStreetMap)", "hours": [],
  "figures": [
    {"key": "route_m", "value": 401.2, "unit": "metres", "text": "400 m"},
    {"key": "walk_min", "value": 5.14, "unit": "minutes", "text": "5 min"},
    {"key": "route_m:unedited", "value": 381.9, "unit": "metres", "text": "380 m"},
    {"key": "walk_min:unedited", "value": 4.9, "unit": "minutes", "text": "5 min"},
    {"key": "detour_m", "value": 19.3, "unit": "metres", "text": "20 m"},
    {"key": "detour_min", "value": 0.25, "unit": "minutes", "text": "under a minute"}
  ],
  "places": [
    {"ref": "pt-2", "label": "Flinders Street Station", "kind": "place"},
    {"ref": "1533378154-0", "label": "Centre Place (pedestrian)", "kind": "segment"},
    {"ref": "…", "label": "Flinders Lane", "kind": "street"},
    {"ref": "…", "label": "Degraves Street", "kind": "street"},
    {"ref": "12558458-1", "label": "Degraves Street (pedestrian)", "kind": "closed_segment"}
  ],
  "caveats": ["Walking routes follow the mapped walking network, shortest by distance, under the scenario's confirmed edits. Times assume 1.3 m/s and no waiting at crossings."],
  "labels": ["route", "closure"],
  "detail": {"connected": true, "connected_unedited": true,
             "segment_ids": ["…"], "segment_ids_unedited": ["…"],
             "streets": ["Flinders Street entrance", "Entrance/Exit 2 - Swanson Street", "Scott Alley", "Royston Place", "Flinders Lane", "Flinders Way", "Centre Place"],
             "streets_unedited": ["Degraves Street", "Centre Place"],
             "origin": {"ref": "pt-2", "label": "Flinders Street Station", "kind": "place", "snap_m": 21.0},
             "destination": {"ref": "1533378154-0", "label": "Centre Place (pedestrian)", "kind": "segment", "snap_m": 0.0},
             "speed_mps": 1.3}
}
```

When the two places aren't connected under the scenario, `detail.connected` is `false`, there's no `route_m`, and a caveat says so. A point more than 150 m from a walkable path is refused with 422. `GET .../bundles/{bundle_id}/geojson` on a route bundle gives one feature per segment, with `route`: `"scenario"`, `"unedited"` or `"both"`, so the two routes can be drawn in different styles.

### `POST /agent/sessions/{session_id}/explain`
Why the model predicted what it did for one segment and hour of a run (the agent's `explain`). `hour` must be one of the run's hours, and the segment one it predicted.

```json
{"bundle_id": "res-4", "segment_id": "12558458-1", "hour": "2026-11-17T12:00"}
```

```json
{
  "bundle_id": "res-11", "kind": "explanation", "model": "stoa-flow-rich v4", "hours": ["2026-11-17T12:00:00"],
  "figures": [
    {"key": "prediction:12558458-1", "value": 1243.8, "unit": "people per hour", "text": "1,200", "segment_id": "12558458-1", "hour": "2026-11-17T12:00:00"},
    {"key": "model_average", "value": 185.9, "unit": "people per hour", "text": "190"},
    {"key": "effect:time", "value": 208.0, "unit": "percent", "text": "multiplied the prediction by about 3.1", "segment_id": "12558458-1", "hour": "2026-11-17T12:00:00"},
    {"key": "effect:network", "value": 41.0, "unit": "percent", "text": "raised the prediction about 40%", "segment_id": "12558458-1", "hour": "2026-11-17T12:00:00"},
    {"key": "effect:surroundings", "value": -26.4, "unit": "percent", "text": "lowered the prediction about 25%", "segment_id": "12558458-1", "hour": "2026-11-17T12:00:00"},
    {"key": "effect:calendar", "value": -0.9, "unit": "percent", "text": "barely changed the prediction (under 1%)", "segment_id": "12558458-1", "hour": "2026-11-17T12:00:00"}
  ],
  "places": [{"ref": "12558458-1", "label": "Degraves Street (pedestrian)", "kind": "segment"}],
  "caveats": ["These effects describe how the model arrived at its number, not what makes people walk there. …",
              "Shops, cafés and businesses locate where foot traffic already is, …"],
  "labels": ["explanation", "amenity"],
  "detail": {"explains": "res-4", "segment_id": "12558458-1", "hour": "2026-11-17T12:00:00",
             "families": [{"key": "time", "name": "the hour and day of the week", "amenity": false, "effect_pct": 208.0,
                           "features": [{"feature": "hour_local", "value": 12.0, "contribution": 1.11}]}]}
}
```

(trimmed: the real bundle has an effect for each of the 14 families.) Each family has one `effect:<key>` figure, largest first in `detail.families`, whose `name` is the plain name to show. Show the effect's `text` as it is: effects are relative to `model_average` and multiply, so they don't add up to the prediction.

### Entrances
An entrance is a new walking link from a point the user placed to the nearest walkable path: the nearest node within 10 m, else the nearest path within 30 m, which is split in two (the same rule the pipeline uses for mapped entrances). Farther away it's refused with 422. The user draws one as an annotation (`{"kind": "entrance", "point": [lon, lat], "label": "..."}`), which applies at once; its record has `ref` (the link's segment ID, e.g. `"entrance-5"`), `joins` and a `summary`. Or the agent proposes one at a `point_id`, as a pending change of kind `add_entrance` that the user confirms. The scenario lists them under `entrances`: `[{"ref": "entrance-5", "label": "new arcade entrance", "point": [144.9658, -37.8171]}]`. Deleting the annotation removes the entrance.

The first run after adding an entrance recomputes the network features: 79 s through the API on a busy laptop, about as long as a closure, and 2 s for a repeat. Runs then predict the new link and the two pieces of a split path in place of the path (place kind `new_segment`, IDs like `"entrance-5"`, `"12558458-1.e5a"`, `"12558458-1.e5b"`), with the entrance caveat and label `entrance`. `GET .../bundles/{bundle_id}/geojson` includes their geometry.

### Added paths
An added path is a new walking segment along a line: one the user draws, or a detected path the user picks from `/map/detected_paths`. Each end joins the network the way an entrance does (the nearest node within 10 m, else the nearest path within 30 m, split there); an end with nothing within 30 m stays a dead end. A path that joins nothing at either end, or joins the same point at both ends, is refused with 422; an unknown `candidate_id` is 404. The user adds one as an annotation (`{"kind": "path", "line": [[lon, lat], ...], "label": "..."}` or `{"kind": "path", "candidate_id": "seg-..."}`), which applies at once; its record has `ref` (the path's segment ID, e.g. `"path-4"`), `line` and a `summary`. Or the agent proposes one, as a pending change of kind `add_path` that the user confirms, from a line the user registered with `POST .../lines`. Deleting the annotation removes the path.

Runs predict the path (`"path-4"`) and the open pieces of any segment its ends split (`"<segment>.p4a"`, `"<segment>.p4b"`) as `new_segment` places, with the path caveat and label `path`. With a detected path they also carry the detected-path caveat (the detection isn't validated on the ground) and label `detected_path`.

### `POST /agent/sessions/{session_id}/lines`
A line the user drew, or a detected path the user picked, so the agent can propose it as a path. Nothing is added to the scenario.

```json
{"line": [[-71.0905, 42.3410], [-71.0899, 42.3406]], "label": "lawn short cut"}
```

or `{"candidate_id": "seg-258083e0c2"}`. Returns `line_id` (`"ln-9"` for a drawn line, the candidate's own ID for a detected path), `label`, `kind` (`line` or `detected_path`), `line` and `candidate_id`.

### `GET /agent/sessions/{session_id}/paths`
The scenario's added paths and the pieces of the segments they split, as GeoJSON. Each feature's properties are `segment_id`, `label`, `kind` (`path` or `piece`), `path` (its ref), `path_label` and `candidate_id`.

### `GET /agent/sessions/{session_id}/entrances`
The scenario's new segments as GeoJSON, for drawing the links:

```json
{"type": "FeatureCollection", "features": [
  {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[144.96578, -37.81706], [144.96569, -37.81713]]},
   "properties": {"segment_id": "entrance-5", "label": "new entrance link (new arcade entrance)", "kind": "link",
                  "entrance": "entrance-5", "entrance_label": "new arcade entrance"}},
  {"type": "Feature", "geometry": {"type": "LineString", "coordinates": ["..."]},
   "properties": {"segment_id": "12558458-1.e5a", "label": "Degraves Street (pedestrian), first part, split at new arcade entrance",
                  "kind": "piece", "entrance": "entrance-5", "entrance_label": "new arcade entrance"}}
]}
```

## Rules for the UI

These come from the project's core rules, and the API depends on the UI keeping them:
1. **Nothing the agent proposes applies until the user confirms it.** Only the confirm buttons call `/confirm`. Never confirm automatically, and that includes a pre-selected place.
2. **The user picks an adjustment's strength** from slight, moderate or strong. Don't pre-fill it. Show the adjusted figures only beside the base ones, labelled as the user's statement.
3. **Show every caveat in the bundle with the results,** and keep the wording: planning guidance, not a safety assessment. Don't add wording like "safe", "guaranteed" or "capacity OK".
4. **Show sources.** A default or public-data value is labelled as such, never shown as if the user said it.
5. **Ambiguous places go to the map.** If the user types a place, the agent asks; the dashboard never picks the first search result silently.
6. **Show numbers as `figure.text`,** not recomputed or re-rounded, so they match the narration.
7. **Entrances and paths go where the user puts them.** Send the user's own click (`point` or `point_id`) or drawn line; never place an entrance from a search result without the user confirming the spot on the map. A detected path goes into a scenario only when the user picks it; never add candidates in bulk or by default.
8. **Explanations describe the model.** Show the explanation caveat with them and don't word an effect as a cause ("the shops bring people here").
