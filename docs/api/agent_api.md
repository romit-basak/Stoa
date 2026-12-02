# Agent and map API (draft for the dashboard)

The endpoints the dashboard needs to run the planning agent and an editable map. They sit in `stoa-api` next to `/predict`. Status (2 December 2026): every endpoint below is built (`src/api/agent_routes.py`, tests in `tests/api/test_agent_routes.py` and `tests/api/test_walkers_route.py`). The walkers endpoint answers 409 while the walker forecast is turned off (see its section). Two parts are stubs for now: `/messages` runs intake only, and a `note` annotation is stored but not yet turned into an adjustment. Both wait for the agent's loop (build plan step 6). Closures need the closure engine (branch `romit/closure-engine`) merged, and the deployed image needs the graph tables it reads (docs/features/closures.md).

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
The site's listed venues, with their capacity and its source where one is known.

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
  "adjustments": [{"statement": "Flinders Lane is always packed after games", "strength": null}],
  "pending_changes": []
}
```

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

## Annotating the map: the user's own edits

### `POST /agent/sessions/{session_id}/annotations`
Edits the user draws themselves. They're the user's own input (source `map`), so they apply at once with no confirm step, and the agent sees them in the scenario.

```json
{"kind": "close", "segment_ids": ["123456-0", "123456-1"]}
```

| `kind` | Body | Draw it as |
|---|---|---|
| `close` / `reopen` | `segment_ids` | Pick segments on the map |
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

### `GET /agent/sessions/{session_id}/bundles/{bundle_id}/geojson`
The same result as segments for a choropleth. Each feature's properties hold `segment_id`, `label`, `kind`, and the figures for that segment by key (`total`, `peak`, `peak_low`, `peak_high`, or `change` and `change_pct`; for a walker forecast `walkers_peak`, `walkers_total`, `background`, `background_low`, `background_high` and `with_event`), as `{"value", "text"}`. A walker forecast's per-hour figures are under `hourly`, by kind: `{"walkers": [{"hour", "value", "text"}, …], "background": [...]}`.

### `POST /agent/sessions/{session_id}/run`
A run straight from the UI, with no LLM: `{"segment_ids": [...], "date": "2026-12-05", "from_hour": 17, "to_hour": 23}`, or `"bbox"` instead of `segment_ids` (at most 200 segments). It returns a bundle, like the agent's `run_prediction`. This is the form fallback: the dashboard must work with the LLM off (llm_agents.md, "Fallbacks").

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

Errors: 409 while the walker forecast is turned off (`walkers.enabled` in `configs/agents.yaml`; off until the tool's own configuration passes the check against past games, forecast.md "Validation"), and 422 with the reason when the event isn't ready: no confirmed event, the venue or a gate not confirmed on the map, the crowd, times or arrival shares missing, a sellout at a venue with no listed capacity, or a car share with no confirmed parking. Show the walkers' caveats with the map as for any bundle; they include that the walkers don't queue or slow down, so the numbers are not a crowd-safety, capacity or crowding assessment.

### `POST /agent/sessions/{session_id}/compare`
`{"before": "<bundle_id>", "after": "<bundle_id>"}`, two runs over the same hours, gives a comparison bundle (`change` and `change_pct` per segment), as the agent's `compare` does. Typically: run, draw a closure, run again, compare. Built.

## Rules for the UI

These come from the project's core rules, and the API depends on the UI keeping them:
1. **Nothing the agent proposes applies until the user confirms it.** Only the confirm buttons call `/confirm`. Never confirm automatically, and that includes a pre-selected place.
2. **The user picks an adjustment's strength** from slight, moderate or strong. Don't pre-fill it.
3. **Show every caveat in the bundle with the results,** and keep the wording: planning guidance, not a safety assessment. Don't add wording like "safe", "guaranteed" or "capacity OK".
4. **Show sources.** A default or public-data value is labelled as such, never shown as if the user said it.
5. **Ambiguous places go to the map.** If the user types a place, the agent asks; the dashboard never picks the first search result silently.
6. **Show numbers as `figure.text`,** not recomputed or re-rounded, so they match the narration.
