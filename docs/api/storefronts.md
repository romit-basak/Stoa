# POST /storefronts/compare

Compares up to 10 candidate storefronts for one day or one week: each one's predicted pass-by and its exposure, side by side and ranked. It is the store-siting view's backend (`docs/PROJECT_CONTEXT.md` 6.6). The method is in [docs/viewshed/storefront_exposure.md](../viewshed/storefront_exposure.md), and a worked example in [docs/case_studies/melbourne_store_siting.md](../case_studies/melbourne_store_siting.md).

Exposure is **visible impressions, not predicted customers**. Every response carries the caveats, and UI text must show them next to the numbers: pass-by is not walk-in, a store changes the traffic around it, and visibility isn't updated for scenario edits. Never label either number "customers", "visits" or "sales".

## Request

```bash
curl -s localhost:8000/storefronts/compare -H 'content-type: application/json' -d '{
  "candidates": [
    {"lon": 144.965137, "lat": -37.813539, "label": "Bourke St Mall, north side"},
    {"lon": 144.9600036, "lat": -37.8113222, "label": "Guildford Lane, south side"},
    {"lon": 144.99, "lat": -37.80, "label": "outside the area"}
  ],
  "date": "2026-11-10"
}'
```

| Field | | |
|---|---|---|
| `candidates` | 1 to 10 of `{lon, lat, label?}` | A click on or near a building face. Each snaps to the nearest face point within 30 m |
| `date` or `week_start` | exactly one | `date`: 24 hours of that day; `week_start`: 168 hours from that date. Local clock |
| `variant` | `rich` (default) or `portable` | The flow model variant for pass-by |
| `directional` | `true` (default) | `false` counts a face whichever way the walker is heading |

Hours the forecast covers use the forecast; earlier hours use the weather archive. A request beyond both is 422, and a site without visibility links is 503. `GET /storefronts` says whether a site serves store siting without running a comparison: its `site`, visibility `area` and `max_candidates`, or 503.

## Response

One entry per candidate, in request order (abridged to two hours; this is a real response from `stoa-flow-rich v4`):

```json
{
  "site": "melbourne", "area": "melbourne_cbd",
  "period": {"start": "2026-11-10T00:00", "end": "2026-11-10T23:00", "hours": 24},
  "variant": "rich", "directional": true, "model_version": "stoa-flow-rich v4",
  "candidates": [
    {
      "index": 0, "label": "Bourke St Mall, north side", "input": [144.965137, -37.813539],
      "snapped": {"face_point_id": 21362, "lon": 144.9651367, "lat": -37.8135389, "snap_m": 0.0,
                  "faces": "south", "frontage_face_points": 3, "building_height_m": 19.3},
      "fronting_segment": {"segment_id": "area-125110412-6696274733-7913341862",
                           "label": "Bourke Street Mall (pedestrian)", "distance_m": 0.2, "has_sensor": true},
      "passby": {
        "hourly": [{"hour": "2026-11-10T12:00", "predicted": 2504.1, "lower": 882.7, "upper": 9832.8}, "..."],
        "total": {"predicted": 22699.0, "lower": 7943.5, "upper": 91849.1}
      },
      "exposure": {
        "hourly": [{"hour": "2026-11-10T12:00", "exposure": 6202.5, "lower": 2677.9, "upper": 28199.2}, "..."],
        "total": {"exposure": 59983.5, "lower": 26640.4, "upper": 282924.5},
        "seen_from_segments": 58, "segments_with_measured_split": 3
      },
      "rank_exposure": 1, "rank_passby": 1
    },
    {"index": 2, "label": "outside the area", "input": [144.99, -37.8],
     "error": "no building face within 30 m in the area this site's visibility links cover (melbourne_cbd)"}
  ],
  "ranking_by_exposure": [0, 1],
  "settings": {"half_distance_m": 25, "cone_deg": 60, "default_split": 0.5, "cutoff_m": 80,
               "face_height_m": 3.0, "eye_height_m": 1.6, "frontage_radius_m": 6},
  "sources": {"passby": "...", "exposure": "...", "direction_split": "...", "visibility": "site build 2026-12-02..."},
  "caveats": ["Exposure is visible impressions, not predicted customers: ...", "Pass-by is not walk-in: ...",
              "A store changes the traffic around it ...", "Visibility comes from the site build ..."],
  "note": "Planning guidance: visible impressions and predicted passers-by, not predicted customers or sales."
}
```

| Field | Meaning |
|---|---|
| `snapped` | The face point the click snapped to, which way the storefront faces, how many face points make it up (those within 6 m facing the same way) and the height of its building |
| `fronting_segment` | The segment the storefront faces (the face point's nearest walkable segment), and whether a count sensor sits on it |
| `passby` | Predicted pedestrians per hour on the fronting segment, with the model's 80% range, and the period's total |
| `exposure` | Visible impressions per hour with a range, and the total. `seen_from_segments` is how many segments see the storefront; `segments_with_measured_split` how many of them use a measured direction split |
| `rank_exposure`, `rank_passby` | The candidate's place among those that snapped, by total exposure and by total pass-by |
| `error` | Present instead of the numbers when the click is more than 30 m from any face point in the served area |

A candidate that doesn't snap doesn't fail the request: the others are still compared. The two rankings can differ: exposure also counts walkers on nearby streets who can see the storefront, as well as those passing its door.

## Using it in the app

- Show pass-by and exposure as separate curves on separate axes (they are different quantities), weekday and weekend apart for a week.
- Show the range, not only the central value. The totals' ranges are wide (often 3 to 5 times the central value at the top), because they add up every segment's 80% interval.
- Put the caveats on the same screen as the numbers, worded as the API gives them.
- Pass-by and exposure follow scenario edits only through pass-by: a closure changes them, and a new building doesn't change visibility until the site build reruns.

## Serving notes (for deployment)

The endpoint reads three files the site build writes, outside DVC for now:

```
data/viewshed/melbourne_cbd/face_points.parquet        2.4 MB
data/viewshed/melbourne_cbd/visibility_links.parquet   13 MB
data/viewshed/melbourne_cbd/links_meta.json
data/viewshed/melbourne/direction_splits.parquet        (optional; without it every split is 0.5)
```

The serving image has to carry them for the endpoint to answer; without them it returns 503 and the other endpoints are unaffected. The simplest route is to add them to the optional files in `src/serving/publish.py` `table_paths` once they're built on the VM (`python -m src.viewshed.links --area melbourne_cbd` with the `viewshed` extra, then `python -m src.viewshed.splits`). The API image doesn't need torch: only the site build casts rays. Segment names come from the graph's `edges.parquet` when it is present and fall back to segment IDs otherwise.
