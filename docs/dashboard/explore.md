# Explore page

`/explore` on the dashboard server is a map page for trying Stoa on a site: pick a prebuilt city, look a place up, or draw a box of at most 1 km²; add local knowledge; run an ordinary day or an event; watch the result. It sits beside the existing dashboard and doesn't touch `src/dashboard/template.html`. It's built to [explore_api.md](../api/explore_api.md) and keeps the "Rules for the UI" in [agent_api.md](../api/agent_api.md).

Files:
- `src/dashboard/explore.html`, `explore.js` and `explore.css`: the page, with no build step. Leaflet 1.9.4 (unpkg) and Leaflet.draw 1.0.4 (cdnjs, MIT) load from CDNs at pinned versions with subresource integrity hashes.
- `src/dashboard/serve.py`: serves the page at `/explore` from the package folder, and `/api-config.json` with the API addresses.
- `src/dashboard/record_replay.py`: records API responses for replay mode.

## Run it locally

```bash
STOA_EXPLORE_CONFIG='{"sites": {"melbourne": {"url": "https://stoa-api-v7azbc7y7a-ue.a.run.app", "label": "Melbourne"}}}' \
  PYTHONPATH=$PWD .venv/bin/python -m src.dashboard.serve --port 8501
```

Then open http://127.0.0.1:8501/explore. The API's CORS list already allows `http://127.0.0.1:8501` and `http://localhost:8501`; any other origin has to be added to `STOA_CORS_ORIGINS` on each API.

`STOA_EXPLORE_CONFIG` is a JSON object with `sites` (key to `url` and `label`), `sandbox_url` and `replay_url`, as in the contract. A site or sandbox that's missing isn't offered. `--api-url` or `STOA_API_URL` still sets `api_url` for the existing dashboard; with no `sites`, the page offers that one API as "Configured API". On Cloud Run, pass the JSON with `--env-vars-file` (or gcloud's `^@^` delimiter), since it holds commas.

The dashboard image (`ops/gcp/dashboard.Dockerfile`) copies the three page files in, and `python -m src.dashboard.build` also copies them into its output folder.

## What it does

- **Site.** Buttons for the prebuilt sites. The search box asks Nominatim on submit only, at most once a second (its usage policy doesn't allow search-as-you-type), lists up to five results for the user to choose from, flies there, and offers the prebuilt site whose `/site` bbox holds the place, or "Draw an area here". The draw tool shows the box's area while dragging (spherical, labelled as measured on the page) and refuses anything over 1 km² before sending. A build is polled every 2 s and shows each stage with its seconds, the elapsed time and, when ready, the segment count.
- **Caveats.** If `/site` says `validated: false`, a banner that can't be closed shows `caveats[0]`. If `/site` is missing, the banner says the page can't tell whether results are validated. Every caveat of every result is listed under Results, and the event and microsimulation views carry the planning-guidance line.
- **Local knowledge.** The statement goes to `/knowledge`. Each place is confirmed on the map (a candidate's segments are loaded into the picker, and the user adds or removes segments and presses Done), then the user picks slight, moderate or strong, with nothing pre-set, before Confirm is enabled. On 503 the page shows the form fallback.
- **Day or event.** An ordinary day runs every hour of a date (`from_hour` 0, `to_hour` 24) for the segments in view, a box the user draws, or the whole site. An event takes the guest count, date, times, optional arrival shares (in percent; all empty means the API's labelled defaults), a venue (a click, or a listed or detected venue, shown as a suggestion), and entry and exit pins. The scenario the API returns is shown field by field with its source.
- **Results.** A run is drawn as an hourly choropleth with a slider, play and speed. An event's walkers are dots on a canvas moving along each route at `speed_mps`, started from each 5-minute block's `starts`, with the legend "each dot = N expected walkers". "Simulate this chokepoint" sends a click to `/chokepoint` with the busiest 5, 10 or 15 minutes (5 by default, since 15 can take about 3 minutes at a busy spot) and plays the agent tracks. "Close a segment" then "Run again and compare" posts `/compare` and draws the change.

Numbers on the page are the API's figure `text`. Per-hour values in `/animation` have no `text`, so the page uses them only for colour and width and shows the bundle's figures on hover.

## When a route is missing

A route that doesn't exist on a site (404 "Not Found", 405) shows "This part isn't available on this site yet." A refusal with a reason (409, 422, 413, a 503 with a message) shows the API's sentence. Nothing is filled in: a run without `/animation` falls back to the bundle's `/geojson` peak hour, labelled as such, and no mock data exists anywhere in the page.

## Replay mode

`/explore?replay=<name>` reads every response from `{replay_url}<name>/` (or `/replays/<name>/` on the dashboard server when `replay_url` isn't set) and makes no API calls; map tiles and Nominatim still come from the network. A `manifest.json` in the folder names the site, so the page opens it at once.

Record one with a YAML script of steps (examples in `configs/replays/`):

```bash
STOA_EXPLORE_CONFIG='...' PYTHONPATH=$PWD .venv/bin/python -m src.dashboard.record_replay \
  --name melbourne_day --script configs/replays/melbourne_day.yaml \
  [--out data/dashboard/replays] [--gcs gs://stoa-dvc-data/dashboard/replays]
```

Responses are saved as compact JSON. The manifest lists every file, so the page reuses the last response for a repeat that wasn't recorded instead of asking for a missing file. File names follow the contract (method, then the path with `/` as `_`; session, bundle and drawn-site ids as `X`, `B` and `S`; the query string dropped). A second call to the same name is saved as `<name>.2.json`, a third as `.3.json`; the page asks for the same numbers and falls back to the last file it read. Error responses are saved as `{"__status": 404, "detail": ...}`, so a replay shows the same messages the live page did.

### Demo replays

Recorded on 5 and 6 December 2026 (UTC) and uploaded to `gs://stoa-dvc-data/dashboard/replays/<name>/`, which the dashboard syncs to `/replays/` at startup (or on `/_refresh`):

| Name | Script | What it holds |
|---|---|---|
| `melbourne-marvel` | `configs/replays/melbourne_marvel.yaml` | Live Melbourne: an AFL game at Marvel Stadium (30,000, 19:25, three map-placed gates), walkers and their animation |
| `boston-fenway` | `configs/replays/boston_fenway.yaml` | Live Boston: a Red Sox-sized game at Fenway Park (37,000, 19:10, gates A, C and D), walkers and their animation |
| `fenway-box` | `configs/replays/fenway_box.yaml` | A sandbox box around Fenway Park: the same game with the detected venue and gates C and E, walkers, and the chokepoint at Gate C |
| `manhattan-day` | `configs/replays/manhattan_day.yaml` | Live Manhattan: an ordinary day around Times Square |
| `box-shibuya` | `configs/replays/box_shibuya.yaml` | A sandbox box at Shibuya: the build, then an ordinary day over the whole box |
| `redsox-2026-09-22` | `configs/replays/redsox_2026_09_22.yaml` | Live Boston: Guardians at Red Sox on 22 Sep 2026 (37,416, the six OSM gates, survey arrival shares), walkers, and the 15-minute chokepoint at Kenmore station. The case study is [redsox_2026_09_22.md](../case_studies/redsox_2026_09_22.md) |
| `melbourne-store-siting` | `configs/replays/melbourne_store_siting.yaml` | Live Melbourne: five shopfronts (three on Lygon St at held-out sensors, two in the CBD) compared for the week from 30 Nov 2026. The case study is [melbourne_store_siting_live.md](../case_studies/melbourne_store_siting_live.md) |
| `boston-marathon-2026` | `configs/replays/boston_marathon_2026.yaml` | Live Boston: the Boston Marathon finish on 20 Apr 2026 (23,000 spectators, 29,033 finishers, the closed course, Copley closed), walkers and people leaving by each station. The case study is [boston_marathon_2026.md](../case_studies/boston_marathon_2026.md) |

`fenway-box` was recorded before the live sites had the microsimulation service, so its chokepoint is on the box's forecast. `redsox-2026-09-22`, recorded on 6 December 2026 UTC, has one on the live Boston forecast. To play one, pick the site's controls as when live (venue, pins, then Send walkers); every response comes from the folder.

## Past events

The Event tab offers past events from `src/dashboard/explore_presets.json` for the site in use (Boston has Guardians at Red Sox, 22 September 2026, the case study in [redsox_2026_09_22.md](../case_studies/redsox_2026_09_22.md)). "Fill in" only types the values in. It looks the venue and its gates up by `place_id` and label in the site's live `/map/venues`, and says which it couldn't find. The presenter still checks the form, sends the event and runs the walkers, so everything is computed live. A preset's note gives its sources and assumptions. To add one, append to `presets` with the site key, the form values, the venue's `place_id` and the gate labels.

A preset of kind `fair` (Fall Fest at Northeastern on Boston) opens a short panel in place of the event form: attendees, the share living on campus and the chance a passer-by stops at each stall, all prefilled with labelled assumptions, and "Run fair walkers", which posts `/fair` (explore_api.md, "Campus fairs"). The map then shows each zone's table paths in the colour of its most common club category (Okabe-Ito colours, with a text label giving its name, stall count and category), its stalls as small circles spread evenly along its paths, and one dot per person: people at the stalls in purple (as many as that 5 minutes holds), walkers in orange, and a passer-by who stops at a stall standing still in purple for the length of the stop. Under the dots, the paths are shaded by people per 5 minutes. The results list the zones by how many people walked along their tables without picking them, and how many of those stopped at a stall.

A fair preset lists the inputs it shows (`inputs`: `crowd`, `on_campus`, `stop`), with its own `crowd_label`, `hint` and `run_label`. Boston's "Boston Marathon finish, Mon 20 Apr 2026" shows only the spectator count. The map then draws the closed course as a dashed line with the finish, spectators as purple dots along the course, runners and spectators walking to the stations, and a table of people leaving by each station with its busiest half hour ([boston_marathon_2026.md](../case_studies/boston_marathon_2026.md)).

## Store siting

On a site whose API serves `POST /storefronts/compare` (Melbourne), a Store siting section appears; the page checks `GET /storefronts`, which answers 503 on a site without visibility tables. Place up to five shopfronts on the map (or fill in the past comparison from `explore_presets.json`, kind `storefront`), pick one day or a week, and Compare. The results list each shopfront's predicted people walking past (with the 80% range) and impressions, both ranks, and draw an hourly line chart: one line per shopfront in Okabe-Ito colours, one axis, a legend, and a readout of every line's figure for the hour under the pointer. The caveats say that neither number is customers (CLAUDE.md rule 8) and that a shop changes the traffic around it. The live case study is [melbourne_store_siting_live.md](../case_studies/melbourne_store_siting_live.md).

## Tests

`tests/dashboard/test_serve.py` covers `/api-config.json` and the page routes; `tests/dashboard/test_record_replay.py` covers the recorder with a fake API and checks that the page's `replayName` matches the recorder's (with node installed).
