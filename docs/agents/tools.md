# Agent tools and the results bundle

Build plan step 5. The tools are the only way the model touches a scenario. The orchestrator (step 6) passes the model's calls through, and the grounding check (step 7) reads what the tools return. Code: `src/agents/tools.py`, `src/agents/scenario.py`, `src/agents/bundle.py`, `src/agents/runtime.py`.

## For the orchestrator

- `tools.declarations()` gives the function declarations for the model, in google-genai's form (`name`, `description`, `parameters_json_schema`). Any schema that contains a `source` field is narrowed to `user_text`, as in intake.
- `tools.call(session, name, args)` runs one call and returns a `ToolResult` (`tool`, `ok`, `data`, `error`). A refused call has `ok=False` and an `error` written for the model: what was wrong and what to do instead. The orchestrator returns it to the model as the function response; it never raises for a bad call.
- `Session` holds the scenarios, the bundles, the IDs the session has seen, the user's text so far, the per-turn budgets and the call log. Call `session.start_turn(text)` with each user message before the model runs: it records the text for evidence checks and resets the budgets (12 tool calls and 3 model runs a turn by default).
- Scenario state stays on the server. Pass the model the `scenario_id`, never the scenario itself.

Every check is in `tools.call`, so the orchestrator doesn't repeat any:
- arguments are validated against the tool's schema, and extractions must quote the user's text;
- every ID in the arguments (scenario, segment, change, bundle) must have come from an earlier tool result or from the UI. Otherwise the call is refused, so the model can't invent a segment;
- the budgets;
- the log, which holds every call with its arguments and outcome.

## The tools

| Tool | Does | Changes the scenario? |
|---|---|---|
| `get_scenario(scenario_id)` | The event, closed segments, entrances, added paths, adjustments and pending changes | No |
| `find_places(scenario_id, query)` | Ranked candidates for a place the user mentioned (`resolve_place`). The user confirms one on the map | No |
| `edit_graph(scenario_id, action, segment_ids, point_id, line_id, candidate_id)` | Proposes closing or reopening segments (`segment_ids`), adding an entrance (`add_entrance`) at a point the user confirmed on the map (`point_id`), or adding a path (`add_path`) along a line the user drew (`line_id`) or a detected path the user picked (`candidate_id`) | Pending until confirmed |
| `set_event_fields(scenario_id, fields)` | Proposes event details from the user's words (`EventExtraction`) | Pending until confirmed |
| `propose_adjustment(scenario_id, adjustment)` | Drafts an adjustment (`AdjustmentExtraction`); the user picks its strength | Pending until confirmed |
| `run_prediction(scenario_id, segment_ids, date, from_hour, to_hour)` | The flow model on the scenario's confirmed closures, with its confirmed adjustments beside the base; returns a bundle | No |
| `compare(before, after)` | Differences between two runs over the same hours; returns a bundle. The UI has the same as `POST /agent/sessions/{id}/compare` | No |
| `query_graph(scenario_id, origin, destination)` | The walking route between two places the session knows, under the scenario's confirmed edits: length, walking time, the streets it uses, whether they're connected, and the route without the edits with the detour or shortcut. Returns a `route` bundle. The UI has `POST /agent/sessions/{id}/route` | No |
| `explain(bundle_id, segment_id, hour)` | Why the model predicted what it did for one segment and hour of a run: the effect of each feature family. Returns an `explanation` bundle. The UI has `POST /agent/sessions/{id}/explain` | No |
| `run_walkers(scenario_id, segment_ids?)` | The forecast mode's walkers for the confirmed event, per segment and hour, plus the background; returns a bundle. Offered only when `walkers.enabled` is on in `configs/agents.yaml` (off: see below) | No |

A route's ends (`origin`, `destination`) are IDs the session already knows: a segment ID, a `place_id` from `find_places` or from a place the user confirmed, or a `point_id` the user placed on the map (`Session.confirm_point`, `POST /agent/sessions/{id}/points`). An entrance takes only a `point_id` or a place the user confirmed, never a `find_places` candidate, so the model can't place one (core rule 4).

### Routes

`query_graph` routes on the stored walking graph (`data/interim/osm/<site>/graph/edges.parquet`) with the scenario's confirmed closures and entrances applied, shortest by distance (scipy's Dijkstra; the graph for an edit list is built once and cached). A route to or from a segment uses the segment's nearer end. A point joins at the nearest node in the network's main connected part, or on an added entrance, within `routes.max_snap_m` (150 m, `configs/agents.yaml`); farther away the call is refused. Walking time uses the forecast mode's speed, 1.3 m/s (`configs/simulation.yaml`, `forecast.speed_mps`), so the two can't drift apart. When the scenario has edits, the route without them is returned too, with the difference as a detour (longer) or shortcut (shorter). If the places aren't connected under the scenario, there are no route figures, and a caveat says so, which the narration must then include.

### Explanations

`explain` rebuilds the run's feature rows for that segment and hour (the run's edit list is kept with the run in `Session.run_edits`; the recomputed tables are cached per edit list, so this takes about a second) and asks LightGBM for its own Tree SHAP contributions (`pred_contrib=True`, no `shap` package). The mean model is Poisson with a log link, so the contributions are on the log scale and add up with the bias to log(prediction). A family's contribution c, the sum over its features, multiplies the model's average prediction exp(bias) by exp(c); that's what "raised the prediction about 30%" means. The families' factors multiply to the prediction. Families and their plain names are in `configs/agents.yaml` (`explain.families`), and every feature of both model variants has one (`tests/agents/test_explain.py`). The explanation is of the model's own prediction for the hour. A run with closures or entrances scales the segments near them to keep trips fixed, and the bundle says the explanation comes before that scaling.

### Added paths

`edit_graph` with `add_path` takes exactly one of `line_id` (a line the user drew, `Session.confirm_line`, `POST /agent/sessions/{id}/lines`) or `candidate_id` (a detected path from `GET /map/detected_paths` that the user picked, registered the same way). Both IDs come from the UI, so the model can't draw a path or pick a candidate itself (core rule 4). The change's summary says how long the path is and where each end joins, e.g. "Add a path along detected path seg-258083e0c2 (found in aerial imagery, not checked on the ground), about 70 m long, from unnamed footway 945442392-0, splitting it, to Hemenway Street (secondary)". An end with no walkable path within 30 m is "a dead end"; a path that joins nothing is refused and the model is told to ask the user to redraw it. The user confirms it like a closure, or adds one directly (annotation kind `path`). A run with a path predicts the path and the pieces of the segments it split, labels them `new_segment` ("new path (lawn short cut)"), keeps trips fixed around it, and adds the path caveat and label `path`. A detected path also adds the detected-path caveat ("a model candidate from aerial imagery that a planner confirmed. The detection is not validated on the ground, and the flow model never saw detected paths in training") and label `detected_path`. The engine is in `src/scenarios/closures.py` (docs/features/closures.md, "Adding a path").

### Entrances

`edit_graph` with `add_entrance` makes a pending change whose summary says where the entrance joins the network, e.g. "Add an entrance at Station gate (the point placed on the map), joined to Degraves Street (footway) by a new path of about 10 m, splitting that path in two". The user confirms it like a closure, or draws one directly (annotation kind `entrance`). The engine is in `src/scenarios/closures.py` (see docs/features/closures.md, "Adding an entrance"). A run with an entrance predicts the new link and the pieces of a split path instead of the path itself, labels them `new_segment`, and keeps trips fixed around the entrance as it does around a closure. A comparison only covers segments in both runs, so a split path's pieces and the new link appear only in the run with the entrance.

## What only the UI does

`Session.new_scenario`, `Session.confirm_segments` (segments the user picked on the map), `Session.confirm_point` and `Session.confirm_line` (a point or line the user placed, or a detected path they picked), `Session.confirm` and `Session.reject` (a pending change). None of them is a tool, so the model can't confirm its own proposals or pick a place. A pending change carries a `summary` written by code, which is what the UI shows the user to confirm.

## The results bundle

`run_prediction`, `compare`, `query_graph`, `explain` and `run_walkers` return a `Bundle` (`kind` is `prediction`, `comparison`, `route`, `explanation` or `forecast`; the forecast's keys are under "run_walkers" below), which is everything a narration may say:
- `figures`: every number, each with its `key`, `value`, `unit` (`people per hour`, `people`, `percent`, `metres` or `minutes`), and `text`, the number as the template writes it. Counts are rounded to whole numbers under 20, tens under 1,000 and hundreds above (`bundle.round_count`), and percentages to whole percent with a sign. The keys:

| Bundle | Key | Unit | Text |
|---|---|---|---|
| prediction | `total:<segment>`, `peak:<segment>`, `peak_low:<segment>`, `peak_high:<segment>` | people, people per hour | `1,200` |
| prediction, with adjustments | `adjusted_total:<segment>`, `adjusted_peak:<segment>`, `adjusted_peak_low:<segment>`, `adjusted_peak_high:<segment>` (beside the base figures, only for segments an adjustment changed) | people, people per hour | `1,200` |
| prediction, with adjustments | `adjustment_effect:<n>` (the n-th applied adjustment's multiplier as a change) | percent | `+32%` |
| comparison | `change:<segment>`, `change_pct:<segment>` | people, percent | `150`, `+50%` |
| route | `route_m`, `walk_min` (under the scenario) | metres, minutes | `450 m`, `1.4 km`; `6 min`, `under a minute` |
| route | `route_m:unedited`, `walk_min:unedited` (without the scenario's edits; only when it has some) | metres, minutes | as above |
| route | `detour_m`, `detour_min`, or `shortcut_m`, `shortcut_min` (the difference, when at least 1 m) | metres, minutes | as above |
| explanation | `prediction:<segment>` (the model's own number for the hour), `model_average` (its average prediction, exp(bias)) | people per hour | `840` |
| explanation | `effect:<family>`, e.g. `effect:network` | percent (the change the family makes) | a phrase: `raised the prediction about 30%`, `lowered the prediction about 15%`, `multiplied the prediction by about 2.5`, `barely changed the prediction (under 1%)` |

  Distances are rounded to whole metres under 10, fives under 100, tens under 1,000, and then to 0.1 km (`bundle.distance_text`); minutes to whole minutes (`bundle.minutes_text`); effects to whole percent under 10% and fives above, or a factor once it doubles (`bundle.effect_text`). An effect's `text` is a phrase, and the number in it is what the narration quotes.
- `places`: every place the narration may name, by `label`. Kinds: `segment`; `closed_segment` (closed, no figures); `new_segment` (an entrance's link, an added path, or a piece of a segment either one split, e.g. "new entrance link (Station gate)", "new path (lawn short cut)"); `street` (a named street a route uses, by name only, e.g. "Degraves Street"); `place` (a route's end: a confirmed or found place, or a map point);
- `caveats`: text the narration must include. The planning caveat (core rule 7) is always there. The closure caveat is added when the scenario has closures, one caveat per applied adjustment (its statement, strength and percentage), a note for each adjustment that isn't applied and why, and a note when the event's own crowd isn't included yet;
- `labels`: kinds of content that need labelled wording: `closure`, `entrance`, `path`, `detected_path`, `adjustment`, `route`, `explanation`, `amenity`, `forecast`;
- `model`: the model that made the numbers, e.g. `stoa-flow-rich v4`, or `walking network (OpenStreetMap)` for a route;
- `detail`: structured content with nothing to narrate: a route's segment IDs (with and without the edits), its streets in order and how far each end was snapped; an explanation's families with their top features.

The caveats each kind adds: an entrance adds the entrance caveat (a new link with recomputed features, no destination of its own, trips kept fixed). An added path adds the path caveat (a new segment joined at its ends, surroundings copied from the path its nearer end joins, no width, trips kept fixed), and a detected path the detected-path caveat as well. A route has the route caveat (shortest by distance, the walking speed, no waiting at crossings), plus one saying the places aren't connected when they aren't. An explanation has the explanation caveat (effects describe the model, not causes; relative to the model's average; they multiply). It adds the amenity caveat when a shop, café or business family moves the prediction by 1% or more (CLAUDE.md, "Destinations and amenities"), and a note when the run was scaled to keep trips fixed.

The grounding check passes a narration only if every number in it matches a figure's `text` or `value`, every place matches a `label`, and every caveat is present. The template narration is built from the same bundle.

## Runs

`run_prediction` makes predictions exactly as the API does (`src/api/features.py`, then the model). With confirmed closures, the closure engine (`src/scenarios/closures.py`, branch `romit/closure-engine`) first recomputes the network features they change. The closed segments themselves are reported as closed, not predicted. Trips are kept fixed around a closure: each hour, the open segments within 400 m whose features it changed are scaled so the area's total stays at its base total, as a labelled assumption (`configs/agents.yaml`, `closures`; method and numbers in `docs/features/closures.md`). The recomputed tables are cached per edit list, so only the first run with a given set of closures takes about 35 s. `FlowRuntime` (`src/agents/runtime.py`) is the real runtime; the tests use a fake one.

### Adjustments in a run

Confirmed adjustments are applied after the closures (method and numbers in [adjustments.md](adjustments.md)). `run_prediction` passes the ones that are ready (strength picked, every place confirmed as segments) to `Runtime.predict` with the scenario's event; the protocol's `adjustments` and `event` arguments are passed only when there is something to apply. `FlowRuntime.predict` makes the base predictions, then `src/agents/adjust.py` multiplies the prediction and its interval on each adjustment's segments, in the hours its conditions hold, by the table's multiplier for its direction and strength (`configs/agents.yaml`, `adjustments.effects`). The base figures stay the model's own (core rule 11), and the bundle adds per changed segment:

| Key | Unit | What |
|---|---|---|
| `adjusted_total:<segment>` | people | The adjusted sum over the run's hours |
| `adjusted_peak:<segment>` | people per hour | The adjusted series' peak, with its own `hour` |
| `adjusted_peak_low`, `adjusted_peak_high` | people per hour | The adjusted interval at that hour |
| `adjustment_effect:<n>` | percent | The multiplier of the scenario's n-th adjustment (from 1), e.g. `+32%` |

A bundle with applied adjustments has the label `adjustment` and a caveat per adjustment naming its statement, its strength and the percentage. An adjustment that isn't ready, or that touches none of the run's segments and hours, gets a caveat saying so instead. Without a derived effect table nothing is applied and the caveat says the sizes haven't been derived yet. `get_scenario` lists each adjustment with `not_applied`: why it can't be applied yet, or null. `compare` still compares the base totals.

## run_walkers

`run_walkers` runs the forecast mode (`src/simulation/forecast.py`, [forecast.md](../simulation/forecast.md)) on the scenario's confirmed event and returns a bundle of kind `forecast`. Code: `src/agents/forecast_walkers.py`, `FlowRuntime.forecast_walkers` and `FlowRuntime.background` in `src/agents/runtime.py`, tests in `tests/agents/test_run_walkers.py`.

- **Inputs.** Only the scenario's confirmed event spec. The call is refused, with a reason the model can act on, when there's no confirmed event, when the venue or a gate isn't confirmed on the map, when the crowd, times or arrival shares are missing, or when the shares don't add up to 100%. A sellout becomes the venue's listed capacity through `crowd_size` (`src/agents/venues.py`); when there's none, the refusal says to ask for a number. A car share with no confirmed parking is refused too.
- **Closures.** The walkers are routed around the scenario's confirmed closures: the closed segments are taken out of the routing graph before the routes are drawn. The background on the reported segments comes from the closure engine, as in `run_prediction`. Pending closures don't count.
- **Segments.** The ones named in the call (known IDs only), or else the `walkers.report_segments` open segments (10) with the most walkers in their busiest hour.
- **Figures.** Per segment: `walkers_peak` (event walkers in the busiest hour), `walkers_total` (over all hours), and at that hour `background`, `background_low`, `background_high` (the flow model with the event flags off) and `with_event` (walkers plus background). Per segment and hour: `walkers@<hour>` and `background@<hour>`. For the event: `crowd`, `share:<mode>`, and `access_share:<station or stop>` for each transit, parking and drop-off access point. Every `text` is the template's rounding.
- **Places.** The reported segments, the closed ones, and the stations, stops, parking and drop-off points (`access:<name>`), so the narration may name them. The walking ring's nodes aren't listed.
- **Caveats.** Always: the planning caveat; simulated walkers, one plausible set of movements, no queueing or crowding, so not a crowd-safety, capacity or crowding assessment, and outdoor approaches only (core rule 7); every forecast assumption (stations and stops used, where walkers start, route choice, speed, arrival and departure curves); and how the background is made. While `walkers.validated` is off, also that the walker forecast as run here hasn't been checked against past games and the numbers are rough guidance. A sellout adds the capacity's source; closures add the closure caveats; adjustments add the not-applied note.
- **Labels.** `forecast`, plus `closure` with closures.
- **Budget.** It counts as a model run, like `run_prediction`. The first run on a site loads the routing graph and transit layer (tens of seconds); later runs reuse them.

**The flag.** `walkers.enabled` in `configs/agents.yaml` decides whether `declarations()` offers the tool and whether `POST /agent/sessions/{id}/walkers` runs. It is off. The forecast mode passed its check on Marvel Stadium AFL games narrowly (forecast.md, "Validation"), but with settings the tool doesn't use yet: measured train stations, busy-street routing and a fitted tram share. While it's off, a call to `run_walkers` is refused, and `run_prediction` keeps its caveat that the event's own crowd isn't included. `walkers.validated` stays off until the tool's own configuration passes, and until then every walker bundle says the numbers are rough guidance.
