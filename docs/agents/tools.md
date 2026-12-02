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
| `get_scenario(scenario_id)` | The event, closed segments, adjustments and pending changes | No |
| `find_places(scenario_id, query)` | Ranked candidates for a place the user mentioned (`resolve_place`). The user confirms one on the map | No |
| `edit_graph(scenario_id, action, segment_ids)` | Proposes closing or reopening segments | Pending until confirmed |
| `set_event_fields(scenario_id, fields)` | Proposes event details from the user's words (`EventExtraction`) | Pending until confirmed |
| `propose_adjustment(scenario_id, adjustment)` | Drafts an adjustment (`AdjustmentExtraction`); the user picks its strength | Pending until confirmed |
| `run_prediction(scenario_id, segment_ids, date, from_hour, to_hour)` | The flow model on the scenario's confirmed closures; returns a bundle | No |
| `compare(before, after)` | Differences between two runs over the same hours; returns a bundle. The UI has the same as `POST /agent/sessions/{id}/compare` | No |
| `run_walkers(scenario_id, segment_ids?)` | The forecast mode's walkers for the confirmed event, per segment and hour, plus the background; returns a bundle. Offered only when `walkers.enabled` is on in `configs/agents.yaml` (off: see below) | No |

Not built yet: `query_graph`, `explain`, and "add an entrance".

## What only the UI does

`Session.new_scenario`, `Session.confirm_segments` (segments the user picked on the map), `Session.confirm` and `Session.reject` (a pending change). None of them is a tool, so the model can't confirm its own proposals or pick a place. A pending change carries a `summary` written by code, which is what the UI shows the user to confirm.

## The results bundle

`run_prediction` and `compare` return a `Bundle`, which is everything a narration may say:
- `figures`: every number, each with its `key` (`total:<segment>`, `peak:<segment>`, `peak_low`, `peak_high`, `change`, `change_pct`), `value`, `unit`, and `text`, the number as the template writes it. Counts are rounded to whole numbers under 20, tens under 1,000 and hundreds above (`bundle.round_count`), and percentages to whole percent with a sign;
- `places`: every place the narration may name, by `label`. Closed segments are listed with kind `closed_segment` and have no figures;
- `caveats`: text the narration must include. The planning caveat (core rule 7) is always there. The closure caveat is added when the scenario has closures, and notes are added when adjustments or the event's own crowd aren't included yet;
- `labels`: kinds of content that need labelled wording, such as `closure`;
- `model`: the model that made the numbers, e.g. `stoa-flow-rich v4`.

The grounding check passes a narration only if every number in it matches a figure's `text` or `value`, every place matches a `label`, and every caveat is present. The template narration is built from the same bundle.

## Runs

`run_prediction` makes predictions exactly as the API does (`src/api/features.py`, then the model). With confirmed closures, the closure engine (`src/scenarios/closures.py`, branch `romit/closure-engine`) first recomputes the network features they change. The closed segments themselves are reported as closed, not predicted. Trips are kept fixed around a closure: each hour, the open segments within 400 m whose features it changed are scaled so the area's total stays at its base total, as a labelled assumption (`configs/agents.yaml`, `closures`; method and numbers in `docs/features/closures.md`). The recomputed tables are cached per edit list, so only the first run with a given set of closures takes about 35 s. `FlowRuntime` (`src/agents/runtime.py`) is the real runtime; the tests use a fake one.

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
