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
| `run_prediction(scenario_id, segment_ids, date, from_hour, to_hour)` | The flow model on the scenario's confirmed closures, with its confirmed adjustments beside the base; returns a bundle | No |
| `compare(before, after)` | Differences between two runs over the same hours; returns a bundle. The UI has the same as `POST /agent/sessions/{id}/compare` | No |

Not built yet: `run_walkers` (the forecast mode is still failing validation), `query_graph`, `explain`, and "add an entrance".

## What only the UI does

`Session.new_scenario`, `Session.confirm_segments` (segments the user picked on the map), `Session.confirm` and `Session.reject` (a pending change). None of them is a tool, so the model can't confirm its own proposals or pick a place. A pending change carries a `summary` written by code, which is what the UI shows the user to confirm.

## The results bundle

`run_prediction` and `compare` return a `Bundle`, which is everything a narration may say:
- `figures`: every number, each with its `key` (`total:<segment>`, `peak:<segment>`, `peak_low`, `peak_high`, `change`, `change_pct`, and with adjustments `adjusted_total`, `adjusted_peak`, `adjusted_peak_low`, `adjusted_peak_high` and `adjustment_effect:<n>`), `value`, `unit`, and `text`, the number as the template writes it. Counts are rounded to whole numbers under 20, tens under 1,000 and hundreds above (`bundle.round_count`), and percentages to whole percent with a sign;
- `places`: every place the narration may name, by `label`. Closed segments are listed with kind `closed_segment` and have no figures;
- `caveats`: text the narration must include. The planning caveat (core rule 7) is always there. The closure caveat is added when the scenario has closures, one caveat per applied adjustment (its statement, strength and percentage), a note for each adjustment that isn't applied and why, and a note when the event's own crowd isn't included yet;
- `labels`: kinds of content that need labelled wording, such as `closure` and `adjustment`;
- `model`: the model that made the numbers, e.g. `stoa-flow-rich v4`.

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

