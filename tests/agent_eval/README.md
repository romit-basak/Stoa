# Intake evaluation set

`cases.jsonl` holds the intake agent's evaluation cases for Melbourne, one JSON object per line. `src/agents/eval_intake.py` scores them. How the set was built and the latest results are in [docs/agents/eval_set_plan.md](../../docs/agents/eval_set_plan.md).

## Files

| File | What it is |
|---|---|
| `cases.jsonl` | Every case. Written by `python -m src.agents.eval_cases`; don't edit it by hand |
| `hard_cases.jsonl` | The hand-written hard cases. Edit these here; the build copies them into `cases.jsonl` |

Rebuilding needs the Melbourne gazetteer (`data/processed/features/melbourne/gazetteer.parquet`) and the AFL attendance CSV (`data/raw/events/afl_attendance.csv`). The build is deterministic, so an unchanged rebuild gives the same file.

## A case

```json
{"id": "afl-002", "site": "melbourne", "source": "afl", "split": "dev",
 "text": "Can you set up the AFL match at the MCG this Friday. Crowd should be around 83,000. ...",
 "expected": {"kind": "afl", "venue": "the MCG", "date": {"day": "weekday", "weekday": "friday"},
              "gates_open": {"minutes": 60, "direction": "before", "anchor": "start"},
              "start": "19:40", "end": null, "expected_crowd": 83000, "arrival_modes": null},
 "evidence": {"kind": "AFL", "venue": "the MCG", "start": "It starts at 7:40 pm", "...": "..."},
 "expected_places": [{"field": "venue", "mention": "the MCG", "expect": "place",
                      "place_ids": ["venue/mcg"], "anchor_place": null,
                      "gold": {"mention": "the MCG", "kind": "venue"}}],
 "expected_questions": ["arrival_modes", "gates"]}
```

- `source`: `afl` (real games from AFL Tables), `events_yaml` (`configs/events.yaml`), `gazetteer` (places picked by code) or `hard` (hand-written).
- `split`: `dev` or `test` for generated cases (by a hash of the id, about 30% dev), `hard` for the hand-written ones. Tune prompts on `dev` only.
- `expected`: the value of each field the case scores, in the event spec's JSON form. Times are `HH:MM` or `{minutes, direction, anchor}`, dates are ISO or `{day, weekday}`, and a crowd is a number or `"sellout"`. `null` means the model must leave the field empty. Place fields hold the user's words for each place: `venue` is one mention, and list fields such as `gates` and `closures` list one mention per place. `{"any_of": [...]}` accepts any of several answers; the hard cases use it where more than one reading is fair.
- `evidence`: the span of the text behind each value. Only the gold answer (`--offline`) uses it.
- `expected_places`: what `resolve_place` should do with each place. `place`: one of `place_ids` is the clear winner. `ambiguous`: no clear winner, so the agent asks. `none`: the place isn't on this site, so nothing may be pre-selected. `gold` is the query a perfect model would send; `anchor_place` is the place the user has already confirmed (usually the venue).
- `expected_questions`: the fields the agent should ask about. They follow the agent's rule (`configs/agents.yaml`, `event_spec.required`), with one addition: arrival shares that don't add up to the whole are asked about, never filled in.

## Running

```sh
PYTHONPATH=$PWD .venv/bin/python -m src.agents.eval_intake --offline      # gold answers, no model
PYTHONPATH=$PWD .venv/bin/python -m src.agents.eval_intake --cache-only   # replay cached answers
PYTHONPATH=$PWD .venv/bin/python -m src.agents.eval_intake                # the configured model
```

A live run needs Application Default Credentials for the Vertex AI project in `configs/agents.yaml`. Answers are cached in `data/agent_eval/cache/`, and each real call is logged in `data/agent_eval/calls.log`. A run stops calling once 300 calls have been logged across all runs (`--max-calls`). Results go to `data/agent_eval/results/` and to MLflow (`MLFLOW_TRACKING_URI`, or a local store in `mlruns/`). None of these are tracked.

The text sent to the model is synthetic or comes from public event listings. Don't add real planners' text to this set.
