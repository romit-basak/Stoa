# Local-knowledge adjustments

A planner's statement such as "Flinders Lane is always packed after games" becomes an `AdjustmentSpec` (src/agents/adjustment_spec.py): the statement verbatim, its places confirmed on the map, the conditions it holds under, a direction (`more` or `fewer`) and a strength the user picks: slight, moderate or strong. The language model never sets a strength or an effect size (core rule 11). This page covers three things: where the size of each strength comes from, the Metro Tunnel test of whether a statement improves predictions, and how runs apply adjustments.

Code: `src/analysis/adjustment_effects.py` (the effect table), `src/analysis/metro_tunnel_test.py` (the test), `src/agents/adjust.py` (applying adjustments). Settings: `configs/analysis.yaml` (`adjustment_effects`, `metro_tunnel_test`) and `configs/agents.yaml` (`adjustments`).

## The effect table

| Direction | slight | moderate | strong |
|---|---|---|---|
| more | ×1.32 | ×1.97 | ×3.94 |
| fewer | ×0.79 | ×0.56 | ×0.32 |

`src.analysis.adjustment_effects --write-config` writes these numbers into `configs/agents.yaml` (`adjustments.effects`), between generated markers, with their provenance: the method, the training runs, the sensors left out, the stability figures and the date. None of them is typed in by hand.

### What the numbers mean

A statement says a place differs from what the model predicts for it, so the table measures how far real places differ from the model's predictions, where the model can't know. That is the flow model's out-of-fold predictions: each sensor is predicted by a model trained without it and without any sensor within 200 m of it (docs/models/flow_model.md, "Folds"). For each sensor:

    log ratio = log(sum of counts / sum of predictions) over the sensor's hours

This is the part of the sensor's volume that lasts over years and that the model misses, which is what a local planner can know about a place. It is persistent: the ratio from even years and the ratio from odd years correlate at 0.986 across 56 sensors.

The ratios are centred on their median across sensors. A city-wide offset is what per-site calibration removes (CLAUDE.md, "Generalization"), and local knowledge is about how one place differs from the rest. Sensors above the median form the `more` side and those below it the `fewer` side, 30 sensors each. Each side is cut into three equal parts (small, middle and large differences), and each level is the median of its part: the 1/6, 1/2 and 5/6 quantiles of the side's distances from the median. The multiplier is exp of that distance. The table is computed for each of three training seeds and averaged in log terms.

Inputs: the selected rich model's out-of-fold predictions from the three buffered runs of 15 November 2026 (seeds 7, 8 and 9, data version `961075e6`, MLflow experiment `stoa-flow-buffer`; docs/models/accuracy_target.md). The rich variant is the one `run_prediction` serves. Each seed contributes 61 sensors with at least 2,000 hours (3.4 million rows).

Left out, so the Metro Tunnel test below is fair (core rule 2): every hour from the opening on (30 November 2025), and every sensor the test uses: the 53 sensors within 400 m walk of a Metro Tunnel station and the UniMelb-edge holdout sensors 43 and 44, 55 in all. Many of them have no counts in the out-of-fold data anyway (retired sensors, and the holdout precincts, which are in no fold).

### Stability

| | Seeds (min to max) | Bootstrap 90% interval |
|---|---|---|
| more, slight | 1.28 to 1.35 | 1.12 to 1.51 |
| more, moderate | 1.85 to 2.04 | 1.55 to 2.44 |
| more, strong | 3.56 to 4.17 | 2.42 to 5.87 |
| fewer, slight | 0.68 to 0.85 | 0.68 to 0.88 |
| fewer, moderate | 0.54 to 0.57 | 0.45 to 0.66 |
| fewer, strong | 0.32 to 0.32 | 0.12 to 0.43 |

The bootstrap resamples spatial groups (splits.parquet) with replacement, 1,000 times, and recomputes the seed-mean table each time. The slight and moderate levels are stable to about ±20%. The strong levels rest on the five or so most extreme sensors on each side, so they are uncertain by a factor of two.

### Next to the sources llm_agents.md names

The design (llm_agents.md, "Adjustment spec") asked for effect sizes measured from closures, new station entrances and event days. Within-sensor deviations show how big conditional effects are next to the table: for each sensor and condition, log(counts / predictions) in those hours minus the sensor's overall log ratio, i.e. what a statement limited to that condition adds beyond the place's level. Medians of the absolute deviation, seed 7:

| Condition | Median absolute deviation (as a multiplier) | Sensors |
|---|---|---|
| Daylight / dark | 1.05 / 1.26 | 61 / 60 |
| Weekday / weekend | 1.07 / 1.22 | 61 |
| Rain / hot / cold | 1.05 / 1.10 / 1.14 | 61 / 57 / 60 |
| Night / late evening (time of day) | 1.41 / 1.37 | 60 |
| Before / during / after an event, within 500 m of the venue | 1.41 / 1.65 / 1.49 | 10 / 10 / 7 |

Event days are the one named source with enough data, and their deviations fall between slight and moderate. The model already has event features, so these are what it still misses. After events the model over-predicts the nearby sensors (median deviation ×0.67, 7 sensors), so in this data "packed after games" points the other way. That rests on few sensors. New station entrances are the Metro Tunnel, which is kept for the test below. The counts don't record closures, so there is no closure figure.

The table is sized for statements about places. The deviations above show that statements about conditions usually describe smaller effects: most are below the slight level, and night hours and event phases fall between slight and moderate.

## The Metro Tunnel test

CLAUDE.md, Evaluation: "enter the Metro Tunnel opening as a planner statement and check whether post-opening predictions improve." The tunnel opened on 30 November 2025.

### Setup

The statement (configs/analysis.yaml, `metro_tunnel_test`):

> Since the Metro Tunnel opened, the streets around the new State Library and Town Hall stations are busier, and so is Swanston Street by the university.

It goes through the same objects a planner's statement does. An `AdjustmentExtraction`, as the intake model would return it, is validated against the text: two places quoting their mentions, direction `more` quoting "busier", no conditions. `AdjustmentSpec.from_extraction` makes the spec, and each place is confirmed on segments, standing in for the user's map picks. Each strength is then applied by `adjust.apply`, the code `FlowRuntime.predict` uses.

Sensors, fixed before scoring:
- Stations (adjusted): within 150 m walk of a Metro Tunnel station. Six have counts after the opening: 4 (Town Hall West), 41 (Flinders La-Swanston St West), 53 (Collins St North), 59 (RMIT Building 80), 61 (RMIT Building 14) and 72 (Flinders St-ACMI), near Town Hall and State Library stations.
- UniMelb edge (adjusted): holdout sensors 42 to 44 on Swanston St, 375 to 717 m walk from Parkville station.
- Controls (not adjusted): the other sensors within 400 m of a station, 28 with counts after the opening.

Base models, none of which saw the scored sensors' counts:
- Stations and controls: the out-of-fold predictions of the three buffered runs (rich: LightGBM, XGBoost, LightGBM; portable: LightGBM, XGBoost, XGBoost). Results are the mean over the three seeds.
- UniMelb edge: the champions `stoa-flow-rich` v4 and `stoa-flow-portable` v3 (release `rich-v4_portable-v3_t0a0bad2d`). The holdout precincts are in no fold, so neither ever trained on them.

The rich model has two Metro Tunnel features (`post_metro_tunnel` and `recent_station_dist_m`), learned from other sensors' counts after the opening. The portable model has neither, so it is the base that knows nothing about the tunnel. Both are reported.

Scoring runs from the opening to the end of the out-of-fold data (11 November 2026, 346 days). Two versions:
- Calibrated, the fair test: each sensor is first scaled to its own counts over the 52 weeks before the opening. What's left is what changed at the opening, which the statement claims to know.
- Uncalibrated: the base as served for a place without counts.

A placebo repeats both a year earlier, when nothing opened (anchor 1 December 2024, the same 52-week windows).

### Results

log MAE on log1p counts (lower is better), and bias (predicted total over counted, minus one), calibrated:

| Base | Group | none | slight | moderate | strong |
|---|---|---|---|---|---|
| rich | stations | 0.406 (−12%) | 0.469 (+16%) | 0.742 (+73%) | 1.400 (+245%) |
| rich | UniMelb edge | 0.523 (+18%) | 0.667 (+55%) | 0.978 (+132%) | 1.620 (+364%) |
| rich | controls | 0.498 | 0.498 | 0.498 | 0.498 |
| portable | stations | 0.423 (−3%) | 0.548 (+29%) | 0.869 (+92%) | 1.542 (+284%) |
| portable | UniMelb edge | 0.517 (+7%) | 0.645 (+41%) | 0.956 (+110%) | 1.611 (+320%) |
| portable | controls | 0.523 | 0.523 | 0.523 | 0.523 |

No strength helps. Every strength makes the calibrated predictions worse at the station sensors and at the UniMelb edge, for both bases and on all three seeds (rich, stations: none 0.394 to 0.420, slight 0.442 to 0.496). Strong overshoots by a factor of three or more. At slight, one of the six station sensors improves slightly (41, rich: 0.342 to 0.329), one is unchanged and four get worse. The control sensors are untouched at every strength: the largest change in any control prediction is zero.

The opening's change at these sensors is far smaller than the slight level. To remove the calibrated bias, a statement would have had to multiply by:

| Base | Stations | Controls | UniMelb edge | Stations, placebo year |
|---|---|---|---|---|
| rich | ×1.14 | ×1.13 | ×0.85 | ×1.10 |
| portable | ×1.03 | ×1.03 | ×0.94 | ×1.10 |

Counts near the stations rose a little more than the model expected after the opening, but by the same amount as at the controls 150 to 400 m away, and by about as much as near the stations the year before. These counts show no rise specific to the station sensors. At the UniMelb edge, counts fell relative to the model. Sensor 42 (Grattan St) carries most of that: it is 375 m from Parkville station, and the statement got its direction wrong there.

Uncalibrated, slight and moderate do lower the error at the station sensors (rich: 0.756 to 0.678 and 0.681). The placebo shows why: slight helps there in the year before the opening too (0.732 to 0.700). The model under-predicts these busy CBD sensors by ×1.6 to ×1.9 in both years, and any "more" statement about them moves the predictions toward the counts, whether or not the tunnel changed anything. At the UniMelb edge, which the model over-predicts, every strength makes the uncalibrated error worse (rich: 0.931 to 1.173, 1.552 and 2.234).

### What this means

The table sizes how far places differ from the model in general: a factor of 1.3 to 4. A change like a new station moved the counts at nearby sensors by a few percent beyond the model, which is below the slight step. So the strength levels are reasonable for statements about places the model gets wrong ("this lane is much busier than you show"), and too coarse for statements about changes. Two options for the team, neither built:
- a finer first level, or a separate table for change statements derived from before-and-after events (the new-store study in docs/analysis/new_store_openings_feasibility.md has one strong case, Emporium Melbourne);
- telling planners in the UI that slight means about a third more or a fifth fewer, so they can judge whether it fits.

Limits: six station sensors and three UniMelb-edge sensors. The out-of-fold runs come from 15 November rather than the champion's own training run, whose out-of-fold predictions live only in MLflow on the VM. Counts after the opening also include whatever else changed in that year.

## How runs apply adjustments

`run_prediction` (src/agents/tools.py) passes the scenario's confirmed adjustments, and its confirmed event, to `Runtime.predict`. `FlowRuntime.predict` makes the base predictions as before (closures and trip conservation included), then calls `adjust.apply`. For each adjustment, the multiplier from the table multiplies the prediction and its interval on the adjustment's confirmed segments, in the hours its conditions hold. Two adjustments on the same segment and hour multiply together. The base columns are never changed: `adjusted`, `adjusted_lower` and `adjusted_upper` are added beside them, with `applies_<i>` marking the rows each adjustment touched.

Conditions, per local clock hour (thresholds in `configs/agents.yaml`, `adjustments.conditions`, each with its reason there):

| Condition | Holds when |
|---|---|
| `hours: [a, b]` | the local hour is in [a, b); a > b wraps past midnight |
| `day_type` | Saturday or Sunday is the weekend; a public holiday on a weekday counts as a weekday |
| `light: dark` | the sun is more than 6° below the horizon (the end of civil twilight); every other hour is `daylight` |
| `weather: rain` / `dry` | precipitation in the hour is at least / under 0.1 mm |
| `weather: hot` / `cold` | 2 m temperature is at least 30 °C / under 10 °C |
| `event_phase` | the hour is in the confirmed event's pre, during or post span: 2 hours before the start, start to end, 2 hours after the end (the event features' spans, `src/features/events.py` `venue_hours`) |

Sun elevation, precipitation and temperature are the values the flow model reads for that hour (`FlowRuntime.hour_context`). A missing value never satisfies a condition. Without a confirmed event, or with one whose date or start isn't set, an event-phase condition never holds.

An adjustment applies only once its strength is picked and every place is confirmed as segments. A run skips any that isn't ready and adds a caveat saying why. If the table is empty, no adjustment applies and the bundle says so (`ADJUSTMENTS_NOT_DERIVED`); `AdjustmentSpec.effect()` still raises `EffectTableMissing` for any other caller.

What the bundle carries (docs/agents/tools.md, docs/api/agent_api.md):
- the base figures, unchanged: `total`, `peak`, `peak_low`, `peak_high` per segment;
- for each segment an adjustment changed: `adjusted_total`, `adjusted_peak`, `adjusted_peak_low` and `adjusted_peak_high` (the adjusted series' own peak hour);
- `adjustment_effect:<n>`, the multiplier as a percentage (`+97%`), where n counts the scenario's adjustments from 1;
- the label `adjustment`, and a caveat per applied adjustment naming the statement, the strength and the percentage.

## Rerunning

```bash
# The effect table: needs training output folders with oof.parquet (src.models.flow.train
# --seed 7 --output-dir data/models/buffer/s7, and so on for 8 and 9).
python -m src.analysis.adjustment_effects --oof-dirs DIR7 DIR8 DIR9 --write-config
# The Metro Tunnel test: the same folders and a published release (src/serving/publish.py).
python -m src.analysis.metro_tunnel_test --release RELEASE_DIR --oof-dirs DIR7 DIR8 DIR9
```

Each takes under a minute. Outputs go to `data/analysis/adjustment_effects/` (per-sensor ratios, per-seed tables, bootstrap draws and intervals, condition deviations, `summary.json`) and `data/analysis/metro_tunnel_test/` (`results.csv` per seed, `summary.csv` averaged over seeds, `per_sensor.csv`, `summary.json` with the statement, the confirmed segments, the models and the multipliers needed). Neither is tracked.
