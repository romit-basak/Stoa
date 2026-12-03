# Forecast mode

The route-sampling walkers (`src/simulation/walkers.py`) reconstruct a past night by fitting walkers to what the sensors counted. The forecast mode answers the planner's question instead: "I'm expecting about this many people at this venue; how will they move?". There are no counts to fit, so the crowd comes from the event spec the intake agent builds and the user confirms (`src/agents/event_spec.py`).

Code: `src/simulation/forecast.py` (the method) and `src/simulation/forecast_run.py` (inputs, outputs, command line). Settings: `configs/simulation.yaml`, `forecast`.

## How it works

1. **How many:** the spec's `expected_crowd`. "Sellout" is refused until venue capacities come from public data.
2. **From where:** `arrival_modes` splits the crowd by mode. Each mode's share goes to access points near the venue:
   - train, tram and bus: the extract's stations and stops within the mode's radius, the nearest few, with platforms and bays of one place merged by name. Nearer places take more, 1 / (1 + d / 400 m);
   - trams (`by_line`): each tram line's riders get off at that line's stop nearest the venue, with lines read from the pinned extract's route relations, and a stop's weight is the sum of 1 / (1 + d / 400 m) over the lines that use it. A stop further along a line that also serves a nearer stop isn't an access point. Platforms with one name more than 100 m apart are separate places. Buses still use the nearest stops;
   - a train station is placed at its mapped entrance nearest the venue, within 150 m of the station's point, because the extract keeps each station as a single point in its middle;
   - car and rideshare: the parking and drop-off points the user confirmed on the map. A car share with no confirmed parking is refused;
   - walk and bike: graph nodes about 1 km (walk) or 1.5 km (bike) along the network from the nearest gate, equal shares.

   The shares must add up to 1. If the user gives only part ("30% by train"), the rest has to be asked for, not guessed (core rule 3).
3. **To where:** each access point's walkers go to the nearest confirmed gate, over up to 10 noisy shortest paths, with shorter paths favoured.
4. **When:** arrivals at the gates follow a curve between gates opening and the start, rising towards the start, with 10% arriving in the 30 minutes after it. Departures follow a curve over the hour after the end, most in the first 15 minutes. A segment further out is passed earlier on the way in and later on the way out, at 1.3 m/s.
5. **On top of what:** with `--model-uri`, the flow model's prediction for the same segments and hours, with every event flag off, so the event crowd isn't counted twice.

Counts are expected values, not random draws, so the same inputs always give the same forecast. Every walker passes one segment next to a gate once on the way in and once on the way out; the tests check that, the timing, and that outer segments are passed earlier on the way in.

## Assumptions

The access-point weights, catchment radii, walking ring, speed, and the arrival and departure curves are assumptions, not learned from data. Each output's `meta.json` records them with the spec, and the UI must show them as assumptions. They are to be checked against past AFL games at Marvel Stadium (below).

## Running it

```
.venv/bin/python -m src.simulation.forecast_run --spec spec.json [--model-uri models:/stoa-flow-rich@champion]
```

`spec.json` is a stored `EventSpec` with the venue and gates confirmed. The walkers route on the spec's site's own graph (`forecast.routing_edges`). Outputs go to `data/simulation/forecast/<spec name>/`:
- `blocks.parquet`: walkers per segment and 5-minute block, to and from the venue;
- `hourly.parquet`: event walkers per segment and hour, plus the background and its 80% range;
- `routes.parquet`: each route's access point, length and walkers;
- `access.csv`: each access point's mode and share of the crowd;
- `meta.json`: the spec, the model and the assumptions.

A 30,000-person game at Marvel Stadium with three gates, half by train, 30% by tram and 20% on foot, takes about 35 s on a laptop, most of it loading the graph. Its walkers reach 2,628 segments.

## Validation: Marvel Stadium AFL games (failed 29 November, passed narrowly 1 December 2026)

`src/simulation/forecast_validate.py` (settings `forecast_validation` in `configs/simulation.yaml`) forecasts every AFL game at Marvel Stadium in 2023 to 2026 (175 games) from its published attendance and start time, with all nine gates open and a 3-hour game. It scores the 12 sensors within 500 m walking distance from 2 hours before the start to 1 hour after the end. Model: the published release `rich-v3_portable-v3_teaae2634` (`stoa-flow-rich` v3). Games before 2025 (4,276 sensor-hours) choose the settings and fit one scale on the walkers; games from 2025 on (6,501 sensor-hours) are scored once.

The first run (walkers routed on segment length alone, stations at their middle point, sensors seeing only their matched segment) did worse than the background with no event crowd at all: log MAE 0.56 to 0.62 against 0.44. Three fixes followed:
- **Station exits.** Southern Cross was placed at its middle, so its walkers left along one street and crossed sensor 9 (about 1,400 an hour against an observed extra 26). Stations now start from the exit facing the venue.
- **Sensor corridors.** A sensor counts walkers on its own segment and on segments within 20 m running the same way (within 30 degrees), so a parallel footway or carriageway isn't missed. Each route counts once per sensor.
- **Busy-street routing.** A segment's cost can be its length times (median prediction / its prediction) ^ alpha, clipped to 0.25 to 4, using the flow model's prediction for a Saturday evening with the event features off, so walkers favour streets that are busy anyway.

Tuning, on the games before 2025 with balanced shares: distance decay 400 m or 150 m, gates opening 90 or 120 minutes before the start, and alpha 0, 0.5 or 1. The best was 150 m, 120 minutes and alpha 0.5, though all twelve settings scored within about 0.005 of each other after scaling. Alpha 0.5 doubled the walkers' correlation with the observed extra traffic (0.21, against 0.11 at alpha 0 and 0.07 at alpha 1).

Scored on the games from 2025 on, log MAE on the hourly counts:

| Arrival shares (train, tram, walk) | Flow model as is | Model, event features off | Forecast mode (scaled) | Forecast mode (unscaled) | Correlation with extra traffic: walkers / model |
|---|---|---|---|---|---|
| 0.6, 0.2, 0.2 | 0.349 | 0.422 | 0.414 | 0.572 | 0.25 / 0.63 |
| 0.45, 0.3, 0.25 | 0.349 | 0.422 | 0.413 | 0.563 | 0.25 / 0.63 |
| 0.3, 0.3, 0.4 | 0.349 | 0.422 | 0.412 | 0.573 | 0.26 / 0.63 |

The fitted scale on the walkers is about 0.02 in every scenario (fitted on a log grid from 0.0001 to 2, so it is a real optimum, not the grid's floor). In other words, the best use of the walkers is to count about one in fifty of them. Scaled that far down, they improve on the background by about 0.01, a quarter of the gap between the background and the flow model. Unscaled, as a planner would see them, they are worse than no event crowd at all. The flow model is scored in-sample here (it was trained on these sensors and days), so it is an optimistic bar, but the forecast mode stays well short of it.

Where the walkers go is still the main problem. Average walkers an hour against the observed extra traffic over the background (balanced scenario, all 175 games, walkers unscaled):

| Sensor | Walkers | Observed extra |
|---|---|---|
| 134 | 2,443 | 87 |
| 78 | 1,129 | 36 |
| 58 | 1,079 | 409 |
| 12 | 266 | 195 |
| 77 | 76 | 204 |
| 135 | 76 | 258 |
| 9, 10, 164 | 0 | 26, 36, 54 |

The routes now reach sensor 58, which sees the most extra traffic, but they overload 134 and 78 and largely miss 135 and 77. A single scale can't fix that: it shrinks the overloaded sensors and the missed ones together.

### Measured train shares (1 December 2026)

The arrival shares above were guesses. Transport Victoria's train passenger counts (`docs/data_cards/train_service_passenger_counts.md`) measure them: for each game, the extra alightings at Southern Cross (metro and V/Line) and Flinders Street from 2 hours before the start to 15 minutes after, and the extra boardings from 15 minutes before the end to 90 minutes after, each against the median of usual nights. `src/simulation/train_shares.py` does the arithmetic; `python -m src.simulation.forecast_validate --shares measured` runs it (settings `forecast_validation.measured_shares`). The other city stations show about no extra riders after Marvel games, so only these two are used.

- 52 of the 175 games are measured, 39 of them before 2025. The counts end in June 2025, 62 games overlap an MCG game (whose crowd uses the same stations) and a few have fewer than three usual nights; those games get the median of the measured games before 2025.
- Measured, about 47% of the crowd arrives by train (middle half of games 39% to 53%) and 34% leaves by train (30% to 39%). Of the train riders, Southern Cross takes 63% on the way in and 79% on the way out, Flinders Street the rest.
- The guessed share (45% by train) was about right. The station split was not: by distance, the forecast sent train walkers to Southern Cross (48%), Flagstaff, North Melbourne and Melbourne Central, and none to Flinders Street, which sits just outside the 1,500 m radius. The counts show Flagstaff, North Melbourne and Melbourne Central get about nothing.
- Arrival and departure shares are used separately (the validation weights the routes in and out per game). The crowd not on trains splits between tram and walk as in the balanced scenario, which is still an assumption.

At the tuned setting, scored on the games from 2025 on:

| Run | Scale | Log MAE (scaled) | Log MAE (unscaled) | Correlation with extra traffic |
|---|---|---|---|---|
| Balanced guess, stations by distance | 0.022 | 0.413 | 0.563 | 0.25 |
| Balanced train share, measured station split | 0.078 | 0.404 | 0.498 | 0.37 |
| Median measured share and split for every game | 0.072 | 0.404 | 0.505 | 0.35 |
| Each game's own measured share and split | 0.072 | 0.405 | 0.505 | 0.34 |

Background alone: 0.422. Flow model: 0.349. On the 13 measured games after 2025 alone, each game's own shares score 0.399 against 0.410 for the balanced guess; the gain is about the same on the imputed games.

What moved the result was where the train riders go, not how many there are. Sending them to Southern Cross and Flinders Street lifted the scale from 0.02 to about 0.07, raised the correlation from 0.25 to about 0.35 and took 0.06 off the unscaled error. Using each game's own share on top of that changed nothing. The scale is still far from 1, and the walkers are still in the wrong places (all 175 games, walkers unscaled):

| Sensor | Observed extra | Walkers, balanced guess | Walkers, measured shares |
|---|---|---|---|
| 134 | 87 | 2,443 | 1,306 |
| 78 | 36 | 1,129 | 453 |
| 58 | 409 | 1,079 | 735 |
| 135 | 258 | 76 | 405 |
| 12 | 195 | 266 | 287 |
| 77 | 204 | 76 | 82 |
| 9, 10, 164 | 26, 36, 54 | 0 | 0 |

Sensor 135 now gets about the right number, and 134 and 78 carry about half what they did, but they are still 15 and 13 times what was observed, and 77, 9, 10 and 164 are still missed. With the train side measured, what's left is routing and the tram and walk access points: which of them feed 134 and 78, and whether those routes run where people actually walk.

So the forecast mode still wasn't fit to show planners, and neither the tuned settings nor the measured shares are the defaults in `forecast`. The next steps were:
1. Trace which access points' routes cross 134 and 78 under the measured shares, and check them against the map (the rail yards, the Bourke Street bridge, the walking ring's placement).
2. The tram and walk shares are still assumed. Tram has no count source; the walking ring is a guess at where walkers come from. If the routes look right, fit one free tram versus walk split on the games before 2025 and check it's stable over three seeds before trusting it.

Both are done below.

### Routes past 134 and 78, and the tram and walk split (1 December 2026)

Every number in this part comes from the release `rich-v4_portable-v3_t0a0bad2d` (`stoa-flow-rich` v4) with its own feature tables, so the runs above (v3) were repeated first. Settings as chosen above: distance decay 150 m, gates open 120 minutes before the start, alpha 0.5. Train counts: `--train-counts` pointed at a local copy outside the repository.

**Re-baseline on v4.** Scored on the games from 2025 on, as in the table above:

| Run | Scale | Log MAE (scaled) | Log MAE (unscaled) | Correlation with extra traffic |
|---|---|---|---|---|
| Balanced guess, stations by distance | 0.024 | 0.404 | 0.568 | 0.31 |
| Balanced train share, measured station split | 0.085 | 0.393 | 0.525 | 0.37 |
| Median measured share and split for every game | 0.078 | 0.394 | 0.531 | 0.36 |
| Each game's own measured share and split | 0.078 | 0.394 | 0.531 | 0.36 |

Background alone: 0.416 (0.422 with v3). Flow model: 0.353 (0.349). The picture is the same as with v3: 134 gets 1,653 walkers an hour against an observed extra of 98, and 78 gets 447 against 41 (all 175 games, each game's own shares).

**What crosses 134.** With the measured shares, 18.5% of the arriving crowd was counted at 134: 5.8% Flinders Street train riders, 5.3% tram riders from Stop 120 Lonsdale Street, and 7.4% from the walking ring. Only about half of them pass the sensor:
- The other half come west along Bourke Street, cross Spencer Street and land on the footpath about 10 m south of the sensor, on a 5 m piece of footway, then turn onto the Bourke Street bridge. That piece is within 20 m of the sensor segment's middle and runs the same way, so the corridor rule counted them at 134.
- The ones that do pass it come south down Spencer Street: the Lonsdale Street tram riders and walking-ring walkers from the north and north-east.
- Lonsdale Street is the wrong stop for most of those tram riders. In the extract's route relations it is the nearest stop only for route 86a, a short working that turns at Spencer Street; route 86 itself, and every other line through the area, has a stop nearer the venue (D1 or D3 Docklands Stadium). Ranking stops by straight-line distance picked D3, D1, D2 Central Pier and Lonsdale Street.

**What crosses 78.** Sensor 78 counts the Harbour Esplanade bike path. The path isn't in the walking graph (a cycleway without foot access), so the sensor is matched to a footway 14 m away, and no route uses that footway. The 4.3% of the crowd counted there are walking-ring walkers from the north-west, nearly all of them (3.9%) on the footway along the east side of Harbour Esplanade, 32 m from the sensor but inside the corridor.

**The map checks.** The Bourke Street bridge is where the walkers go, as the concert counts suggest: 67% of the arriving crowd crosses it, including every Southern Cross train rider, whose access point is the station entrance on the bridge. The bridge's own sensor (57) has no counts in the scored hours. The walking ring is 872 graph nodes 1,000 to 1,150 m from the nearest gate; by direction from the venue they take E 26%, NE 20%, N 17%, S 14%, SE 10%, W 7% and NW 5% of the walkers. Weighting the ring's nodes by the flow model's Saturday-evening prediction on their segments, instead of equally, moved 134's share of ring walkers only from 17% to 15%, so it was not adopted.

**Two fixes**, both general and set in config:
1. *Screen lines* (`forecast_validation.sensor_rule: screen`). A sensor now sees the segments that cross a line through its surveyed position, at right angles to its segment and 20 m either side, running within 30 degrees of it. This changes only how the validation counts walkers at sensors; the routes don't change.
2. *Each tram line's nearest stop* (`forecast.access.tram.by_line`). Tram riders get off at their line's stop nearest the venue (above, "How it works"). At Marvel that gives D3 (routes 35, 70, 75; 48% of tram riders), D1 (30, 86; 26%), D15 Batman's Hill (11, 48; 18%) and Stop 1 Southern Cross Station on Bourke Street (96; 8%). This changes the forecast mode itself.

Both fixes were chosen on the games before 2025 and on the map. The runs, with each game's own measured train shares and the rest of the crowd split as in the balanced scenario:

| Run | Scale | Before 2025: scaled | Before 2025: unscaled | 2025 on: scaled | 2025 on: unscaled | 2025 on: correlation |
|---|---|---|---|---|---|---|
| v4 re-baseline (corridor, stops by distance) | 0.078 | 0.422 | 0.602 | 0.394 | 0.531 | 0.36 |
| Screen lines | 0.348 | 0.405 | 0.446 | 0.396 | 0.449 | 0.34 |
| Screen lines and stops by line | 0.411 | 0.395 | 0.427 | 0.387 | 0.424 | 0.43 |

Background alone: 0.454 before 2025, 0.416 from 2025 on. Walkers an hour against the observed extra traffic (all 175 games, unscaled):

| Sensor | Observed extra | v4 re-baseline | Screen lines | Screen lines and stops by line |
|---|---|---|---|---|
| 134 | 98 | 1,653 | 958 | 415 |
| 78 | 41 | 447 | 40 | 40 |
| 58 | 381 | 1,144 | 765 | 765 |
| 135 | 229 | 404 | 38 | 38 |
| 12 | 206 | 291 | 291 | 291 |
| 77 | 199 | 40 | 40 | 40 |
| 9, 10, 164 | 21, 36, 55 | 0 | 0 | 0 |

The screen line also takes 135's walkers away: people coming north up Spencer Street leave the footpath before the sensor on a footway the extract maps through the station forecourt, about 40 m west of it. That is a question about the extract's geometry, and it was left as it is.

**The tram and walk split.** One free parameter, the tram share of the crowd not on trains (the rest walk), on a grid of 0 to 1 in steps of 0.1, for route seeds 7, 11 and 23. Each game keeps its measured train shares. The share was chosen by the lowest unscaled log MAE on the games before 2025, averaged over the seeds, because the unscaled forecast is what a planner sees:

| Tram share of the rest | Seed 7 | Seed 11 | Seed 23 | Mean | Scale (seeds 7, 11, 23) |
|---|---|---|---|---|---|
| 0 | 0.511 | 0.562 | 0.482 | 0.518 | 0.23, 0.15, 0.30 |
| 0.5 | 0.434 | 0.472 | 0.411 | 0.439 | 0.38, 0.25, 0.57 |
| 0.6 | 0.420 | 0.454 | 0.400 | 0.425 | 0.45, 0.27, 0.74 |
| 0.7 | 0.410 | 0.438 | 0.394 | 0.414 | 0.53, 0.32, 0.95 |
| **0.8** | 0.405 | 0.426 | 0.395 | **0.408** | 0.62, 0.38, 1.32 |
| 0.9 | 0.409 | 0.425 | 0.405 | 0.413 | 0.87, 0.45, 2.0 |
| 1 | 0.438 | 0.454 | 0.440 | 0.444 | 0.57, 0.27, 2.0 |

- The chosen share is 0.8: 80% of the crowd not on trains by tram, about 42% of the whole crowd arriving, and 11% on foot. Each seed's own best is 0.8, 0.9 and 0.7, so the choice is stable to within one grid step.
- The scale is not stable. At 0.8 it is 0.62, 0.38 and 1.32 for the three seeds: the noisy routes decide how many walkers reach the few scored sensors.
- The split mostly sets how many walkers reach the sensors. Tram riders get off at stops next to the stadium and pass almost no scored sensor, so a larger tram share means fewer walkers at sensors. On the scaled error, where the scale absorbs that, the split is barely identified: the mean over seeds is 0.395 to 0.397 for every share from 0 to 0.6. So 0.8 is a fit of the crowd's size at the sensors as much as of how people travel, and there is still no count of tram riders to check it against.

Scored once on the games from 2025 on, at a tram share of 0.8:

| Seed | Scale | Log MAE (scaled) | Log MAE (unscaled) | Correlation with extra traffic |
|---|---|---|---|---|
| 7 | 0.62 | 0.386 | 0.393 | 0.42 |
| 11 | 0.38 | 0.387 | 0.408 | 0.39 |
| 23 | 1.32 | 0.392 | 0.389 | 0.40 |
| Mean (range) | 0.77 (0.38 to 1.32) | 0.388 | 0.397 (0.389 to 0.408) | 0.40 |

Background alone: 0.416. Flow model: 0.353, with a correlation of 0.65. Walkers an hour at the fitted split, mean over the seeds, unscaled:

| Sensor | Observed extra, all games | Walkers, all games | Ratio | Observed extra, 2025 on | Walkers, 2025 on | Ratio |
|---|---|---|---|---|---|---|
| 58 | 381 | 574 | 1.5 | 390 | 549 | 1.4 |
| 134 | 98 | 165 | 1.7 | 123 | 164 | 1.3 |
| 12 | 206 | 128 | 0.6 | 127 | 125 | 1.0 |
| 78 | 41 | 23 | 0.6 | 61 | 22 | 0.4 |
| 77 | 199 | 23 | 0.1 | 233 | 22 | 0.1 |
| 135 | 229 | 6 | 0.02 | 242 | 6 | 0.02 |
| 9, 10, 164 | 21, 36, 55 | 0 | 0 | 29, 47, 55 | 0 | 0 |

On the games before 2025 alone, where 134's observed extra is only 44 an hour, 134 is at 4.2 times (seed 7).

**Verdict: passed, narrowly, on the seed means.** Against the three criteria set before the run (the v4 background replaces v3's 0.422 as the bar):
1. The unscaled forecast beats the background with the event features off on the games from 2025 on: 0.397 against 0.416, and on every seed (0.389 to 0.408).
2. The fitted scale is within 0.5 to 2: 0.77 as the mean over the seeds, the team's rule for seeded runs. One seed of the three, 11, is outside it at 0.38.
3. No sensor in the per-sensor table is more than about 3 times its observed extra: the highest is 134 at 1.7 times over all games and 1.3 times from 2025 on. It is 4.2 times on the games before 2025 alone.

What still doesn't work: the walkers miss 135, 77, 9, 10 and 164, which together see more extra traffic than 58; the scale moves by a factor of 3.5 between seeds; the fitted tram share stands in for the crowd's size at the sensors; and the flow model's own event features remain clearly better (0.353). The walkers are a modest improvement on the background, about a third of the gap to the flow model.

**The run_walkers flag stays off** (`walkers.enabled: false` in `configs/agents.yaml`), even though the validation passed, because the planner's tool doesn't run the validated configuration yet:
- train riders: the validation sends them to Southern Cross and Flinders Street in the measured split; the tool sends them to the nearest stations by distance, which at Marvel are Southern Cross, Flagstaff, North Melbourne and Melbourne Central, the split the train counts showed to be wrong;
- route choice: the validation uses busy-street routing (alpha 0.5, from a flow-model prediction over the area) and a distance decay of 150 m; the tool uses `forecast`'s defaults, which have neither;
- the walking ring and tram split: the validation's 0.8 tram share is fitted to Marvel; in the tool the planner gives the shares.

To turn it on: move the chosen settings and busy-street routing into the `forecast` defaults and the tool, find a station rule that reproduces the measured split without Marvel's counts (each rail line's nearest station, as for trams, is the first thing to try), and rerun this validation through the tool's own code path.

## Limits

- One plausible set of movements consistent with the inputs, not a prediction of anyone's route.
- No crowding: walkers don't slow down or reroute when a path fills. The microsimulation covers that for small areas.
- Outdoor approaches only, never venue interiors. Planning guidance, never a crowd-safety assessment (core rule 7).
