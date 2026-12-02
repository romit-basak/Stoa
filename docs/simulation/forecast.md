# Forecast mode

The route-sampling walkers (`src/simulation/walkers.py`) reconstruct a past night by fitting walkers to what the sensors counted. The forecast mode answers the planner's question instead: "I'm expecting about this many people at this venue; how will they move?". There are no counts to fit, so the crowd comes from the event spec the intake agent builds and the user confirms (`src/agents/event_spec.py`).

Code: `src/simulation/forecast.py` (the method) and `src/simulation/forecast_run.py` (inputs, outputs, command line). Settings: `configs/simulation.yaml`, `forecast`.

## How it works

1. **How many:** the spec's `expected_crowd`. "Sellout" is refused until venue capacities come from public data.
2. **From where:** `arrival_modes` splits the crowd by mode. Each mode's share goes to access points near the venue:
   - train, tram and bus: the extract's stations and stops within the mode's radius, the nearest few, with platforms and bays of one place merged by name. Nearer places take more, 1 / (1 + d / 400 m);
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

## Validation: Marvel Stadium AFL games (failed, 29 November and 1 December 2026)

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

So the forecast mode still isn't fit to show planners, and neither the tuned settings nor the measured shares are the defaults in `forecast`. Next:
1. Trace which access points' routes cross 134 and 78 under the measured shares, and check them against the map (the rail yards, the Bourke Street bridge, the walking ring's placement).
2. The tram and walk shares are still assumed. Tram has no count source; the walking ring is a guess at where walkers come from. If the routes look right, fit one free tram versus walk split on the games before 2025 and check it's stable over three seeds before trusting it.

The flow model's own event features remain the better forecast for these sensors in the meantime.

## Limits

- One plausible set of movements consistent with the inputs, not a prediction of anyone's route.
- No crowding: walkers don't slow down or reroute when a path fills. The microsimulation covers that for small areas.
- Outdoor approaches only, never venue interiors. Planning guidance, never a crowd-safety assessment (core rule 7).
