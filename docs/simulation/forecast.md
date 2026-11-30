# Forecast mode

The route-sampling walkers (`src/simulation/walkers.py`) reconstruct a past night by fitting walkers to what the sensors counted. The forecast mode answers the planner's question instead: "I'm expecting about this many people at this venue; how will they move?". There are no counts to fit, so the crowd comes from the event spec the intake agent builds and the user confirms (`src/agents/event_spec.py`).

Code: `src/simulation/forecast.py` (the method) and `src/simulation/forecast_run.py` (inputs, outputs, command line). Settings: `configs/simulation.yaml`, `forecast`.

## How it works

1. **How many:** the spec's `expected_crowd`. "Sellout" is refused until venue capacities come from public data.
2. **From where:** `arrival_modes` splits the crowd by mode. Each mode's share goes to access points near the venue:
   - train, tram and bus: the extract's stations and stops within the mode's radius, the nearest few, with platforms and bays of one place merged by name. Nearer places take more, 1 / (1 + d / 400 m);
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

`spec.json` is a stored `EventSpec` with the venue and gates confirmed. Outputs go to `data/simulation/forecast/<spec name>/`:
- `blocks.parquet`: walkers per segment and 5-minute block, to and from the venue;
- `hourly.parquet`: event walkers per segment and hour, plus the background and its 80% range;
- `routes.parquet`: each route's access point, length and walkers;
- `access.csv`: each access point's mode and share of the crowd;
- `meta.json`: the spec, the model and the assumptions.

A 30,000-person game at Marvel Stadium with three gates, half by train, 30% by tram and 20% on foot, takes about 35 s on a laptop, most of it loading the graph. Its walkers reach 2,628 segments.

## Validation: Marvel Stadium AFL games (failed, 29 November 2026)

`src/simulation/forecast_validate.py` (settings `forecast_validation` in `configs/simulation.yaml`) forecasts every AFL game at Marvel Stadium in 2023 to 2026 (175 games) from its published attendance and start time, with all nine gates open, gates opening 90 minutes before the start and a 3-hour game. It scores the 12 sensors within 500 m walking distance from 2 hours before the start to 1 hour after the end: 10,777 sensor-hours. Model: the published release `rich-v3_portable-v3_teaae2634` (`stoa-flow-rich` v3).

| Arrival shares (train, tram, walk) | Flow model as is | Model, event features off | Forecast mode | Forecast, walkers scaled (after 2025) |
|---|---|---|---|---|
| 0.6, 0.2, 0.2 | 0.353 | 0.437 | 0.615 | 0.408 |
| 0.45, 0.3, 0.25 | 0.353 | 0.437 | 0.590 | 0.407 |
| 0.3, 0.3, 0.4 | 0.353 | 0.437 | 0.556 | 0.409 |

Log MAE on the hourly counts. The scale on the walkers, fitted on games before 2025, came out at 0.025: the best fit almost switches them off. The forecast mode's walkers don't correlate with the observed extra traffic over the background (correlation -0.02 to 0.02), while the flow model's own event bump does (0.66). The flow model is scored in-sample here (it was trained on these sensors and days), so it is an optimistic bar, but the forecast mode misses it by a wide margin under every arrival scenario.

What went wrong, from the sensor-by-sensor breakdown (balanced scenario):
- **Where.** The walkers pile onto two sensors (9 and 164; on average about 1,400 and 900 an hour, against observed extra traffic of about 26 and 54), and almost none reach the sensors that see the crowd: sensor 58 (+409 an hour on average), 135 (+258), 77 (+204) and 12 (+195). Shortest paths from the gates to the access points don't follow the streets the crowd uses, or they run on parallel segments next to the sensors' own.
- **When.** Roughly right: averaged over sensors, the observed counts and the walkers both peak in the hour before the start and about 3 hours after it. The observed rise starts earlier, 2 hours before the start, than gates opening 90 minutes before allows.
- **How many.** On average the walkers add about twice the observed extra traffic at the sensors they reach.

So the forecast mode isn't fit to show planners yet. Next steps, in order:
1. Check the routes against the sensors' positions: count walkers on segments within a few metres of each sensor, not only its matched segment, and see where the Southern Cross and Bourke Street bridge flows go.
2. Route choice from the flow model: weight each segment's cost by how busy the model predicts it is, so walkers prefer the streets crowds actually use, and test that against the same games.
3. Earlier arrivals, and access-point weights from the data (the observed extra traffic per sensor) rather than distance alone, with the shares fitted before 2025 and scored after.

The flow model's own event features remain the better forecast for these sensors in the meantime.

## Limits

- One plausible set of movements consistent with the inputs, not a prediction of anyone's route.
- No crowding: walkers don't slow down or reroute when a path fills. The microsimulation covers that for small areas.
- Outdoor approaches only, never venue interiors. Planning guidance, never a crowd-safety assessment (core rule 7).
