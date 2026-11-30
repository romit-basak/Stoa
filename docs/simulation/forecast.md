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

## Validation (next)

Past AFL games at Marvel Stadium have published attendance (AFL Tables) and 7 sensors within 500 m. For each game, forecast from the real attendance and kick-off time, with the flow model's background, and compare with the counts at those sensors. Compare that with the flow model alone, whose event features carry its learned event-day uplift. The forecast mode earns its place only if it does better on games not used to set the curves. The games are split by date, and the results are reported separately from the flow model's, like the other event-day results. Arrival shares by mode for Marvel aren't published, so the validation runs with a stated assumption and a sensitivity range.

## Limits

- One plausible set of movements consistent with the inputs, not a prediction of anyone's route.
- No crowding: walkers don't slow down or reroute when a path fills. The microsimulation covers that for small areas.
- Outdoor approaches only, never venue interiors. Planning guidance, never a crowd-safety assessment (core rule 7).
