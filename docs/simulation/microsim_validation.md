# The microsimulation's walking model against controlled experiments

The microsimulation ([microsim.py](../../src/simulation/microsim.py)) moves people with JuPedSim's Collision Free Speed Model. Its settings are a 1.3 m/s desired speed, a 0.2 m body radius, a 0.05 s time step and JuPedSim's default 1 s time gap. Melbourne's counts can't check those settings. They record how many people pass a sensor, not how fast a crowd moves at a given density or how many get through a gap. This page checks the settings against two series of controlled experiments from Jülich's Pedestrian Dynamics Data Archive (CC BY 4.0; [data card](../data_cards/juelich_experiments.md)).

Run on 4 December 2026. Code: `src/simulation/microsim_validation.py`. Settings: `configs/microsim_validation.yaml`. Results: [microsim_validation/](microsim_validation/).

## Summary

- **At the settings the microsimulation uses, JuPedSim moves dense crowds too slowly.** Through a 2.4 to 5 m bottleneck it passes 0.8 to 1.1 people a second per metre of width. The experiments measured 2.4 to 2.8. The same 350 people take 2.3 to 3.3 times as long to get through (102 to 142 s, against 31 to 62 s).
- **In a corridor it is right at low density and too slow above about 1 person per m².** With the exit as wide as the corridor, clearing times match (median ratio 1.05). Where the exit narrows, they run a median 1.8 times too long.
- **Two settings explain most of it.**
  - The desired speed is low: the experiments' free walking speed is 1.47 m/s, against 1.3.
  - The time gap, the headway each person keeps to the one ahead, is too long. A 0.5 s gap was chosen by a rule written before any run was scored. On the corridor runs that played no part in the choice, it cuts the error in flow from 0.35 to 0.10 people a second per metre, and clearing times match (median ratio 1.01).
  - At the bottleneck, which played no part either, 0.5 s still falls short (1.4 to 1.8). A 0.25 s gap matches it (2.3 to 2.6).
- **One run locks up at every setting.** At a 0.8 m exit from a 3 m corridor, only 103 to 139 of 270 people get out before the 10-minute cap. In the experiment everyone did, in 145 s. With a 0.4 m body diameter, the model jams at gaps of about two bodies.
- **What it means for the Melbourne results:** little so far. The egress areas at Melbourne Park and Marvel Stadium never went above about 0.13 people per m² ([validation_areas.md](validation_areas.md)), where only the desired speed matters, not the time gap. The finding matters for any use at higher density, such as gates, station entrances or narrow crossings. There, the current settings would overstate how long a crowd takes to clear by a factor of 2 to 3.
- **Nothing is changed in the microsimulation.** Whether to adopt a 1.47 m/s desired speed and a shorter time gap is a team decision. A shorter gap would have to be checked against the Melbourne egress comparisons first. As everywhere, this is planning guidance, never a crowd-safety assessment (core rule 7).

## The experiments

Both series were run in the HERMES project in Düsseldorf in May 2009, filmed from above and tracked to head positions at 16 frames a second.

| Series | Runs | People per run | Geometry |
|---|---|---|---|
| Corridor, open boundary ([10.34735/ped.2009.14](https://doi.org/10.34735/ped.2009.14)) | 29 with trajectories | 61 to 351 | Corridor 1.8, 2.4 or 3 m wide and 8 m long; entrance 0.47 to 3 m; exit 0.7 to 3 m |
| Bottleneck ([10.34735/ped.2009.6](https://doi.org/10.34735/ped.2009.6)) | 5 | 348 to 352 tracked | Gap 2.4, 3.0, 3.6, 4.4 and 5.0 m wide, 1 m long |

Each run's geometry comes from the archive's metadata as WKT in metres. The metadata leaves the area around the walls open, so a simulated person could walk round a corridor wall or a bottleneck obstacle. Nobody did that in the experiments, so the check closes those sides:
- for the area before the corridor, at where that run's people walked, plus 0.25 m;
- for the bottleneck, at the obstacles' outer edges.

## Method

**Replay.** Each simulated person enters at the place and second the same person first appears in the trajectories, and walks to an exit area beyond the cameras' view. The inflow is therefore the experiment's own, and only the walking model differs. An entry that lands on someone already there waits, as in the microsimulation. The model is deterministic for given inputs, so each run is simulated once. Positions are recorded every 0.25 s, and the experiments' frames are kept at the same times.

**Measures.**
- **Corridor:**
  - **Density and speed** inside a 2 m stretch across the corridor's middle (y from −1 to 1 m). Density is the people inside, over the area. Speed is their mean speed, each person's speed being their displacement over 1 s.
  - **Specific flow** in each run's middle half, people crossing y = 0 per second per metre of corridor width.
  - **Clearing time,** the last crossing.
- **Bottleneck:** specific flow through the gap, people crossing its middle line between the 10th and 90th percentile of crossing times, per second per metre of gap width. Also the last crossing.

**Settings compared.**
1. The microsimulation's: 1.3 m/s, 1 s time gap.
2. The experiments' free speed: 1.47 m/s, the median corridor speed below 0.5 people per m², with a 1 s gap.
3. The same free speed with time gaps of 0.75, 0.5 and 0.25 s.

The rule for choosing a gap was written into the config and committed before any run was scored. It takes the gap with the lowest mean absolute error in corridor specific flow over the selection runs: every other corridor run, sorted by name. Every setting is then reported on the other 14 corridor runs and on the bottleneck runs, which took no part in the choice.

## Results

### Bottleneck

![Specific flow through the bottleneck by width](microsim_validation/bottleneck_flow.png)

Specific flow, in people a second per metre, with the last crossing in seconds:

| Width | Experiment | Microsimulation's settings | Free speed, 0.5 s gap (chosen) | Free speed, 0.25 s gap |
|---|---|---|---|---|
| 2.4 m | 2.53 (62 s) | 1.09 (142 s) | 1.79 (87 s) | 2.64 (60 s) |
| 3.0 m | 2.38 (53 s) | 1.04 (124 s) | 1.75 (74 s) | 2.62 (51 s) |
| 3.6 m | 2.49 (43 s) | 0.99 (115 s) | 1.72 (66 s) | 2.57 (46 s) |
| 4.4 m | 2.47 (38 s) | 0.86 (107 s) | 1.63 (60 s) | 2.43 (42 s) |
| 5.0 m | 2.77 (31 s) | 0.80 (103 s) | 1.42 (60 s) | 2.25 (39 s) |

At the microsimulation's settings, specific flow is 0.29 to 0.43 of the experiments'. Raising only the desired speed changes nothing here (0.82 to 1.09), because the flow at a gap is set by the headway, not by how fast people want to walk. In the model the flow also falls a little as the gap widens, while the experiments' doesn't.

### Corridor

![Mean speed against density in the corridor](microsim_validation/corridor_speed_density.png)

Mean speed in m/s by density band, over all 29 runs ([corridor_speed_density.csv](microsim_validation/corridor_speed_density.csv)):

| People per m² | Experiment | Microsimulation's settings | Free speed, 0.5 s gap (chosen) |
|---|---|---|---|
| 0 to 0.5 | 1.40 | 1.13 | 1.42 |
| 0.5 to 1 | 1.39 | 1.13 | 1.42 |
| 1 to 1.5 | 1.15 | 0.91 | 1.32 |
| 1.5 to 2 | 0.89 | 0.55 | 1.06 |
| 2 to 2.5 | 0.59 | 0.33 | 0.55 |
| 2.5 to 3 | 0.41 | 0.23 | 0.37 |
| 3 to 3.5 | 0.30 | 0.15 | 0.30 |
| 3.5 to 4 | 0.22 | 0.12 | 0.24 |

At the microsimulation's settings, people walk about 20% slower than in the experiments at low density, and about half as fast above 2 people per m². With the chosen setting, speed is within about 0.04 m/s from 2 people per m² up. Between 1 and 2 people per m² it is too fast by up to 0.17 m/s: the model keeps its free speed longer before slowing.

Errors in specific flow, people a second per metre, mean absolute over runs ([corridor_flow_errors.csv](microsim_validation/corridor_flow_errors.csv)):

| Setting | Selection runs (15) | Other runs (14) |
|---|---|---|
| Microsimulation's (1.3 m/s, 1 s) | 0.281 | 0.349 |
| Free speed, 1 s gap | 0.286 | 0.327 |
| Free speed, 0.75 s gap | 0.159 | 0.222 |
| **Free speed, 0.5 s gap (chosen)** | **0.075** | **0.097** |
| Free speed, 0.25 s gap | 0.160 | 0.107 |

Clearing time over the experiment's, median over the other 14 runs:

| Setting | All | Exit as wide as the corridor | Narrower exit |
|---|---|---|---|
| Microsimulation's | 1.57 | 1.05 | 1.77 |
| Free speed, 0.5 s gap | 1.01 | 1.00 | 1.20 |
| Free speed, 0.25 s gap | 0.97 | 1.00 | 0.91 |

The corridor and the bottleneck disagree on the best gap: 0.5 s for the corridor, about 0.25 s for the bottleneck. No single time gap matches both, so no value is put forward here.

### Jams and stragglers

Per run, [corridor_runs.csv](microsim_validation/corridor_runs.csv) and [bottleneck_runs.csv](microsim_validation/bottleneck_runs.csv) count:
- the people who crossed;
- any who never got in, because their entry stayed blocked;
- any still walking when the run stopped at 10 minutes.

- **3 m corridor with a 0.8 m exit (`uo-300-300-080`):** jammed at every setting. 103 to 139 of 270 crossed, and 197 to 211 were still inside at 10 minutes. Its flow figures are over the people who got through and shouldn't be read as a flow.
- **1.8 m corridor with a 0.7 m exit (`uo-180-180-070`):** jammed with a time gap of 0.75 s or more at the free speed. 73 to 95 of 148 crossed. With 0.5 s or less, or at the microsimulation's own settings, everyone crossed.
- **Elsewhere:** at most 4 people per run were still walking at the cap, all after crossing the measurement line. No bottleneck run left anyone behind.

## Limits

- **One experiment series per geometry,** with one group of participants on one day in 2009. Crowds at a stadium or station differ in who is in them, what they carry, whether they walk in groups and how well they know the place.
- **The camera view sets where people enter.** People enter where the cameras first see them, not from the waiting area. The model's behaviour upstream of the view isn't tested.
- **Unidirectional flow only.** Counter-flow, crossing flows and turning, all common at Melbourne's approaches, aren't covered. The archive has experiments for those.
- **The walls added to close the geometry** are a judgement from where people walked. They don't change the corridor or the gap.
- **This tests JuPedSim's model at our settings, not our routes or entries.** Whether the walkers send the right people the right way is checked elsewhere ([forecast.md](forecast.md), [route_choice_sdd.md](route_choice_sdd.md)).

## Running it

```
python -m src.ingest.juelich                     # download (about 24 MB)
python -m src.ingest.juelich --parse             # trajectories and runs tables
jps-env/bin/python -m src.simulation.microsim_validation              # about 25 minutes
python -m src.simulation.microsim_validation --figures                # the two figures
```

The JuPedSim environment is the microsimulation's own ([getting_started.md](getting_started.md)). Every sampled density and speed is written to `data/simulation/microsim_validation/` (not tracked). The tables and figures are in `docs/simulation/microsim_validation/`.
