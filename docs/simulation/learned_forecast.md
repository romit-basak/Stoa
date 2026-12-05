# Learned event forecast

The forecast mode ([forecast.md](forecast.md)) spreads a crowd over routes by rules that are assumed, then checked against AFL games. This page tests the other way round: learn from Melbourne's counts how much extra traffic an event crowd puts on nearby sensors, hour by hour, and when it passes within the hour, then test that on a venue the model never saw.

Code: `src/simulation/event_excess.py` (the hourly layer and the command line) and `src/simulation/event_shape.py` (the minute layer). Settings: `configs/simulation.yaml`, `event_excess`. Outputs: `data/simulation/event_excess/` (not tracked).

```
python -m src.simulation.event_excess hourly --model-uri <rich variant folder> [--keep-clashes]
python -m src.simulation.event_excess minute
```

The hourly layer's prior comes from `forecast_validate --shares frozen` (forecast.md, "Second venue"), which writes the forecast mode's walkers per 10,000 attendees per sensor and minute; run that first for both venues at 1 km.

Nothing here is wired into the agent's tools. It is planning guidance, never a crowd-safety assessment (core rule 7).

## Hourly layer: how much extra traffic

**Rows.** For every AFL game at Marvel Stadium (Docklands) or the MCG from 2009 to 2026 with a published attendance (759 and 852 games), one row per sensor within 1 km walking distance of the venue and clock hour, from 3 hours before the start to 2 hours after the end. A game ends 3 hours after its start (no end times are published). The scoring window is the same as `forecast_validate`'s: 2 hours before the start to 1 hour after the end.

- 872 of the 1,611 games have a game at the other venue within their window (often a Saturday with games at both). Their crowds share streets and stations, so they are left out. A check that keeps them is below.
- A row needs an observed count and a usual count. After both rules, 216 Marvel games (27 sensors) and 309 MCG games (8 sensors) remain, with 22,635 sensor-hours in the scoring window.

**Usual count.** The median count of the same sensor and local hour on the nearest 4 same-weekday dates within 5 weeks, nearest first, skipping any day with an AFL game at either venue or an event in `configs/events.yaml`, and needing at least 2 such dates. In the AFL season most weekends have a game at one of the two venues, so many rows rest on 2 or 3 dates (4 dates for 64% of rows, 3 for 21%, 2 for 15%). It is not the flow model, which was trained on these game days.

**Target.** Observed less usual, per 10,000 attendees. The prediction is the usual count plus the predicted extra times the attendance over 10,000.

**Features.** Only ones any venue has (core rule 9): walking distance along the routing graph from the sensor's segment to the nearest gate; hours from the start and to the end (at the middle of the hour); log attendance; start hour; weekend; rain and temperature from the hourly table; four portable network metrics of the segment (`met_betweenness_lw_800`, `ang_integration_800`, `ang_choice_norm_800`, `met_reach_len_400`); the segment's distance to the nearest rail station and tram stop; and the log of the usual count. No sensor IDs, venue IDs, coordinates, months or dates. The hybrid variant adds the forecast mode's own walkers per 10,000 attendees at that sensor and hour, from one frozen forecast per venue (Part 1's settings, mean of route seeds 7, 11 and 23; Marvel with its median measured train split, the MCG with stations by distance). This is the prior.

**Model.** LightGBM with Huber loss (L1 was planned, but LightGBM does not allow monotone constraints with L1; this was changed before any model was fitted), small trees, seeds 7, 11 and 23. It is monotone: more attendance or more walkers never lowers the prediction, and a sensor further from a gate never gets more.

**Tests**, both set in config before any score was computed:
- Venue holdout, the main test. Train on all of one venue's games, score all of the other's. The variant (learned or hybrid) is chosen by 5-fold cross-validation on the training venue alone, folds grouped by season, mean over the seeds.
- Within venue. Train on a venue's games before 2025, score its games from 2025 on.

**Pass rule.** In both holdout directions, the chosen variant's log MAE (mean over the seeds) on the held-out venue is below the forecast mode's unscaled log MAE (the flow model with its event features off, plus the walkers).

### Results

Log MAE on the hourly counts in the scoring window, on identical rows, learned variants as means over seeds 7, 11 and 23 (seed range in brackets). "Correlation" is between the predicted and observed extra over the usual count. The flow model was trained on these sensors and game days, so its row is an in-sample bar, not a competitor.

Venue holdout:

| Method | Train Marvel, test MCG | Correlation | Train MCG, test Marvel | Correlation |
|---|---|---|---|---|
| Usual count only | 1.098 | | 0.463 | |
| Forecast mode, unscaled (flow model, event features off, plus walkers) | 0.757 | 0.48 | 0.432 | 0.64 |
| Usual count plus walkers | 0.860 | 0.50 | 0.433 | 0.60 |
| Learned, no walkers | 0.910 (0.909 to 0.912), chosen | 0.49 | 0.478 (0.468 to 0.488) | 0.27 |
| Hybrid, with walkers | 0.881 (0.874 to 0.888) | 0.58 | 0.491 (0.489 to 0.492), chosen | 0.29 |
| Flow model as it is (in-sample) | 0.602 | 0.79 | 0.351 | 0.75 |
| Sensor-hours | 5,270 | | 17,365 | |

Cross-validation on the training venue chose the learned variant at Marvel (0.327 against 0.333) and the hybrid at the MCG (0.643 against 0.662).

**Verdict: failed in both directions.** The chosen variant scores 0.910 against the forecast mode's 0.757 at the MCG, and 0.491 against 0.432 at Marvel. The other variant would also have failed (0.881 and 0.478). Every seed fails.

Within venue (games before 2025 train, games from 2025 on scored):

| Method | Marvel (6,255 sensor-hours) | MCG (2,043) |
|---|---|---|
| Usual count only | 0.388 | 1.190 |
| Forecast mode, unscaled | 0.353 | 0.780 |
| Usual count plus walkers | 0.367 | 0.913 |
| Learned, no walkers | 0.371 (0.365 to 0.376) | 0.805 (0.792 to 0.816) |
| Hybrid, with walkers | 0.332 (0.329 to 0.336) | 0.784 (0.774 to 0.790) |
| Flow model as it is (in-sample) | 0.346 | 0.676 |

Within Marvel the hybrid beats the forecast mode (0.332 against 0.353) and even the in-sample flow model (0.346). Within the MCG it is about level with the forecast mode (0.784 against 0.780).

### Why it doesn't transfer

Extra traffic an hour at each sensor, observed and predicted, means over the held-out venue's scoring window (selected sensors; full table in `by_sensor.csv`):

| Test venue | Sensor | Observed extra | Forecast mode (flow background plus walkers, less usual) | Walkers alone | Learned | Hybrid |
|---|---|---|---|---|---|---|
| MCG | 7 (Birrarung Marr) | 1,379 | 256 | 126 | 247 | 172 |
| MCG | 161 (Birrarung Marr) | 987 | 242 | 100 | 145 | 129 |
| MCG | 136 (towards Federation Square) | 916 | 207 | 129 | 124 | 120 |
| MCG | 117 (Flinders Street) | 215 | 3 | 0 | 115 | 58 |
| MCG | 123 (Batman Avenue bridge) | 31 | 6 | 0 | 250 | 98 |
| Marvel | 57 (Bourke Street bridge) | 2,380 | 4,698 | 4,563 | 219 | 399 |
| Marvel | 58 (Bourke Street) | 372 | 584 | 585 | 109 | 391 |
| Marvel | 135 (Southern Cross, Bourke Street) | 297 | 50 | 6 | 100 | 77 |
| Marvel | 12 | 237 | 103 | 138 | 237 | 376 |
| Marvel | 13 | 0 | 85 | 70 | 58 | 249 |
| Marvel | 182 (King Street) | 24 | 93 | 92 | 102 | 288 |

- The learned model spreads the crowd evenly. Trained on one venue, it gives most sensors at the other venue about 50 to 300 extra an hour, whether or not they are on the crowd's way. It cannot see which streets lead to the stations: gate distance and network metrics don't say that, and within one venue they act as a fingerprint of each sensor, which is why the within-venue test goes well and the holdout doesn't.
- The MCG's crowd mostly walks the river path to Federation Square and Flinders Street (7, 161, 136, about 900 to 1,400 extra an hour), and Marvel's crosses the Bourke Street bridge (57). Neither the learned model nor the walkers get the MCG's river path right. The walkers do send Marvel's crowd over the bridge, about twice too many, and the Marvel-trained correlation shows the hybrid ranks MCG hours a little better than the forecast mode (0.58 against 0.48), though its errors are larger.
- Part of the gap is the baseline. The forecast mode adds its walkers to the flow model's background with the event features off; the learned model adds its extra to the median usual count. At the MCG the median is worse (1.098 against 0.871 for the flow background alone on the same rows), partly because the flow model has seen these game days. Against "usual count plus walkers", which shares the learned model's baseline, the learned variants still lose in both directions (0.910 and 0.881 against 0.860; 0.478 and 0.491 against 0.433).
- Two venues are one example each way. A model that has to learn where a crowd goes from street geometry alone needs many venues, or a prior that already puts the crowd on the right streets.

**Check: keeping the overlapping games** (`--keep-clashes`, run after the verdict). With the 872 overlapping games back in, the picture is the same: train Marvel, test MCG, learned (chosen) 0.836 against 0.685 for the forecast mode; train MCG, test Marvel, hybrid (chosen) 0.463 against 0.405. Within Marvel the hybrid is level with the forecast mode (0.334 against 0.335).

## Minute layer: when within the hour

**Data.** The per-minute archive, 25 October to 30 November 2026 (12 November missing), summed into 5-minute blocks. 57 sensors publish one row per 5 minutes labelled by the block's start, and 8 sensors never publish minutes :00 to :04 (`src/features/minute_profiles.py`); the lead sensors here are none of those 8, and 5-minute blocks suit both kinds.

**Nights and lead sensors.** Rod Laver Arena concerts on 25 to 29 October, 2 November and 13 and 14 November (sensors 161 and 136); Marvel Stadium on 14 November (Foo Fighters) and 27 and 28 November (Harry Styles) (sensors 135, 58, 9, 10, 77 and 164); the MCG T20 International on 21 November (161 and 136). The end is the listed end where there is one (Harry Styles, 22:45), else the venue's curfew (Foo Fighters, 23:00), else the listed duration (the T20, 3.5 hours). Rod Laver Arena publishes no end, so it is assumed to be 3 hours after the start. That assumption is weak: the observed exit peaks at 161 run from 22:25 to 23:15 ([observed_egress.md](observed_egress.md)).

**Shape.** Each block's extra is the observed count less a usual count, floored at 0. The usual count is a quantile of the same sensor and clock block on the archive's other same-weekday dates with no listed event at the area's venues: the median at Marvel, the 25th percentile at Melbourne Park and the MCG, whose sensors see unlisted events most weeks. Each night's extra is divided by its total over the window, so shapes add up to 1: arrivals from 3 hours before the start to 90 minutes after, departures from 30 minutes before the end to 90 minutes after. Concerts publish no headcount, so only shapes are compared, never volumes.

**Learned shape.** For each night, the mean of the other nights' shapes by minutes from the start or end (leave one event out): over all other nights, over other venues' nights only, and over the same venue's other nights. It is compared with the forecast mode's beta curves (`forecast.arrival` and `forecast.departure`, shifted by the walk from the venue at 1.3 m/s).

Mean over each venue's nights and lead sensors. "Distance" is half the summed absolute difference between the predicted and observed shapes (0 is the same shape, 1 no overlap); "peak offset" is the mean absolute gap between the predicted and observed busiest block.

| Venue | Phase | Curves | Learned, other nights: distance / correlation / peak offset | Learned, same venue: distance / correlation / peak offset | Forecast mode: distance / correlation / peak offset |
|---|---|---|---|---|---|
| Marvel | arrive | 18 | 0.33 / 0.30 / 63 min | 0.29 / 0.51 / 58 min | 0.57 / 0.07 / 68 min |
| Marvel | depart | 18 | 0.34 / 0.73 / 6 min | 0.32 / 0.73 / 6 min | 0.30 / 0.74 / 10 min |
| Rod Laver Arena | arrive | 16 | 0.41 / 0.34 / 27 min | 0.39 / 0.41 / 27 min | 0.48 / 0.39 / 29 min |
| Rod Laver Arena | depart | 16 | 0.61 / 0.28 / 12 min | 0.69 / 0.14 / 17 min | 0.62 / 0.23 / 15 min |
| MCG (one night) | arrive | 2 | 0.25 / 0.64 / 13 min | | 0.27 / 0.88 / 5 min |
| MCG (one night) | depart | 2 | 0.40 / 0.64 / 5 min | | 0.36 / 0.75 / 0 min |

- Arrivals: the learned shapes are closer than the forecast mode's curve at Marvel and Rod Laver Arena. Concert crowds arrive over a longer spell than the curve's last-hour rush (gates at 17:00 and headliners at 20:00 at Marvel). At the MCG's one night the curve is better.
- Departures: the learned shapes are no better than the curve. At Marvel the curve's distance is 0.30 against 0.32 to 0.34; at Rod Laver Arena neither works, because its end time is assumed and the real ends vary by 50 minutes.
- Other venues' nights alone give worse arrival shapes than the same venue's other nights, so the arrival shape is partly venue- or event-specific.

### 5-minute counts against the walkers and JuPedSim

At the lead sensor on the nights with saved runs (src/simulation/walkers.py and microsim.py): the usual count plus the night's observed extra spread by each shape, against the observed 5-minute counts over the walkers' window. The observed extra is given, so this tests timing only. "Per hour" spreads each clock hour's observed extra within that hour, which is how an hourly forecast and a within-hour shape combine; the walkers were fitted to the same night's hourly counts, so this is the fair comparison. Mean absolute error in people per 5 minutes, then correlation with the observed counts.

| Night, sensor | Learned, other nights (per hour) | Learned, same venue (per hour) | Forecast mode curve (per hour) | Walkers | JuPedSim |
|---|---|---|---|---|---|
| 27 Oct, 161 | 33.9 / 0.91 | 52.1 / 0.66 | 22.8 / 0.94 | 42.7 / 0.86 | 42.6 / 0.86 |
| 14 Nov, 135 | 75.8 / 0.80 | 82.9 / 0.79 | 48.2 / 0.93 | 52.6 / 0.89 | 52.7 / 0.89 |
| 27 Nov, 135 | 64.6 / 0.78 | 69.3 / 0.74 | 61.2 / 0.79 | 22.2 / 0.98 | 22.2 / 0.98 |
| 28 Nov, 135 | 78.5 / 0.88 | 50.3 / 0.95 | 69.3 / 0.91 | 84.3 / 0.83 | 84.7 / 0.83 |

Spread over the whole window instead of per hour, every shape does worse (for example 76.7 and 89.9 for the learned shape on 27 October and 14 November), which shows how much of the timing an hourly total already carries.

- No shape wins every night. The learned shapes beat the walkers on 27 October and 28 November and lose on 14 and 27 November. Given the hourly totals, the forecast mode's simple curve is the best of all on 27 October and 14 November.
- JuPedSim matches the walkers block for block, as before: crowding in the corridor moves no one into another block.
- The walkers' timing at 135 comes from the other Marvel nights' observed exits, and at 161 from a profile built from the same archive, tested night included (observed_egress.md), so neither is independent of the counts it is compared with.
- No event in the archive has a published headcount: the AFL season ends in September. So the full chain, learned hourly volume times learned shape, can't be scored on 5-minute counts. These tables give the hourly extra from the counts themselves.

## What is learned and what is assumed

| Part | Learned from counts | Assumed |
|---|---|---|
| Extra traffic per sensor-hour | Learned from AFL games at two venues | The usual count's rule, a 3-hour game, the features chosen |
| Walkers prior | | All of the forecast mode's rules (forecast.md), frozen at Marvel's settings |
| Within-hour shape | Mean of other event nights' shapes | Rod Laver Arena's end time (start plus 3 hours), the windows |
| Forecast mode curves | | Beta curves and their parameters |

## Limits

- Headcounts come only from AFL games, so the hourly layer knows nothing about concerts, cricket or other events, and only two venues. The venue holdout is one example in each direction.
- The usual count is a median of up to 4 dates, often 2 or 3, because most AFL-season weekends have a game somewhere. Unlisted events on those dates go into the usual count.
- Games overlapping a game at the other venue (more than half of them) are left out of the main test.
- The minute archive is 5 weeks long with 12 event nights at three venues, and the MCG has one night.
- The flow model was trained on the same days, so it is not an independent comparison, and the forecast mode's background uses it.
- Result: the learned model does not transfer to an unseen venue and should not be used for one. Within a venue with years of counts, the hybrid matches or beats the forecast mode. Planning guidance only, never a crowd-safety assessment (core rule 7).
