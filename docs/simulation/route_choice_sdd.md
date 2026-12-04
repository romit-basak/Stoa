# Route choice against the Stanford Drone Dataset

The walkers choose routes by one rule: draw noisy shortest paths, then give each route a share that falls with its extra length, `exp(-beta * (L - Lmin) / Lmin)` with beta = 3 (`walkers.sample_routes` and `walkers.route_shape`; `configs/simulation.yaml`). Melbourne's sensors can't test that rule, because none of them sits on a lawn, a plaza or an informal path ([gaps_and_changes.md](../pipeline/gaps_and_changes.md), "Surface costs and shortcuts"). This page checks it against people walking across Stanford's campus, shortcuts included.

Code: `src/analysis/sdd_route_choice.py`. Settings: `configs/analysis.yaml`, `sdd_route_choice`. Run it with

```
python -m src.analysis.sdd_route_choice [--tracks data/raw/stanford_drone/tracks.parquet]
```

It takes about 15 minutes on 5 workers; `--report-only` rebuilds the tables and figures from the saved per-trip results. Per-trip results go to `data/analysis/sdd/` (not tracked); the tables and figures below are in `docs/simulation/route_choice_sdd/`.

## The question

Do the routes the walkers would draw between a real origin and destination look like the path the person actually took? Three parts:

1. Shape: does the observed path run close to the model's routes, closer than to a straight line or the single shortest path?
2. Spread: is the observed detour (path length over the shortest walkable length) a typical draw from the model's detours, or does it sit at one end? If beta = 3 and the noise were right, it would be typical.
3. Shortcuts: do people leave the busy paths more often than the model's routes do?

## Data and licence limits

The [Stanford Drone Dataset](../data_cards/stanford_drone.md) (Robicquet et al., ECCV 2016) films eight scenes on Stanford's campus from above. It is CC BY-NC-SA 3.0, so it is used here for validation only (CLAUDE.md core rule 5), and nothing is fitted to it. The route rule's settings are read from the walkers' config (`melbourne_park`: 20 draws, noise 0.6, beta 3), and no other beta was run. The few method settings below (cell size, smoothing, thresholds) were fixed in the config and committed before any headline number was computed. The only data-led choices were made on coverage checks, not on route-choice results, and are listed under "Changes from the plan".

What the data is:

- 60 videos, 5,232 pedestrian tracks, box centres in pixels. No scale and no georeferencing, so everything here is in pixels and grid cells.
- 98.4% of positions are interpolated between key frames (median 38 frames apart). That is good enough for paths but not for speeds.
- Rows marked `lost` (off screen) are dropped.

## Method

Split. Each video is split in time: one-minute blocks (1,800 frames) alternate between halves A and B, and a track goes with the block of its first frame in view. No track is in both halves. One half builds the walkable space and the other half's pedestrians are the test trips; then the halves swap (two folds), so every trip is tested once against a walkable space it took no part in.

Walkable space. The build half's tracks of every class (pedestrians, cyclists, skaters, carts, cars) are rasterised onto an 8 px grid. A cell visited by at least one track is walkable, and the result is dilated by one cell. Cells are joined 8-connected, with diagonal edges weighing √2. Main paths are the busiest half of visited cells by track count, dilated the same way.

Trips. A test-half pedestrian track is a trip if its straight-line displacement is at least 25% of the frame's diagonal. Positions are smoothed with a half-second centred moving average and rasterised to a chain of cells. Each chain is made taut: a cell is dropped when the cells either side of it already touch, which removes the extra length that rasterising and box jitter add. A trip is dropped as outside the walkable space if its first or last cell is more than 3 cells from it, or if more than 20% of its cells are off it. Otherwise its origin and destination snap to the nearest walkable cell.

Model. `walkers.sample_routes` draws up to 20 distinct noisy shortest paths on the grid graph, and `walkers.route_shape` gives their shares with beta = 3. Before the draw, the graph is cut to the cells any route could use (a route is at most 1.6 times the shortest length when each edge's cost is its length times 1 to 1.6), so the routes that can be drawn are the same. The draw is repeated with seeds 7, 11 and 23 (each combined with the trip's number) and every model metric is the mean over the three.

Baselines: the straight line between the snapped origin and destination, and the single shortest walkable path.

Metrics per trip:

- Detour ratio: path length over the shortest walkable path length, both counted in grid steps (1 or √2). A straight walk with nothing in the way scores 1. The model's routes are measured the same way, after the same taut step.
- Overlap: the share of the observed path's cells that lie within 3 cells (24 px) of a route. For the model it is weighted by route share.
- PIT: where the observed detour falls in the model's detour distribution (the routes' detours weighted by share), with ties split at random. If the model were calibrated, the PIT values over all trips would be flat between 0 and 1.
- Shortcut: a path takes a shortcut if at least 20% of its length is off the main paths. For the model this is the share-weighted chance.

Each summary has a 90% bootstrap interval over trips (2,000 resamples).

## Results

Of 2,130 trips, 1,492 were scored. 581 (27%) fell outside the walkable space, 47 came from a video half with no tracks to build from (videos shorter than a minute, and all of `quad`), and 10 had no walkable path between their ends.

| Outcome | Trips |
|---|---|
| Scored | 1,492 |
| Outside the walkable space | 581 |
| Build half empty | 47 |
| No walkable path between the ends | 10 |

### All trips

Estimates with 90% bootstrap intervals over trips.

| Metric | Estimate (90% interval) |
|---|---|
| Observed detour, median | 1.035 (1.033 to 1.036) |
| Observed detour, mean | 1.117 (1.102 to 1.131) |
| Observed detour, 90th percentile | 1.193 (1.165 to 1.225) |
| Observed detours over 1.1 | 18.0% (16.3 to 19.6) |
| Observed detour in pixels from the smoothed track (a check on the grid measure), median | 1.039 (1.035 to 1.044) |
| Model detour (share-weighted), median | 1.024 (1.023 to 1.025) |
| Model detour (unweighted mean of the drawn routes), median | 1.024 (1.023 to 1.026) |
| Longest drawn route's detour, median | 1.043 (1.041 to 1.044) |
| Overlap: model | 0.628 (0.618 to 0.638) |
| Overlap: shortest walkable path | 0.641 (0.629 to 0.655) |
| Overlap: straight line | 0.551 (0.536 to 0.567) |
| Overlap: model minus shortest path | -0.013 (-0.023 to -0.004) |
| Overlap: model minus straight line | 0.077 (0.064 to 0.089) |
| PIT below 0.1 (10% if calibrated) | 24.9% (23.1 to 26.7) |
| PIT above 0.9 (10% if calibrated) | 47.8% (45.6 to 49.9) |
| PIT, mean (0.5 if calibrated) | 0.605 (0.586 to 0.623) |
| Observed detour below every drawn route | 16.1% (14.6 to 17.5) |
| Observed detour above every drawn route | 43.0% (41.0 to 45.0) |
| Trips taking a shortcut: observed | 51.4% (49.3 to 53.6) |
| Trips taking a shortcut: model | 57.2% (55.5 to 58.8) |
| Trips taking a shortcut: shortest path | 63.6% (61.5 to 65.5) |
| Trips taking a shortcut: straight line | 70.5% (68.6 to 72.4) |
| Shortcut share, observed minus model | -5.8 points (-7.5 to -4.0) |
| Share of length off the main paths: observed | 25.5% (24.6 to 26.5) |
| Share of length off the main paths: model | 27.8% (27.0 to 28.7) |

### By scene

| Scene | Trips | Observed detour, median | Overlap: model | Overlap: shortest path | Overlap: straight line | PIT < 0.1 | PIT > 0.9 | Shortcut: observed | Shortcut: model |
|---|---|---|---|---|---|---|---|---|---|
| bookstore | 250 | 1.029 | 0.615 | 0.551 | 0.471 | 16% | 49% | 58% | 59% |
| coupa | 37 | 1.010 | 0.617 | 0.641 | 0.655 | 57% | 27% | 100% | 99% |
| deathCircle | 182 | 1.045 | 0.524 | 0.473 | 0.414 | 5% | 68% | 65% | 73% |
| gates | 82 | 1.040 | 0.514 | 0.524 | 0.391 | 21% | 62% | 68% | 76% |
| hyang | 532 | 1.038 | 0.662 | 0.712 | 0.566 | 28% | 48% | 33% | 47% |
| little | 59 | 1.025 | 0.604 | 0.608 | 0.571 | 39% | 34% | 69% | 75% |
| nexus | 350 | 1.032 | 0.671 | 0.720 | 0.681 | 32% | 37% | 55% | 51% |
| all | 1,492 | 1.035 | 0.628 | 0.641 | 0.551 | 25% | 48% | 51% | 57% |

Intervals per scene are in `route_choice_sdd/summary.csv`. `coupa` and `little` have few trips, so read their rows loosely.

![Two trips with the observed path, the model's routes and the shortest walkable path](route_choice_sdd/example_routes.png)

The left trip is the one nearest the median overlap in the video and fold with most trips. The person walks up the outer edge of the path and around the corner, while the model's routes and the shortest path cut it. The right trip spends the most length off the main paths in the same video. Here, as in many trips, "off the main paths" means walking along the edge of a path rather than across a lawn.

![Cumulative share of trips by detour ratio, observed and model](route_choice_sdd/detour_ratio.png)

![PIT histogram](route_choice_sdd/pit.png)

### What the results say

Shape. The model's routes run closer to the observed path than a straight line does (0.63 against 0.55 of the observed cells within 24 px), so the walkable space and the route search matter. They don't beat the single shortest walkable path, which does slightly better (0.64). The model wins at `bookstore` and `deathCircle` and loses at `hyang` and `nexus`. The noise mostly adds small zigzags around the shortest path.

Spread and beta = 3. The model is not calibrated: 48% of trips sit above the 90th percentile of the model's detours and 25% below the 10th, against 10% each if it were. People's detours have a long tail (18% walk more than 10% further than the shortest walkable path), while the model's routes stay within about 4% of it. The route set causes this, and beta can't fix it:

- The drawn routes all stay close to the shortest path. The median trip's shortest and longest drawn routes are 1.008 and 1.043 times the shortest path. With beta = 3, a route 3.5% longer than the shortest drawn one keeps about 90% of its weight (exp(-3 x 0.035)), so the shares are close to equal. The share-weighted and unweighted median detours differ by less than 0.001.
- 43% of observed detours are longer than every drawn route and 16% are shorter than every drawn route. For those 59% of trips, no value of beta could make the observed detour a typical draw, because beta only reweights the routes that were drawn.

So this data neither supports nor rejects beta = 3. It does show that per-edge noise of 0.6 on a fine grid gives too narrow a spread of routes. The likely reason is that each route crosses a hundred or more small edges, so the noise averages out and every draw ends up near the shortest path. No other beta was tried, and none should be fitted here (core rule 5).

Shortcuts. People stay on the busy paths more than the model does. 51% of observed trips spend at least 20% of their length off the main paths, against 57% of the model's routes and 64% of single shortest paths. The model treats every walkable cell the same, so its routes cut across anything that someone, at some point, walked on. People keep to the trodden lines, and their median path is 3.5% longer than the shortest walkable one. The literal main-path definition gives the same ordering (observed 72%, model 79%, shortest path 82%).

## What this means for Stoa

- Walkers and forecast mode on street graphs. In Melbourne the walkers route on OSM segments, where alternatives differ by whole blocks, so the drawn routes can differ more in length and beta has more to act on. This check doesn't test that setting directly. What carries over is that on campus people's routes were close to shortest (median 3.5% extra), with a long tail the rule doesn't produce.
- Open space (NEU campus, a terrain grid). If lawns and plazas become a grid (the Tier 2 terrain-grid builder), per-edge noise won't give a realistic spread of routes. Noise drawn per route or on larger patches might, and it should be designed and set without this data.
- Leaving the paths. The rule needs a cost for leaving trodden paths. Without one, its routes on this campus left the busy paths more often than people did. That cost has to come from elsewhere, such as the energy-cost priors or the desire-path imagery study in [gaps_and_changes.md](../pipeline/gaps_and_changes.md), "Surface costs and shortcuts". This check can then test it.
- Nothing here changes `configs/simulation.yaml`. The forecast mode's own validation against Marvel Stadium counts ([forecast.md](forecast.md)) stays the test of its settings.

## Changes from the plan

1. Split by time within each video instead of by video. The plan was to build the walkable space from half of each scene's videos and test on the other half. But the videos of a scene were filmed from different spots. Grouping them into views that line up without shifting (`views` in the config) gives 40 views from 60 videos, and 28 of those views have only one video, so only 32 videos could be used. Where a split by video is possible, the walkable space from one half covers a median 69% of the other half's pedestrian positions (lowest 13%). The time split covers a median 80% and uses every video. `route_choice_sdd/video_split_check.csv` has the numbers. The time split keeps the point of the plan, that no tested track helped build the walkable space, but the space comes from other minutes of the same video.
2. One track is enough to make a cell walkable (the plan left `k` open). With two, coverage of the test half's pedestrian positions fell by 10 to 50 percentage points in the busy videos checked, and the positions lost are the off-path walks this check is about. This was chosen on coverage, before any route-choice result.
3. Main paths are the busiest half of visited cells, dilated. The plan said the busiest half of walkable cells. But dilation adds a ring of cells with a count of zero around every path (44% of the walkable cells in the median video fold), so walking along a path's edge counted as leaving it. The literal version is still reported (above).
4. Two folds: each half builds once and is tested once, so every trip is used.
5. Lengths are counted in grid steps on taut chains, so the observed path and the model's routes are measured the same way and a straight walk scores 1.
6. The search is cut to the cells any route could use. This makes the run fast and doesn't change which routes can be drawn. `walkers.sample_routes` and `route_shape` are used unchanged.

## Limits

- The dataset has no scale, so everything is in pixels and the scenes can't be compared by size.
- It is one campus, with wide, busy paths and many cyclists. NEU's campus and Melbourne's CBD may behave differently.
- Only what the drone sees is used. Origins and destinations are where people entered and left the frame, not where their trips began and ended.
- 98.4% of positions are straight lines between key frames, so small turns between key frames are lost.
- The walkable space is learned from other minutes of the same video, from tracks of every class, with no surface or slope. It is generous: a lawn one person crossed counts as walkable.
- 27% of trips were dropped as outside the walkable space. Those are likely the rarer off-path walks, so the shortcut shares describe trips that stayed inside the learned space.
- On 8 px cells, detours are measured to about 2%; the smoothed-track check (1.039 against 1.035) agrees within that.
- Overlap depends on the 3-cell radius, and a trip along a wide path can overlap any route on it.
- The long tail of observed detours includes people who stopped, turned back or wandered. The trip filter (25% of the frame diagonal) doesn't remove them, and the model isn't meant to produce them.
