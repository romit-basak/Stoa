# Melbourne store siting: six CBD frontages compared

A store owner picks between candidate shopfronts in Melbourne's CBD. For each one, Stoa gives the predicted pass-by on the street it fronts and its exposure: how many walkers nearby have it in view ahead of them. This study runs six contrasting frontages through `POST /storefronts/compare` for one week, checks how the ranking holds up when the exposure settings change, and checks pass-by against counts where a candidate stands at a sensor.

Exposure is **visible impressions, not predicted customers** (CLAUDE.md core rule 8). Melbourne's sensors count people walking past and never store visits, so the step from "seen" to "came in" can't be tested with this data. Pass-by is not walk-in either: the share who enter depends on the store. And a store changes the traffic around it, since shops open where people already walk (the amenity caveat). The method is in [docs/viewshed/storefront_exposure.md](../viewshed/storefront_exposure.md) and the API in [docs/api/storefronts.md](../api/storefronts.md).


The Explore page now serves a wider area (`melbourne_cbd_carlton`), and a live case study checks store siting against sensors the model never trained on: [melbourne_store_siting_live.md](melbourne_store_siting_live.md). The CBD shopfronts here are unchanged by the wider box, since a face's links reach only 80 m.

## Setup

| | |
|---|---|
| Week | Sunday 8 to Saturday 14 November 2026: archive weather, counts at 98 sensors, no public holiday and no logged event (Melbourne Cup was 3 November) |
| Model | `stoa-flow-rich v4`, the current champion (release `rich-v4_portable-v3_t0a0bad2d`) |
| Visibility | The `melbourne_cbd` links: the Hoddle Grid box, City of Melbourne 2023 footprints on the GA 5 m DEM at 1 m, eyes every 15 m at 1.6 m, face points every 4 m at 3 m, 80 m cutoff |
| Exposure settings | Distance weight halves every 25 m; a face counts when within 60° of straight ahead; direction split measured at count sensors, 0.5 elsewhere |
| Run | `python -m src.viewshed.case_study --config configs/case_studies/melbourne_store_siting.yaml --model-uri <release>/rich --out <dir>` (about 45 s including the sensitivity rebuilds) |

Each candidate's point is a face point on the named frontage, facing the named way, so the request snaps to it exactly (`configs/case_studies/melbourne_store_siting.yaml`).

## Results

| Rank | Candidate | Kind | Fronting segment | Faces | Pass-by per weekday | Pass-by per weekend day | Pass-by, week (80% range) | Exposure, week (range) | Exposure ÷ pass-by | Seen from segments |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Bourke St Mall, north side | main-street mall | Bourke Street Mall (pedestrian) | south | 24.1k | 26.1k | 172.5k (58.0k to 699.2k) | 456.1k (197.0k to 2,132.8k) | 2.64 | 58 |
| 2 | Swanston St, east side at Little Collins St | at a sensor | Swanston St east footway | west | 19.6k | 22.0k | 142.1k (49.1k to 549.5k) | 414.9k (174.9k to 2,218.0k) | 2.92 | 50 |
| 3 | Block Arcade, Collins St entrance | arcade entrance | Block Arcade (footway) | south | 13.9k | 13.6k | 96.9k (32.7k to 253.0k) | 213.6k (76.5k to 956.2k) | 2.20 | 42 |
| 4 | Degraves St, west side | busy lane | Degraves Street (pedestrian) | east | 13.4k | 13.2k | 93.4k (31.0k to 411.1k) | 139.9k (60.0k to 901.0k) | 1.50 | 10 |
| 5 | Little Collins St, north side | side street | Little Collins St north footway | south | 4.6k | 3.4k | 29.6k (10.0k to 132.2k) | 97.9k (41.1k to 870.0k) | 3.31 | 31 |
| 6 | Guildford Lane, south side | quiet lane | Guildford Lane (service) | north | 2.5k | 2.6k | 17.9k (11.9k to 115.0k) | 9.6k (4.0k to 51.8k) | 0.53 | 4 |

Pass-by and exposure rank the six the same way this week. The ratio between them is where visibility adds something:

- **Block Arcade against Degraves St.** Their pass-by is almost equal (96.9k and 93.4k a week), but the arcade entrance gets 1.5 times the exposure. It faces Collins St, so walkers along the Collins St footpath and carriageway see it from up to 80 m away (56 m on average over its links). Degraves is a narrow lane: 10 segments see the frontage, nearly all of them parts of Degraves St itself, from 31 m on average.
- **Little Collins St** has the highest ratio (3.3), mostly for a mechanical reason. OSM draws the street as many short carriageway segments beside the footways, the frontage is in view from most of them, and a walker counts on each segment they walk (see Limits). Its own fronting footway has the second-lowest pass-by of the six.
- **Guildford Lane** is the only frontage with fewer impressions than passers-by (0.53). Four segments see it, and walkers on the lane have the north-facing wall ahead of them only for part of the way.
- **The arcade's pass-by** is the model's prediction for the arcade's own 2 m entrance stub in OSM, not for the Collins St footpath outside. That is the segment the storefront fronts, but a planner may want both.

Weekend days are a little busier than weekdays on the two main-street frontages and flatter elsewhere. Little Collins St drops by a quarter at the weekend.

![Hourly pass-by and exposure for the six candidates, weekdays and weekend](figures/store_siting_curves.png)

The ranges are wide. The model's 80% interval on one segment-hour is already wide (the week's pass-by range runs from about a third of the central value to between 2.6 and 6.4 times it), and the exposure range adds up every linked segment's interval as if their errors moved together. Read the ranking from the central values, and treat close pairs (the mall and Swanston St, the arcade and Degraves St) as near ties.

## Sensitivity

The weekly exposure and its rank (in brackets), with one setting changed at a time. Cutoff and face height rebuild the links (3 to 16 s each); the others reweight the stored eye-level links.

| Setting | Mall | Swanston | Arcade | Degraves | Little Collins | Guildford | Kendall τ vs base |
|---|---|---|---|---|---|---|---|
| Base (80 m, 3 m, 60°, 25 m, measured split) | 456.1k (1) | 414.9k (2) | 213.6k (3) | 139.9k (4) | 97.9k (5) | 9.6k (6) | 1.00 |
| Cutoff 40 m | 229.1k (1) | 192.0k (2) | 117.2k (4) | 132.2k (3) | 59.8k (5) | 5.7k (6) | 0.87 |
| Cutoff 120 m | 482.7k (1) | 463.8k (2) | 238.8k (3) | 139.9k (4) | 113.1k (5) | 9.8k (6) | 1.00 |
| Face height 2 m | 456.1k (1) | 414.9k (2) | 213.6k (3) | 139.9k (4) | 97.9k (5) | 9.6k (6) | 1.00 |
| Face height 5 m | 456.1k (1) | 414.9k (2) | 213.6k (3) | 139.9k (4) | 97.9k (5) | 9.6k (6) | 1.00 |
| Cone 45° | 341.5k (1) | 330.1k (2) | 203.0k (3) | 139.9k (4) | 94.6k (5) | 9.6k (6) | 1.00 |
| Cone 90° | 732.6k (2) | 864.5k (1) | 379.7k (3) | 180.4k (4) | 174.3k (5) | 10.0k (6) | 0.87 |
| Direction ignored | 1,471.2k (2) | 1,725.1k (1) | 760.6k (3) | 360.8k (4) | 348.5k (5) | 20.1k (6) | 0.87 |
| Half distance 10 m | 112.0k (1) | 80.6k (2) | 69.7k (3) | 62.9k (4) | 29.3k (5) | 2.7k (6) | 1.00 |
| Half distance 50 m | 805.8k (1) | 771.0k (2) | 378.2k (3) | 193.4k (4) | 171.5k (5) | 17.6k (6) | 1.00 |
| No distance discount | 1,496.3k (2) | 1,498.7k (1) | 741.6k (3) | 279.8k (5) | 328.9k (4) | 35.4k (6) | 0.73 |
| Even split everywhere | 459.1k (1) | 412.9k (2) | 214.2k (3) | 139.9k (4) | 97.9k (5) | 9.6k (6) | 1.00 |

- **The levels move a lot; the order mostly doesn't.** Totals move by up to about five times either way from the base, so an exposure number means something only next to others computed with the same settings. The ranking keeps the same top two, the same middle group and the same bottom in every row.
- **The top two swap** when side and rear views count (a 90° cone, or no direction weight) or when distance doesn't matter. Swanston St is seen by more walkers who have it beside or behind them, the mall by more who face it. The gap between them is under 20% in every setting except a 10 m half distance (39%), so the two are a close call.
- **Arcade and Degraves swap at a 40 m cutoff.** Degraves is seen mostly from close by, so a 40 m cutoff costs it 5% of its exposure and costs the arcade, seen along Collins St, 45%.
- **Face height between 2 and 5 m changes nothing for these six.** They keep exactly the same links at 2, 3 and 5 m, so whatever blocks their sight lines is taller than 5 m. Across the whole CBD the change is small: 822,390 visible eye-face pairs at 2 m, 833,558 at 3 m and 854,808 at 5 m. It matters where sight lines cross low buildings.
- **The measured direction split barely matters here.** Of the 58 segments that see the mall frontage, 3 have a sensor with a measured split. The mall sensor's split is close to even (median 0.50 by hour); Swanston St's sensor leans 0.38 to 0.62, but with an even split everywhere that frontage's exposure moves by under 1%.

## Sensor check

Two candidates front a segment with a count sensor. Predicted pass-by against the counts that week:

| Candidate | Sensor | Counted, week | Predicted, week | Predicted ÷ counted | Hourly correlation (log) | Counts inside the 80% range |
|---|---|---|---|---|---|---|
| Bourke St Mall, north side | 1, Bourke Street Mall (North) | 185,338 | 172,524 | 0.93 | 0.988 | 168 of 168 hours |
| Swanston St, east side at Little Collins St | 45, Little Collins St-Swanston St (East) | 146,424 | 142,143 | 0.97 | 0.983 | 168 of 168 hours |

![Predicted and counted pedestrians per hour at the two sensors](figures/store_siting_sensor_check.png)

By day, the mall's prediction is 5 to 12% under the counts on six days, furthest under on Saturday (27,946 predicted, 31,828 counted), and 1% over on Friday. Swanston St is within 11% on six days and 19% over on Sunday 8 November.

This is a consistency check, not an accuracy result. Both sensors are training sensors (the final fit uses every sensor outside the holdout precincts), and the week may fall inside the training window. It shows that the frontage snaps to the right segment and that the API serves the model as trained. Accuracy on sensors the model never saw is in `docs/models/flow_model.md` and the transfer results. That every hour falls inside the 80% range also says the range is generous at these sensors.

## Timings

| Step | Time |
|---|---|
| Links for one block | 1.7 s (0.9 s casting) |
| Links for the CBD (17,477 eyes, 34,203 face points, 1.7M candidate pairs) | 6.9 s (4.3 s casting), Apple GPU via MPS |
| Links rebuilt at 120 m cutoff (more pairs) | 16.2 s |
| Direction splits from four years of counts | about 1 s |
| `POST /storefronts/compare`, 3 candidates for one day, warm | 0.5 to 0.9 s |
| This study, including 11 sensitivity variants | about 45 s |

## Limits

- **Visibility driving visits can't be validated.** The counts are pass-by. Nothing in Stoa's data links being seen to walking in, so exposure ranks frontages by impressions and stops there.
- **Impressions count views per segment walked.** A walker who keeps a frontage in view across three short segments counts on each, so the score depends a little on how OSM splits the street. It is an index for comparing frontages within one site build, not a head count.
- **The weights are assumptions.** Half distance, cone and the even split are chosen, not fitted; the sensitivity table shows what they move.
- **Buildings as mapped, mostly in 2018.** No trees, awnings, verandahs, signs or vehicles. On streets with deep verandahs a 3 m face point is roughly at verandah level, and the real view from across the street may be partly blocked.
- **CBD box only.** The API serves the Hoddle Grid box and refuses a frontage outside it. The build takes seconds, so a wider area is a config change.
- **Inside arcades.** Eyes inside footprints are skipped, so a shopfront inside the Block Arcade gets no exposure; only its street entrances are scored.
- **Scenario edits.** A closure changes pass-by and therefore exposure, but visibility isn't recomputed for new or removed buildings.
- **One week, one model.** Rankings may differ in other seasons or on event days, which this study didn't test.
