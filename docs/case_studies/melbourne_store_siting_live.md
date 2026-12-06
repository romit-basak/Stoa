# A café on Lygon St or in the CBD? Store siting checked against counts the model never saw

This is the live-demo case study for store siting. A planner, or someone choosing a site for a café, compares five shopfronts on the Explore page for the week from Monday 30 November 2026. Stoa predicts how many people walk past each one and how visible each frontage is. Every shopfront stands in front of one of the City of Melbourne's pedestrian counters, so the predictions can be checked against what was counted.

Two things make this a fair test:
- **Three of the shopfronts are on Lygon St, Carlton, at sensors the flow model never trained on.** Sensors 31, 37 and 50 are in the held-out Carlton precinct (`configs/bias.yaml` `holdout_precincts.carlton`).
- **The week starts after the model's data ends.** The deployed rich model (v4) was trained on counts to 29 November 2026. The two CBD shopfronts are at training sensors (1 and 45), so for them this is a check on new days only, and they are reported apart (CLAUDE.md rule 2).

Pass-by and exposure are visible impressions, not customers (rule 8). The counters measure people walking past, never people going in.

Preset: "A café on Lygon St or in the CBD?" on Melbourne's Store siting section. Replay: `/explore?replay=melbourne-store-siting` (script `configs/replays/melbourne_store_siting.yaml`).

## What changed to make it possible

Store siting needs a visibility table for the area (`docs/viewshed/storefront_exposure.md`), and Melbourne's only covered the CBD. The served area is now `melbourne_cbd_carlton` in `configs/viewshed.yaml`: the CBD box with its north edge moved from -37.807 to -37.796, which takes in Lygon St up to Faraday St.
- **Build:** 17.4 s on an Apple M4 (`python -m src.viewshed.links --area melbourne_cbd_carlton`). It produced 68,136 face points and 1,132,286 segment links, against 603,076 links for the CBD alone.
- **Graph:** it used the same pinned OSM graph as the serving release; all 111,465 segment IDs match.
- **Snapping:** each shopfront snapped within 2 m of its sensor's position, onto the segment that sensor is matched to (`sensor_segment_map.parquet`).
- **Release:** the models are the same; only the release's tables changed.

## The shopfronts

| Shopfront | Sensor | Model trained on it? |
|---|---|---|
| Lygon St, west side | 31, Lygon St (West) | No (held out) |
| Lygon St, east side | 37, Lygon St (East) | No (held out) |
| Lygon St at Faraday St | 50, Faraday St-Lygon St (West) | No (held out) |
| Bourke St Mall, north side | 1, Bourke Street Mall (North) | Yes |
| Swanston St at Little Collins St | 45, Little Collins St-Swanston St (East) | Yes |

Sensor positions are from the City of Melbourne's sensor locations table (CC BY 4.0). Sensor 37 moved from 174 to 260 Lygon St on 12 August 2024; its position here is the current one.

## Predicted against counted, Monday 30 November to Saturday 5 December

Counts come from the per-minute feed Stoa archives every 15 minutes (`gs://stoa-dvc-data/minute_feed/`), summed to hours. Sunday 6 December was still in progress when this was run, so the check covers six days (144 hours).

| Shopfront | Predicted | Counted | Predicted ÷ counted | Hourly log correlation | Hours inside the 80% range |
|---|---|---|---|---|---|
| **Held out** | | | | | |
| Lygon St west (31) | 24,396 | 27,621 | 0.88 | 0.87 | 87% |
| Lygon St east (37) | 40,796 | 12,394 | 3.29 | 0.93 | 72% |
| Lygon St at Faraday (50) | 41,937 | 32,774 | 1.28 | 0.94 | 85% |
| **Trained on, new days** | | | | | |
| Bourke St Mall (1) | 157,884 | 190,515 | 0.83 | 0.99 | 98% |
| Swanston at Little Collins (45) | 131,588 | 158,290 | 0.83 | 0.98 | 100% |

Predicted per day against counted per day:

| Day | Lygon W (31) | Lygon E (37) | Faraday (50) | Bourke Mall (1) | Swanston (45) |
|---|---|---|---|---|---|
| Mon 30 Nov | 3,825 / 3,629 | 6,822 / 2,110 | 6,690 / 4,673 | 22,714 / 28,825 | 18,786 / 19,589 |
| Tue 1 Dec | 4,304 / 3,878 | 7,147 / 1,704 | 7,220 / 4,543 | 23,504 / 29,267 | 19,663 / 21,342 |
| Wed 2 Dec | 4,380 / 3,763 | 7,480 / 2,018 | 7,546 / 4,533 | 24,934 / 29,331 | 20,441 / 21,959 |
| Thu 3 Dec | 4,116 / 4,144 | 6,551 / 2,452 | 7,371 / 5,046 | 25,297 / 30,595 | 20,391 / 23,464 |
| Fri 4 Dec | 4,245 / 4,820 | 7,118 / 1,683 | 7,715 / 5,981 | 29,215 / 33,692 | 24,804 / 26,651 |
| Sat 5 Dec | 3,526 / 7,387 | 5,678 / 2,427 | 5,396 / 7,998 | 32,219 / 38,805 | 27,503 / 45,285 |

## Findings

- **The ranking a café owner would act on is right.** Predicted and counted totals put the five in the same order except for the two quietest, Lygon St west and east, which swap. Bourke St Mall and Swanston St carry four to five times the traffic of any Lygon St shopfront, and Faraday St is the busiest of the three on Lygon St, in both.
- **Two of the three held-out shopfronts are close.** Lygon St west is 12% low and the Faraday St corner 28% high, with the hourly shape right (log correlation 0.87 and 0.94). That is a city block the model has never seen counts for.
- **Lygon St east is three times too high.** The model gets its daily rhythm right (log correlation 0.93) but predicts about 6,800 people a day where about 2,000 were counted. The counts aren't the problem: the sensor has counted 1,750 to 2,000 a day since April 2026. The model can't tell this side of the street from the other, busier one. Held-out over-prediction is the known weakness from `docs/models/holdout_precincts.md`.
- **The CBD shopfronts are 17% low on new days.** These are training sensors, so this measures how the model carries forward in time, not to new places. The hourly shape is near perfect (log correlation 0.98 to 0.99).
- **Saturday 5 December was much busier than predicted.** Counts at Lygon St west, Faraday St and Swanston St roughly doubled against the model, which predicted a quieter Saturday. Something drew people that day that the model's features don't include. This data can't say what it was.
- **Visibility reorders the Lygon St shopfronts.** Lygon St east has the most impressions of the three (263,953 for the week) against the fewest people walking past it. Lygon St west has the fewest (43,854), although more people walk past it than past the east side. That's the frontage's geometry: which segments can see it, from how far and from which direction. Impressions can't be checked against counts, so they stay a labelled estimate.

## Caveats

- Five shopfronts and six days, so this is evidence about ranking and rough scale, not an accuracy figure. Melbourne's accuracy figures are in `docs/models/flow_model.md`.
- The minute feed is a live feed archived by polling. A missed poll would undercount an hour. Summed daily counts at the three Lygon St sensors match their history, but the feed hasn't been reconciled against the City's final hourly table for this week.
- A café changes the traffic around it (shops open where people already walk), so today's pass-by may not be the pass-by after it opens (CLAUDE.md, "Destinations and amenities").

## Reproducing it

1. **Visibility:** `python -m src.viewshed.links --area melbourne_cbd_carlton` (needs the `viewshed` extra).
2. **Comparison:** `POST /storefronts/compare` on the Melbourne API with the five shopfronts and `week_start: 2026-11-30`, or the preset on the Explore page.
3. **Counts:** the minute-feed files `minute_feed_2026-11-30.parquet` to `minute_feed_2026-12-05.parquet`. Drop duplicate rows (location, minute), sum `total_of_directions` per sensor and local hour (`sensing_date`, `sensing_time`), and compare with each shopfront's `passby.hourly`.
