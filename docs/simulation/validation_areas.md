# Egress validation beyond Melbourne Park

[observed_egress.md](observed_egress.md) runs the three steps (observed egress, walkers,
JuPedSim) on concerts at Rod Laver Arena. This page runs the same chain on a second area,
Marvel Stadium in Docklands, so the result doesn't rest on one place. It covers the survey of
candidate areas, the method changes the second area needed, the results next to Melbourne
Park's, and the limits.

The JuPedSim results are flows through a corridor at one sensor: a check of the pipeline's
timing and volumes. They say nothing about crowd safety or crowd dynamics, and they are
planning guidance for outdoor approach areas only (core rule 7). Checking speed against
density with controlled experiments is a separate task and isn't done here.

## Candidate areas

Per-minute archive from 25 October to 30 November 2026 (copied from
`gs://stoa-dvc-data/minute_feed/`), with 11 November after 04:34 and all of 12 November
missing.

| Rank | Area | Sensors on the exit routes | Event nights in the archive with a usable time | Archive on those nights | Verdict |
|---|---|---|---|---|---|
| 1 | Marvel Stadium | 135, 58, 9, 10, 77, 164, 182 complete; 133 missing 5 to 19 Nov; 134 patchy; 57 (Bourke St footbridge), 73 and 78 never in the archive | 14 Nov (Foo Fighters), 27 and 28 Nov (Harry Styles). 11 Nov (Robbie Williams) is lost | Complete for the seven sensors on all three nights | Configured as `marvel_stadium` |
| 2 | Melbourne Park, other venues (John Cain Arena, Margaret Court Arena) | The same five sensors as `melbourne_park`, 880 m and more from John Cain Arena | Five basketball and netball nights, each sharing the evening with a Rod Laver Arena concert or an AAMI Park game | Complete | Not configured: same sensors, so not a second place, and small crowds (183 people in the busiest quarter at 161 after the 7 Nov game) |
| 3 | MCG | The nearest, 93 (East Melbourne Library) at 490 m, is off the routes to the stations | 21 Nov (T20 International, 19:15) | Complete | Not configured. Between 22:30 and 23:15 that night 161 counted about 2,400 people and 136 about 1,450, which may be the cricket crowd walking to Flinders Street. The log doesn't list Melbourne Park events after 14 November, so it can't rule out an event there |
| 4 | AAMI Park | None within 1 km; the Melbourne Park river sensors are 1.2 km away | 31 Oct, 1 Nov, 4 Nov, 7 Nov, 13 Nov | Complete | Fails: no egress shows at the Melbourne Park sensors after the 31 Oct and 4 Nov games, and 1, 7 and 13 Nov share the night with other events |
| 5 | Docklands, Harbour Esplanade and The District | 77, 78, 11, 12 (shared with Marvel) | Halloween events listed by date only, and a daytime trail on 31 Oct | Complete | Fails: no timed evening events with a crowd |

Melbourne Park's own list also grew: the archive now covers Benson Boone at Rod Laver Arena
on 13 and 14 November (12 November is lost).

## Events added

Marvel Stadium lists its concerts with gate times "TBC". Start times for both acts in the
archive came from archived public sources and are in `configs/events.yaml`:

| Event | Start | End | Source | Archived copy |
|---|---|---|---|---|
| Foo Fighters, 14 Nov 2026 | 18:00 (first support act; Foo Fighters at 20:00) | not given | Blunt Magazine, 14 Nov 2026 | https://web.archive.org/web/20261116080837/https://bluntmag.com.au/music/foo-fighters-melbourne-2026-set-times-tickets-transport/ |
| Harry Styles, 27 and 28 Nov, 2 and 4 Dec 2026 | 18:00 (show start, support acts first) | 22:45, the venue's approximate finish | Urban List, 19 Nov 2026, quoting the venue's running times | https://web.archive.org/web/20261130015503/https://www.theurbanlist.com/melbourne/a-list/harry-styles-melbourne |

The `marvel_events` source now also records what its archived page says: every event at the
stadium finishes before 11pm for the local noise curfew.

## Method changes

All settings are per area in `configs/simulation.yaml`. Melbourne Park's settings are
unchanged, and its totals, peaks and correlations come out the same as `origin/main` gives
on the same data.

1. Window from a curfew (`observed.py`). An area can anchor its egress window on the
   venue's curfew instead of the advertised start (`window_anchor: curfew`, `curfew:
   "23:00"`). Marvel uses 22:00 to midnight, an hour either side of the curfew, so all three
   nights count, whether or not they have a start time. With the start as the anchor, events
   listed by date only are now left out instead of getting a window from midnight. The
   team accepted the curfew as the anchor for date-only events on 29 November 2026. All
   three Marvel nights now have an 18:00 start, and a window of 4 to 6 hours after it gives
   the same 22:00 to midnight and the same observed series. Marvel keeps the curfew anchor,
   so date-only nights such as Guns N' Roses on 11 December still count.
2. Hourly targets from the minute archive (`walkers.py`, `fill_hourly_from_minutes`).
   The hourly table ends at 03:00 on 20 November. Sensor-hours it doesn't have are summed
   from the per-minute archive. The archive drops minutes with no one counted, so a missed
   reading also reads as a zero.
3. A sensor that was down isn't fitted to zero. The hourly table has no rows for hours
   when no one passed, so a missing hour at a reporting sensor is still a zero. A sensor
   with no counts at all from 6 hours before to 6 hours after the fitted hours was down
   (133 on 14 November) and is left out of that night's fit.
4. Departure times from the other nights (`departure_profile: other_nights`). Each
   walker's time at the lead sensor is drawn from the lead sensor's observed egress on the
   area's other event nights, by clock hour, instead of the pooled event-exit profile. The
   pooled profile was built from the same archive, tested nights included. At Marvel it is
   nearly flat (no 5-minute block above 13% of the 23:00 hour), probably because the event
   phases of date-only events can't be placed in time.
5. Random origins (`origin_choice: random`). Each route starts from an origin node picked
   at random, instead of the one nearest the destination. With the nearest origin, walkers
   heading north left from the stadium's north side along La Trobe Street, but the counts put
   about 4,000 people a night at 133 on Spencer Street, so most of the crowd crosses the
   Bourke Street footbridge whichever way it then heads. With 103 origin nodes, Marvel uses
   40 draws per destination.
6. Sensor catchments (`sensor_catch_m`, `sensor_catch_deg`). OSM maps Spencer, Bourke
   and Collins Streets' roadways and footpaths as separate ways, and shortest paths pick
   between them almost at random. Routes walked along Spencer Street on the roadway 5 m from
   135's footpath segment and so never "passed" it. A sensor now also counts routes on ways
   within 25 m of the middle of its segment and within 30 degrees of its bearing, about the
   width of a CBD street.
7. One counting line per route (`microsim.py`). With catchments, routes pass the lead
   sensor on parallel ways. Each route gets its own line across it where it passes closest to
   the sensor, facing its direction of travel. If the merged corridor falls into separate
   pieces, only the piece holding most of the lines is simulated (it didn't happen at either
   area). JuPedSim needs one connected walkable area.
8. Reporting. The walkers' comparison now has the usual count over the fitted hours
   (`usual_total`) and a `pinned_share`: the share of a sensor's simulated walkers on routes
   that also pass another fitted sensor. The rest stay at the prior, which splits the crowd
   by the assumed destination weights. Figures go to `docs/simulation/figures/<area>/` and
   include the held-out sensor.
9. Fitted destination shares (`destination_shares`, `prior_scale`). The prior's split
   between destinations can be fitted instead of set by hand, and its size fitted to the
   counts instead of set to the largest target. Both stay off for both areas, for the
   reasons in "Destination shares fitted from the counts" below. Destinations now have a
   `kind` (station or other), and each run writes `walkers_destinations_<night>.csv` with
   the walkers sent to each destination. Car parks and taxi ranks can be added as
   non-station destinations (`use_other_destinations`), also off; see "Non-station
   destinations" below.
10. Show end from the counts (`onset.py`), a check of the published end times; see
    "Show end from the counts" below.

## Marvel Stadium setup

- Sensors: 135 (lead; Southern Cross Station, Bourke Street entrance, south), 58 and 182
  (Bourke and King Streets), 133 (Spencer Street at the Lonsdale Street entrance), 10
  (Victoria Point), 77 (Harbour Esplanade), 164 (La Trobe Street), and 9 (Collins Street
  by Southern Cross Station), held out as the test. 9 was picked because it sits on a
  separate exit path from the fitted sensors.
- Destinations: Southern Cross (weight 5), Flagstaff (2), Flinders Street (2),
  Melbourne Central (1) and the Harbour Esplanade junction with Docklands Drive (1). The
  weights are assumptions.
- Fit: hours 22 and 23, less the median of the same weekday and hour over the 8 weeks
  before (Docklands doesn't have Melbourne Park's weekly unlisted events, so the median
  rather than the 25th percentile).
- Corridor: 150 m either side of 135, 6 m wide, as at Melbourne Park.

```bash
.venv/bin/python -m src.simulation.observed --area marvel_stadium
.venv/bin/python -m src.simulation.walkers --area marvel_stadium --night 2026-11-28
jps-env/bin/python -m src.simulation.microsim --area marvel_stadium --night 2026-11-28
.venv/bin/python -m src.simulation.figures --area marvel_stadium \
    --map-night 2026-11-28 --nights 2026-11-14 2026-11-27 2026-11-28
```

## Results at Marvel Stadium

The observed crowd is far larger than at Melbourne Park: 3,000 to 4,600 people pass 135
between 22:00 and midnight, against 1,000 to 1,500 at 161 on most concert nights. Every
sensor peaks between 23:00 and 23:30, most within 10 minutes of 135, consistent with shows
ending just before the curfew.

The walkers only simulate the event crowd, so "observed less usual" is what they should
reach. "Pinned share" is the share of a sensor's walkers on routes that also pass another
fitted sensor. Peak blocks are the start of the busiest 5 minutes, with the count in
brackets. Correlations are between the 5-minute series, 22:00 to midnight.

14 November (Foo Fighters). 133 had no counts and was left out of the fit.

| Sensor | In fit | Observed | Usual | Observed less usual | Simulated | Observed peak | Simulated peak | Correlation | Pinned share |
|---|---|---|---|---|---|---|---|---|---|
| 135 | yes | 3,517 | 644 | 2,873 | 2,869 | 23:15 (529) | 23:10 (444) | 0.91 | 0.26 |
| 58 | yes | 3,114 | 986 | 2,128 | 2,124 | 23:15 (406) | 23:10 (338) | 0.89 | 0.57 |
| 10 | yes | 807 | 100 | 707 | 708 | 23:05 (157) | 23:10 (112) | 0.92 | 0.48 |
| 77 | yes | 2,109 | 280 | 1,829 | 1,829 | 23:10 (465) | 23:15 (257) | 0.84 | 0.18 |
| 164 | yes | 678 | 206 | 472 | 477 | 23:10 (145) | 23:10 (79) | 0.85 | 0.00 |
| 182 | yes | 1,455 | 1,008 | 447 | 480 | 23:25 (150) | 23:15 (83) | 0.78 | 1.00 |
| 9 | test | 1,266 | 150 | 1,116 | 1,634 | 23:15 (284) | 23:10 (259) | 0.94 | 0.18 |

27 November (Harry Styles):

| Sensor | In fit | Observed | Usual | Observed less usual | Simulated | Observed peak | Simulated peak | Correlation | Pinned share |
|---|---|---|---|---|---|---|---|---|---|
| 135 | yes | 3,058 | 568 | 2,490 | 2,487 | 23:10 (424) | 23:10 (385) | 0.98 | 0.24 |
| 58 | yes | 2,497 | 908 | 1,589 | 1,636 | 23:05 (314) | 23:10 (290) | 0.95 | 0.58 |
| 10 | yes | 1,010 | 80 | 930 | 928 | 23:05 (229) | 23:20 (156) | 0.83 | 0.20 |
| 77 | yes | 753 | 273 | 480 | 591 | 23:05 (191) | 23:15 (108) | 0.71 | 0.31 |
| 164 | yes | 737 | 214 | 523 | 597 | 23:10 (140) | 23:10 (123) | 0.97 | 0.00 |
| 182 | yes | 911 | 888 | 23 | 335 | 23:30 (102) | 23:10 (54) | 0.89 | 1.00 |
| 133 | yes | 3,927 | 890 | 3,037 | 3,027 | 23:10 (621) | 23:15 (515) | 0.95 | 0.00 |
| 9 | test | 1,461 | 146 | 1,315 | 1,942 | 23:10 (257) | 23:15 (317) | 0.98 | 0.29 |

28 November (Harry Styles):

| Sensor | In fit | Observed | Usual | Observed less usual | Simulated | Observed peak | Simulated peak | Correlation | Pinned share |
|---|---|---|---|---|---|---|---|---|---|
| 135 | yes | 4,593 | 644 | 3,949 | 3,943 | 23:10 (630) | 23:15 (558) | 0.84 | 0.25 |
| 58 | yes | 3,846 | 986 | 2,860 | 2,861 | 23:05 (456) | 23:25 (379) | 0.86 | 0.62 |
| 10 | yes | 2,018 | 100 | 1,918 | 1,916 | 23:05 (516) | 23:20 (281) | 0.52 | 0.25 |
| 77 | yes | 1,998 | 280 | 1,718 | 1,715 | 23:00 (358) | 23:25 (218) | 0.41 | 0.28 |
| 164 | yes | 1,394 | 206 | 1,188 | 1,189 | 23:05 (268) | 23:20 (182) | 0.74 | 0.00 |
| 182 | yes | 1,819 | 1,008 | 811 | 800 | 23:15 (194) | 23:15 (125) | 0.90 | 1.00 |
| 133 | yes | 4,778 | 924 | 3,854 | 3,842 | 23:05 (817) | 23:20 (568) | 0.72 | 0.00 |
| 9 | test | 1,748 | 150 | 1,598 | 2,898 | 23:15 (330) | 23:20 (408) | 0.72 | 0.37 |

![Walkers leaving the concert on 28 November](figures/marvel_stadium/walkers_map_2026-11-28.png)

![Sensor 135 on three concert nights](figures/marvel_stadium/sensor_135_nights.png)

![Sensor 9, held out of the fit, on three concert nights](figures/marvel_stadium/sensor_9_nights.png)

### The held-out sensor

At 9 the simulated series correlates at 0.94, 0.98 and 0.72 with the observed one, and the
peak falls within 5 minutes of the observed peak on every night. The total is too high by
46%, 48% and 81%.

- Most of the volume at 9 comes from the prior. Only 18 to 37% of the walkers past 9 are on
  routes that also pass a fitted sensor. The rest are on routes along Collins Street, about
  four fifths of them to Southern Cross and the rest to Flinders Street, whose numbers come
  from the assumed destination weights (Southern Cross 5 of 11) and the night's crowd. So
  the test shows the timing carries over to an unfitted sensor, and that too many walkers
  are sent this way; it doesn't test the fit.
- Route sampling moves it. Over five other seeds the total at 9 runs from 1,084 to 1,448
  on 14 November, 1,515 to 1,807 on 27 November and 2,124 to 2,506 on 28 November (seed 7,
  the configured one, gives the highest). Fitted sensors move by 20 people or fewer. The
  correlation at 9 stays within 0.87 to 0.94, 0.98 and 0.74 to 0.81.

### Departure profile

Correlation at 135 with the two profiles (the night itself is never in the other-nights
profile):

| Night | Other nights | Pooled profile |
|---|---|---|
| 14 Nov | 0.91 | 0.78 |
| 27 Nov | 0.98 | 0.68 |
| 28 Nov | 0.84 | 0.69 |

The curfew lines the three nights up, so their timing transfers. At Melbourne Park it is the
other way round: the other-nights profile gives 161 correlations of -0.02 to 0.90 (0.53 on 27
October), worse than the pooled profile on five of seven nights, because the crowd there
peaks anywhere from 22:25 to 23:15. On 28 November the crowd left earlier than on the other
two nights (135 first passed 300 people per 5 minutes at 22:55, against 23:05 and 23:10),
and the simulated peak comes 5 to 20 minutes late at most sensors.

### JuPedSim at 135

| Night | Source | Total | Peak block | Peak count | Correlation with observed |
|---|---|---|---|---|---|
| 14 Nov | Observed | 3,517 | 23:15 | 529 | |
| | Walkers | 2,869 | 23:10 | 444 | 0.91 |
| | JuPedSim | 2,869 | 23:10 | 438 | 0.91 |
| 27 Nov | Observed | 3,058 | 23:10 | 424 | |
| | Walkers | 2,487 | 23:10 | 385 | 0.98 |
| | JuPedSim | 2,486 | 23:15 | 385 | 0.98 |
| 28 Nov | Observed | 4,593 | 23:10 | 630 | |
| | Walkers | 3,943 | 23:15 | 558 | 0.84 |
| | JuPedSim | 3,944 | 23:15 | 560 | 0.84 |

![Sensor 135 on 28 November: observed, walkers and JuPedSim](figures/marvel_stadium/microsim_2026-11-28.png)

- As at Melbourne Park, JuPedSim matches the walkers, within 7 people per block. At most
  337, 319 and 439 agents were in the 4,416 m2 corridor at once, an average of 0.1 per m2 or
  less, so slowing in the corridor moves almost no one into another 5-minute block.
- JuPedSim counted one walker fewer than the walkers on 27 November, when four agents were
  still in the corridor as the run stopped at 240 simulated minutes, and one more on 28
  November.
- The corridor's width is an assumption, and buildings aren't cut out.

## Destination shares fitted from the counts

The hand-set destination weights decide most of the walkers at the held-out sensor, so the
walkers can now fit them instead (`destination_shares: other_nights`). For the night being
scored, each of the area's other event nights is fitted at destination level: every
destination's walkers are spread over its routes by the same length-based shape the prior
uses, and non-negative least squares finds how many walkers head to each destination to
match that night's fitted sensors, with no total imposed. The nights' fits are pooled into
shares, and the shares replace the weights in the prior. The night being scored never
informs its own shares. The shares are relative only. The prior's size can also be fitted
(`prior_scale: fitted`), as the multiple of the prior that best matches the targets, instead
of the largest target. Neither choice forces the whole crowd to the stations, since part of
it drives or takes a taxi and never passes a sensor.

Published station patronage could instead serve as relative weights with a free scale.
That wasn't tried: the leave-one-night-out fit was workable with the nights we have, and
station entries also count people who weren't at the event.

### Before and after

Mean over route seeds 1 to 5, each variant on the same seeds. "Shares" fits the shares,
"scale" fits the size, "both" does both. The configured seed (7) isn't among them, so
"before" differs a little from the tables above.

Sensor 9 at Marvel, held out (observed less usual, then simulated):

| Night | Observed less usual | Before | Shares | Scale | Both |
|---|---|---|---|---|---|
| 14 Nov | 1,116 | 1,329 | 1,521 | 4,138 | 26,727 |
| 27 Nov | 1,315 | 1,613 | 1,716 | 4,142 | 18,378 |
| 28 Nov | 1,598 | 2,246 | 2,249 | 7,646 | 25,248 |
| Mean absolute error | | 391 | 607 | 3,966 | 22,108 |
| Mean correlation | | 0.89 | 0.89 | 0.91 | 0.91 |

- The fitted shares made the total at 9 worse (mean error 391 to 607 people) and left its
  timing unchanged. The fitted scale makes it far worse: most routes to each destination
  pass no fitted sensor, so matching the sensors on the few routes that do pass one sends
  far more walkers down the rest: 3 to 5 times the observed crowd at 9 with the fitted
  size, and 14 to 24 times with both.
- The lead sensors don't move: 135 stays within 5 people of observed less usual in every
  variant, with correlations of 0.90 to 0.91, and 161 within a mean error of 61 to 66
  people, with a mean correlation of 0.68.
- At Melbourne Park, 136 gets no routes in any variant, so it can't tell the variants
  apart.

### The fitted shares

At Marvel, the fitted shares hardly change from night to night with one set of routes, but
change completely between route seeds:

| Destination | Hand-set weight | Fitted share, seeds 1 to 5 |
|---|---|---|
| Southern Cross | 0.45 | 0.00 to 0.77 |
| Flinders Street | 0.18 | 0.15 to 0.77 |
| Melbourne Central | 0.09 | 0.03 to 0.16 |
| Docklands Drive (other) | 0.09 | 0.02 to 0.14 |
| Flagstaff | 0.18 | 0.00 to 0.03 |

The only fitted sensor on the Southern Cross routes is 10 (Victoria Point), and only 1 to
12% of the Southern Cross walkers pass it under the prior's spread, depending on the seed.
Flinders Street routes pass 10 as well as 135. So whether 10's count is put down to
Southern Cross or to Flinders Street depends on which routes the seed sampled, not on the
counts. At Melbourne Park only the Flinders Street routes pass a fitted sensor with a crowd
(161); the Parliament routes pass 124, which counts almost no one, and the Richmond and
Jolimont routes pass none. So the fit sends 99.5% of the crowd to Flinders Street.

Share of simulated walkers sent to stations, mean over seeds, with the rest to Docklands
Drive:

| Night | Before | Shares | Scale | Both |
|---|---|---|---|---|
| 14 Nov | 78% | 79% | 84% | 93% |
| 27 Nov | 92% | 92% | 93% | 95% |
| 28 Nov | 87% | 87% | 90% | 93% |

These are shares of the walkers the model sends past the sensors, not of the audience:
the events log has no attendance, and people who drive or take a taxi from the stadium's
car parks never enter the model. At Melbourne Park every destination is a station, so the
share is 100% by construction; making it free there needs a non-station destination, such
as the car parks or taxi ranks, which no one has placed yet.

Both options stay in the code but are off in `configs/simulation.yaml`. A fitted split
needs a sensor that many of one destination's routes pass and few of the others', or
relative counts at the stations themselves.

## Non-station destinations

With stations as the only destinations, everyone the walkers send away from Melbourne Park
ends up at a station. Car parks and taxi ranks from the pinned OSM extract can now be added
as destinations of kind "other" (`use_other_destinations`, `other_destinations` in
`configs/simulation.yaml`). They are named by OSM object and placed from the extract, and
were picked by one rule: `amenity=parking` or `amenity=taxi` within 800 m of the venue,
leaving out `access=private`, places named non-public, street-side and lane parking, and
parking areas under 1,000 m2. That gives 8 at Melbourne Park and 13 at Marvel (plus
Docklands Drive, already there). Weights within each group are kept (equal among the car
parks and taxi ranks, an assumption), and only the split between stations and the rest is
fitted, on the other nights as above (`destination_shares: group_split`), with a free
overall size.

Results over route seeds 1 to 5: per-seed means over the nights, then the mean and range
over seeds.

| | Without | With |
|---|---|---|
| Melbourne Park, 161 correlation | 0.68 (0.67 to 0.69) | 0.68 (0.67 to 0.69) |
| Melbourne Park, 161 mean absolute error | 66 (64 to 72) | 63 (62 to 64) |
| Melbourne Park, nights where 136 gets walkers | 0 of 35 | 0 of 35 |
| Melbourne Park, fitted non-station share | | 0 on four seeds, 1.0 on one |
| Marvel, 135 correlation | 0.90 (0.90 to 0.91) | 0.90 (0.90 to 0.91) |
| Marvel, 9 mean absolute error | 391 (280 to 575) | 995 (844 to 1,085) |
| Marvel, 9 correlation | 0.89 (0.87 to 0.90) | 0.88 (0.87 to 0.89) |
| Marvel, fitted non-station share | 0.09 (hand-set) | 0.74 to 1.00 by seed and night |
| Share of simulated walkers sent to stations | Melbourne Park 100%, Marvel 86% | Melbourne Park 63% (12 to 83%), Marvel 25% (20 to 34%) |

- At Melbourne Park nothing changes at 161 beyond noise, and 136 still gets no routes:
  none of the car parks or taxi ranks lies past it on a shortest path. The fitted split is
  all or nothing, depending on the seed, so it isn't a result. Even on the seeds where the
  split is zero, the route fit sends 150 to 1,370 walkers a night to the Federation Square
  car park, because its routes pass 161 like the Flinders Street ones and the counts
  can't tell them apart.
- At Marvel the fit gives most of the crowd to the car parks and taxi ranks, because 13 of
  them sit behind the fitted sensors and share their routes with the stations. That drains
  the routes along Collins Street and leaves sensor 9 with about a quarter of its crowd.
  The split is high on every seed, but it reflects how many destinations sit behind the
  sensors, not a measured choice between train and car.
- So the station share is no longer 100% by construction, but the counts still can't say
  what it is. Both options stay off in the config.

## Show end from the counts

`src/simulation/onset.py` checks the venue's approximate 22:45 finish for Harry Styles
against the per-minute counts, with Foo Fighters for comparison. For each sensor, the
usual count per 5-minute block is the walkers' usual hourly count (median of the same
weekday and hour over the 8 weeks before) spread evenly over the hour. The onset is the
first block that starts three blocks in a row, each at least twice the usual block and at
least 20 people above it, searched from 21:00. Walking back from the onset over the
network distance from the gates (the walkers' origin nodes, within 60 m of the stadium) to
the sensor gives an implied show end.

```bash
.venv/bin/python -m src.simulation.onset --area marvel_stadium
```

Main rule, 1.3 m/s. Blocks are labelled by their start, so an onset at 22:55 means the
rise began some time from 22:55 to 23:00.

| Night | Sensor | Gate distance | Onset | Peak block (count) | Peak minute | Implied end |
|---|---|---|---|---|---|---|
| 14 Nov | 10 | 0 m | 23:00 | 23:05 (157) | 23:07 | 23:00 |
| | 77 | 68 m | 22:35 | 23:10 (465) | | 22:34 |
| | 9 | 248 m | 23:00 | 23:15 (284) | 23:16 | 22:56 |
| | 135 | 324 m | 22:55 | 23:15 (529) | | 22:50 |
| | 58 | 346 m | 23:00 | 23:15 (406) | | 22:55 |
| | 164 | 413 m | 23:00 | 23:10 (145) | | 22:54 |
| | 182 | 550 m | 23:15 | 23:25 (150) | | 23:07 |
| 27 Nov | 10 | 0 m | 22:55 | 23:05 (229) | 23:08 | 22:55 |
| | 77 | 68 m | 23:00 | 23:05 (191) | | 22:59 |
| | 9 | 248 m | 23:00 | 23:10 (257) | 23:12 | 22:56 |
| | 135 | 324 m | 22:55 | 23:10 (424) | | 22:50 |
| | 58 | 346 m | 22:55 | 23:05 (314) | | 22:50 |
| | 164 | 413 m | 23:00 | 23:10 (140) | | 22:54 |
| | 133 | 425 m | 22:55 | 23:10 (621) | | 22:49 |
| | 182 | 550 m | 23:10 | 23:30 (102) | | 23:02 |
| 28 Nov | 10 | 0 m | 22:50 | 23:05 (516) | 23:11 | 22:50 |
| | 77 | 68 m | 22:50 | 23:00 (358) | | 22:49 |
| | 9 | 248 m | 22:55 | 23:15 (330) | 23:19 | 22:51 |
| | 135 | 324 m | 22:50 | 23:10 (630) | | 22:45 |
| | 58 | 346 m | 22:50 | 23:05 (456) | | 22:45 |
| | 164 | 413 m | 22:55 | 23:05 (268) | | 22:49 |
| | 133 | 425 m | 22:55 | 23:05 (817) | | 22:49 |
| | 182 | 550 m | 23:00 | 23:15 (194) | | 22:52 |

Median implied end over the sensors: 22:55 on 27 November, 22:49 on 28 November, and 22:55
for Foo Fighters on 14 November.

- Onset rule: with factors of 1.5, 2 or 3 and runs of 2 or 3 blocks, the median moves by
  at most 1 minute on the Harry Styles nights and 4 minutes on 14 November (22:54 to
  22:59). 77 on 14 November rises at 22:35, earlier than every other sensor that night,
  probably people leaving early or something else on Harbour Esplanade.
- Walking speed: 1.0 to 1.5 m/s moves the median by about a minute either way, since no
  sensor is more than 550 m from a gate.
- The block length matters more: each onset is only known to within 5 minutes. The gates
  are approximated by graph nodes within 60 m of the stadium, so sensor 10 counts as 0 m
  away. And the first sustained rise includes people leaving during the encore, which
  would put the implied end before the real one.

The implied ends are consistent with the venue's approximate 22:45 within about 10
minutes: 4 minutes later on 28 November and 10 minutes later on 27 November, at the edge
of that. `configs/events.yaml` keeps 22:45.

## Next to Melbourne Park

Rerun on the current data with `origin/main`'s code and settings (the profiles have been
rebuilt since observed_egress.md was first written, which moved 27 October from 0.87 to
0.85):

| | Melbourne Park | Marvel Stadium |
|---|---|---|
| Nights | 5 concert nights, plus Benson Boone on 13 and 14 Nov | 3 concert nights |
| Crowd at the lead sensor (window) | 1,000 to 2,600 at 161 | 3,000 to 4,600 at 135 |
| Lead sensor, total | Fitted: within 4% of observed on 5 of 7 nights; 18% short on 2 Nov (part of the crowd left after midnight) and 63% on 14 Nov (baseline, below) | Fitted: within 0.2% of observed less usual |
| Lead sensor, correlation | 0.13, 0.85, 0.77, 0.81, 0.45 (26 Oct to 2 Nov); 0.83 and 0.99 on 13 and 14 Nov | 0.91, 0.98, 0.84 |
| Lead sensor, peak block | Same block on 4 of 7 nights; 10 to 25 minutes early on the others | Within 5 minutes on all 3 nights |
| Held-out sensor | 136 gets no routes on any night: no test | 9 gets routes on every night: timing 0.72 to 0.98, total 46 to 81% too high, mostly from the prior |
| JuPedSim against walkers | Same blocks (27 Oct) | Within 7 people per block (3 nights) |

At Melbourne Park the 14 November baseline is 1,064 people over the two hours at 161,
because every October Saturday in the baseline weeks had a large crowd that the log doesn't
list (it starts on 25 October). Most of that night's concert crowd is subtracted as
background, so that night isn't a fair test there.

## What failed, and why

- At both areas the held-out sensor tests timing better than volume. At Melbourne Park routes miss 136
  entirely. At Marvel routes reach 9, but most walkers there are set by the destination
  weights, not the fit. Fitting the weights from the other nights didn't help, because
  the fitted sensors can't tell Southern Cross from Flinders Street.
- Few routes reach 182 (King Street, one route) and 133 (three), and no other fitted
  sensor constrains the walkers on them.
- Sensor gaps: 57 (the Bourke Street footbridge, the main exit), 73 and 78 never appear
  in the per-minute archive, 134 is patchy, and 133 was off from 5 to 19 November.
  Robbie Williams on 11 November fell in the archive's gap.
- The window rests on the venue's curfew (accepted by the team). The published starts and
  the 22:45 approximate finish for Harry Styles give the same window, and the data agree:
  every sensor peaks between 23:00 and 23:30.
- At 58 and 182 the usual Saturday-night count is a third to all of the
  observed total, so the event crowd there is a difference of two large numbers.
- On 14 November Benson Boone played Rod Laver Arena, but that crowd
  heads east to Flinders Street and Richmond, away from these sensors; no other event near
  Marvel is listed on the three nights.

## Next

1. Give the destination fit something to separate the stations by: a sensor on a route
   to only one of them, or relative station entries (with a data card and licence check
   first), then rerun the test at 9 over several seeds.
2. A route cost with path type and crossings (observed_egress.md, "Next" 1); the catchments
   work around separately mapped footpaths and roadways but don't fix route choice.
3. The 2 and 4 December Harry Styles concerts and the 11 December Guns N' Roses concert add
   three Marvel nights once the archive has them.
