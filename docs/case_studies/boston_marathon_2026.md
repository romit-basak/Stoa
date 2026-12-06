# Boston Marathon finish: race-day walkers checked against the T's fare gates

This is the second Boston live-demo case study, after the [Red Sox game](redsox_2026_09_22.md). It takes the 2026 Boston Marathon and enters it on the Explore page. Spectators watch along the last 1.2 miles and the finishers leave the finish area. The case study then checks the people Stoa sends to each T station against the MBTA's gated entries for race day. Boston has no pedestrian counts, so this checks timing and the split between stations at five stations on one day. It isn't an accuracy figure (CLAUDE.md rule 10), and it is never a crowd-safety or capacity assessment (rule 7).

Run on 6 December 2026 with the zone walkers of `src/simulation/campus_event.py` on the Boston site's graph (`POST /fair`, config `configs/boston_marathon_2026_boston.yaml`). Replay: `/explore?replay=boston-marathon-2026` (script `configs/replays/boston_marathon_2026.yaml`, recorded after the deploy). Gate data: [MBTA Gated Station Entries](../data_cards/mbta_gated_station_entries.md), CC0, evaluation only.

## The race

| | |
|---|---|
| Date | Monday 20 April 2026, Patriots' Day, the 130th race ([Wikipedia](https://en.wikipedia.org/wiki/2026_Boston_Marathon)) |
| Starts | Professional men 9:37, women 9:47, waves 1 to 6 from 10:00 to 11:21; every athlete across the line by 11:30 ([WMUR](https://www.wmur.com/article/130th-boston-marathon-race-start-times-schedule/71006707)) |
| Finishers | 29,033 runners ([B.A.A. statistics](https://registration.baa.org/2026/cf/Public/iframe_Statistics.htm)). Only this total is used, never individual results |
| Family Meeting Area | Stuart St between Berkeley and Clarendon Sts (B.A.A. Info for Athletes; [boston.com](https://www.boston.com/news/boston-marathon/2026/04/10/what-to-know-2026-boston-marathon/)) |
| Spectators | About 500,000 along the whole course, "according to estimates by police and public safety officials" ([Meet Boston](https://www.meetboston.com/events/festivals-and-annual-events/boston-marathon/history/)) |
| Road closures | Commonwealth Ave inbound side from Kenmore to Hereford St, Hereford St, Boylston St ([Boston Police notice](https://police.boston.gov/2026/04/17/traffic-advisory-for-boston-marathon-patriots-day-activities-2026/)) |
| Same day | The Red Sox played a home day game at Fenway Park (Detroit, 34,880, [Baseball-Reference](https://www.baseball-reference.com/teams/BOS/2026-schedule-scores.shtml)), letting out near Kenmore |

## What was entered

On `/explore`, site Boston, Event tab, "Fill in a past event", then **Boston Marathon finish, Mon 20 Apr 2026**. Only the spectator count is asked for (23,000, editable). Everything else comes from the config:

- **Course:** Beacon St from the edge of the map to Kenmore Square, the inbound carriageway of Commonwealth Ave, Hereford St, and Boylston St past the finish to Berkeley St (`configs/boston_marathon_2026_course.geojson`, from the OSM road edges). Everything within 6 m of it is closed to walkers.
- **Crossings:** only these points stay open, and only the Massachusetts Ave overpass is a fact (a bridge over the Commonwealth Ave underpass):
  - Beacon St at Maitland St;
  - Kenmore Square at Brookline Ave;
  - Commonwealth Ave at Kenmore St;
  - Hereford St at Newbury St;
  - Boylston St at Gloucester St and at Ring Road.

  No source lists where people may cross on race day, so the others are assumed controlled crossings about every 300 to 500 m. There are none between Exeter St and Berkeley St, the finish and recovery area.
- **Spectator areas:** Kenmore Square, Comm Ave at mile 25, the Hereford turn, Boylston St and the finish area (`configs/boston_marathon_2026_zones.geojson`). People pick an area by how much sidewalk it has.
- **Stations:** Kenmore, Hynes, Prudential, Back Bay, Arlington and Boylston. Copley was closed: it recorded 29 gated entries on race day against 7,795 the Monday before.
- **Station choice:** 1 / (1 + d / 400 m) over open stations within 1,500 m of the area someone arrives at, and again of the area they leave from. This is the forecast walkers' transit rule (`configs/simulation.yaml`).
- **Spectators:** 23,000, half by T and half walking in from about 1 km out. They arrive between 10:00 and 14:00, most around noon, and watch for 1 to 3 hours from one or two areas. The 23,000 is the 500,000 spread evenly over 26.2 miles, applied to the last 1.2. The finish is likely denser, so it is probably low.
- **Finishers:** the 29,033, starting evenly between 10:00 and 11:30, with finishing times averaging 3.75 hours (standard deviation 0.6 h, cut to 2 to 6.5 h). They take 20 to 45 minutes through recovery to the Family Meeting Area, and half then leave by T. No finish-time distribution is published, so this is an assumption.

All of these are labelled in the response's caveats, and none was tuned to the gate data below.

## What the gates show

Gated entries at the five open stations near the finish, against Memorial Day (Monday 25 May 2026, another state holiday with few commuters), 12:00 to 18:00:

| Station | Race day | Memorial Day | Extra | Share of extra |
|---|---|---|---|---|
| Back Bay | 15,227 | 2,615 | 12,612 | 38% |
| Arlington | 11,179 | 1,655 | 9,524 | 29% |
| Hynes | 8,216 | 2,094 | 6,122 | 18% |
| Prudential | 3,892 | 935 | 2,957 | 9% |
| Boylston | 3,251 | 1,150 | 2,101 | 6% |
| **Five stations** | | | **33,316** | |

Over the whole day the five stations had 47,008 extra entries. Against Monday 13 April, a working day, the extra from 12:00 to 18:00 is 29,933, with almost the same split (Back Bay 34%, Arlington 31%, Hynes 20%, Prudential 10%, Boylston 5%).

Two things inflate these numbers:
- **Copley's regular riders.** With Copley shut, some people who would have used it went to Back Bay or Arlington. Copley had 3,189 entries from 12:00 to 18:00 on Memorial Day. Counting Copley in the cluster, the race-day extra is 30,142 from 12:00 to 18:00 and 40,641 over the day.
- **What gates miss.** Gates count fare taps, not people. Anyone who rides free or walks through an open gate isn't counted, and neither is the commuter rail at Back Bay, which has no gates. This pulls the other way.

Kenmore is left out of the check. It had 4,846 extra entries from 12:00 to 18:00, but the Red Sox day game let out there.

## What Stoa predicted

| Station | Stoa, 12:00-18:00 | Share | Gates' share | Spectators / runners (all day) |
|---|---|---|---|---|
| Back Bay | 5,374 | 24% | 38% | 1,347 / 4,045 |
| Prudential | 5,013 | 22% | 9% | 2,385 / 2,666 |
| Hynes | 4,783 | 21% | 18% | 3,077 / 1,757 |
| Arlington | 4,491 | 20% | 29% | 1,088 / 3,417 |
| Boylston | 2,750 | 12% | 6% | 273 / 2,479 |
| **Five stations** | **22,411** | | | |
| Copley | 0 (closed) | | | |
| Kenmore | 3,259 | | (left out) | 3,330 / 0 |

Timing, all five stations, people entering per half hour:

| Half hour | Extra entries | Stoa |
|---|---|---|
| 11:30 | 559 | 113 |
| 12:00 | 967 | 347 |
| 12:30 | 1,249 | 699 |
| 13:00 | 1,677 | 1,199 |
| 13:30 | 2,605 | 2,019 |
| 14:00 | 3,261 | 3,091 |
| 14:30 | 3,526 | 4,286 |
| 15:00 | 3,612 | 4,753 |
| 15:30 | 3,487 | 3,481 |
| 16:00 | 3,797 | 1,802 |
| 16:30 | 3,294 | 622 |
| 17:00 | 3,242 | 101 |
| 17:30 | 2,599 | 11 |
| 18:00 | 1,945 | 3 |
| 18:30 | 1,236 | 0 |

## Findings

- **The rise is right, the fall is far too early.** Over the half hours from 12:00 to 18:00 the two series correlate at 0.56. The build-up from noon to 15:00 tracks the gates. Stoa's departures then peak at 15:00 and are nearly over by 16:30. The gates stay above 3,000 per half hour until 17:30 and are still at 1,236 at 18:30. People stayed much longer than the assumed curves allow. Spectators watched past 3 hours, and finishers either ran slower than assumed, took longer than 45 minutes to reach the meeting area, or lingered with family before heading for the T. Walkers also don't queue, while on race day people wait to get into stations.
- **Volume is low by about a third to a half.** Stoa sends 22,411 people to the five stations from 12:00 to 18:00 against 33,316 extra entries (30,142 counting Copley's displaced regulars). Over the day it is 22,534 against 47,008 (40,641). With half of everyone by T, the gates point to more spectators near the finish than the even-spread 23,000, or a larger share by T, or both.
- **The station split is too flat.** Stoa gives Back Bay and Arlington 44% between them; the gates give them 67%. Prudential and Boylston get twice their share. The distance rule spreads people over every station within 1.5 km. People actually favoured the two stations nearest the finish and the meeting area, and lines matter too: Back Bay has the Orange Line and commuter rail, Arlington the Green Line trunk.
- **Sensitivity.**
  - A steeper station rule (decay 100 m instead of 400 m) moves Back Bay only from 24% to 27%.
  - Removing the assumed crossings, leaving only the Massachusetts Ave overpass, moves people from Hynes (13%) to Prudential and Arlington. It doesn't change the overall flatness.
  - So the split's error isn't down to the crossing assumptions. It comes from choosing stations by distance alone.
- **Copley gets nobody** because it is closed in the config. That's an input, not a result. The Copley regulars who moved elsewhere aren't in the model either.
- **One day, five stations,** with a holiday baseline that isn't a race day. This checks departures by T, not crowds on the streets, and not crowd densities anywhere.

## Reproducing it

1. **Gate entries:** the query in the [data card](../data_cards/mbta_gated_station_entries.md), for 2026-04-20, 2026-05-25 and 2026-04-13, with station names Back Bay, Arlington, Hynes Convention Center, Prudential, Boylston, Copley and Kenmore.
2. **Stoa:** pick the preset on `/explore` and run it, or `POST /agent/sessions/{id}/fair` with `{"event": "boston_marathon_2026_boston"}`. The response's `stations` block gives people entering each station per 30 minutes. Its minutes count from the event's start, and they include runners and spectators.
3. **Course and areas:** derived from the Boston OSM extract by selecting the named road edges, keeping Commonwealth Ave's southern carriageway, and joining gaps under 150 m. The GeoJSON files say what they hold.
