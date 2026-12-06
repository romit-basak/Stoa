# NEU Boston: a normal teaching day and Fall Fest 2026

Northeastern's Boston campus is the project's campus demonstration. It has no pedestrian counts, so nothing on this page is an accuracy claim. The normal-day maps are the portable flow model applied to a city it never saw, and the Fall Fest walkers are a set of plausible movements built from published facts and labelled assumptions. Both are planning guidance. The Fall Fest walkers in particular are never a crowd-safety or capacity assessment (CLAUDE.md core rule 7), and they cover outdoor paths only.

Run on 2 December 2026 with `stoa-flow-portable` v3 (release `rich-v4_portable-v3_t0a0bad2d`), on the NEU graph rebuilt the same day. Code: `src/analysis/site_day.py` (normal day) and `src/simulation/campus_event.py` (Fall Fest). Settings: `configs/site_days.yaml` and `configs/fall_fest_2026.yaml`. Tables and figures: [neu_boston/](neu_boston/).

## How much to trust the model here

The portable model is trained on Melbourne only. Two tests say how it carries to places it hasn't seen:
- **New York** ([nyc_transfer.md](../models/nyc_transfer.md)): it ranks NYC DOT's 97 street count locations at a Spearman correlation of 0.37, against a goal of 0.6. It compresses the city's range: the busiest blocks are predicted 6 to 12 times too low and quiet outer-borough streets 4 to 6 times too high, and calibrating on 5 locations cuts the log error only from 0.865 to 0.820.
- **Held-out Melbourne precincts** ([holdout_precincts.md](../models/holdout_precincts.md)): the portable model's log MAE is 0.996 on three held-out precincts against 0.879 on unseen sensors in the training area. It over-predicts 13 of the 14 held-out sensors, by up to three times. At the University of Melbourne edge, the closest thing to a campus in the training data (three sensors on Swanston St, not campus paths), its log MAE is 1.014 before the Metro Tunnel opening, and its 80% interval covers 34% of hours.

So read the NEU maps as a ranking of streets that is better than network structure alone and still weak, with levels that may be off by a factor of several.

**Intervals.** The model gives an 80% interval for each segment and hour. An earlier version of this page said a segment's daily upper bound was often four to eight times its prediction, but that daily bound was the sum of the 24 hourly upper bounds, which isn't an 80% interval for the day: it assumes every hour lands at its upper bound at once. The tables now give the daily prediction and the interval of the segment's peak hour. That hourly interval is wide too: on the campus top list, the peak hour's upper bound is 2.3 to 8.5 times the prediction (median 5.5) and its lower bound 0.16 to 0.47 times (both days). Wide as they are, the hourly intervals are, if anything, too narrow. In Melbourne's held-out precincts the portable model's 80% intervals covered 59% of hours (`coverage80_holdout` 0.590), and 34% at the UniMelb edge before the Metro Tunnel opening. At NEU there are no counts to check them against, so this is an unvalidated transfer and the true spread may be wider still.

The model has never seen a class-change surge: Melbourne's training data has no campus paths, and the hourly features don't know a timetable. The university-term flag carries semester rhythm only.

## Changes that made NEU servable

- **Rebuilt graph.** `python -m src.features.osm --site neu_boston` (about 70 s with shade) now maps the Green Line E surface stops: Northeastern, Museum of Fine Arts and Longwood Medical Area, tagged `railway=halt`, count as tram stops since main's halt mapping (commit e6d73eb). The transit layer has 3 tram stops (none before), 127 bus stops and 29 rail-station features; `tram_stop_dist_m` went from the 2,000 m cap everywhere to a median of 935 m. The segments are unchanged (9,345, same IDs). Ruggles (way 29803203) and Massachusetts Avenue (way 29600101) have one mapped entrance each, and Symphony (node 69493115) six.
- **Light rail as tram.** The plan expected the forecast's tram access to filter on route relations (`route=tram`), which Boston tags `light_rail`. Main has no such filter: the forecast's tram mode takes the extract's `tram_stop` points, which now include the halts. Nothing further was needed, and the shared tag lists in `configs/features.yaml` were left alone, because any change there would make every site's OSM stages rebuild.
- **Serving.** `SiteTables.load` (`src/api/features.py`) no longer calls training's `check_site`, so any built site can be served. A site without `segment_steepness.parquet` is served portable only (`sites.neu_boston.serve_variants`), and the API answers 422 to a rich request there. School and university calendars come from `calendars.terms` in `configs/data.yaml`:
  - NEU's `uni_teaching` and `uni_exams` come from Northeastern's academic calendars, now with fall 2025 to summer 2026 added from the 2025-26 registrar PDF. Fall and spring only, since UniMelb's calendar, which the model learned from, has no summer term.
  - `school_term` comes from Boston Public Schools' autumn 2026 dates (grades 1-12 from Tuesday 8 September). Outside each calendar's `covers` range the flags are missing, as in Melbourne's years before its calendars start.
- **Melbourne unchanged.** Its entries name the two files training reads. Features built by the old and new code for 400 random Melbourne segments at 40 hours are identical in every column, for both variants, with identical sources; `tests/api/test_parity.py` passes; and `tests/api/test_site_calendars.py` checks the files match.
- **Forecast graph per site.** `forecast_run` read Melbourne's routing graph whatever the event's site. It now reads `forecast.routing_edges` for the spec's site (the Marvel Stadium validation still uses the walkers' graph).

## Normal day

Every segment, every hour, on Tuesday 15 September 2026 (first full week of classes) and Saturday 19 September, with ERA5 weather for those days. Maps: [teaching Tuesday](neu_boston/normal_day_teaching_tuesday.png), [Saturday](neu_boston/normal_day_saturday.png).

**Where it's busy.** The model's busiest segments are the sidewalks of Massachusetts Avenue between Huntington Avenue and Boylston Street, and Huntington Avenue by Symphony and the Prudential (12,000 to 14,500 a day on the Tuesday). On campus, ranked against all 9,345 segments by daily total (outdoors, at least 10 m long):

| Place | Segments | Tuesday: median daily prediction | median percentile | Saturday: median percentile |
|---|---|---|---|---|
| Forsyth Street | 48 | 5,780 | 88 | 84 |
| Centennial Common | 37 | 5,284 | 85 | 86 |
| Massachusetts Avenue | 164 | 4,969 | 83 | 82 |
| Columbus Avenue by Ruggles | 37 | 4,615 | 81 | 83 |
| Huntington Avenue | 239 | 2,268 | 53 | 50 |

Forsyth Street, Centennial Common and Columbus Avenue by Ruggles all sit in the busiest fifth of the network, which is plausible. Huntington Avenue's median is held down by its long stretches west of campus and its carriageway segments; its busiest segments are in the top 1%. Two things look wrong: the campus paths don't stand out from the surrounding Back Bay streets as much as one would expect on a teaching day, and the Prudential's indoor corridors (Center Court) rank among the busiest segments, which is why top lists leave indoor segments out.

**When.** The Tuesday's site total peaks at 17:00, with smaller peaks at 08:00 and 12:00; the Saturday peaks at 12:00 and stays high until 18:00. The mean of 02:00 to 04:00 is 0.9% of the peak hour on the Tuesday and 2.2% on the Saturday, so the night-time drop is there.

**Against gated entries at the stations (rank only).** For Ruggles and Massachusetts Avenue, the predicted flow summed over segments within 120 m of the station entrance is compared, hour by hour, with the median MBTA gated entries on September-October 2026 weekdays (or Saturdays). Entries are people going into a station, not passersby, so only the shape is compared.

| Station | Day | Spearman, 24 hours | Predicted peak hour | Entries peak hour |
|---|---|---|---|---|
| Ruggles | Tuesday | 0.85 | 08:00 | 16:00 |
| Ruggles | Saturday | 0.97 | 12:00 | 15:00 |
| Massachusetts Avenue | Tuesday | 0.92 | 17:00 | 17:00 |
| Massachusetts Avenue | Saturday | 0.86 | 12:00 | 15:00 |

The high correlations mostly say that both are low at night and high in the day. The peak hours are more telling: Ruggles' entries peak at 16:00, when people leave campus for the T, while the model puts the busiest hour around the station at 08:00, when people come off the trains (exits, which the gates don't record). That difference is what one would expect, so it doesn't count against the model, but it shows how little this check can confirm.

## Fall Fest, 8 September 2026

### Facts

- Tuesday 8 September 2026, 12:30 to 4:30 pm, 584 tables in 12 areas: West Village Quad, West Campus, O'Bryant African-American Institute, Centennial Common, Egan Pathway, Cabot Quad, Cabot Pathway, World Series Way, Snell Library Quad, Krentzman Quad, Robinson Quad and Sculpture Park ([Northeastern Global News, 4 September 2026](https://news.northeastern.edu/2026/09/04/boston-fall-fest-guide-2026/)).
- "The campus was packed", and students had to squeeze past each other in particularly crowded areas such as Krentzman Quad ([Northeastern Global News, 8 September 2026](https://news.northeastern.edu/2026/09/08/boston-fall-fest-2026/)).
- Most students wander around for about an hour or two ([Huntington News, 25 August 2025](https://huntnewsnu.com/87714/lifestyle/culture/column-a-guide-to-a-stress-free-fall-fest/)).
- **No attendance headcount has been published for any year.** The grid is bracketed by: 2,820 first-years in Boston in fall 2026 ([Northeastern Global News, 7 October 2026](https://news.northeastern.edu/2026/10/07/northeastern-enrollment-financial-aid-2026-27/)); 9,473 full-time undergraduates in on-campus housing plus 897 in university-managed housing in fall 2024 ([City of Boston, Student Housing Trends 2025, Table 6](https://www.boston.gov/sites/default/files/file/2025/06/Boston%20Housing%20Report%202025%20-%20Final%20Draft.pdf)); and Convocation 2024, which drew nearly 5,000 students ([Huntington News](https://huntnewsnu.com/79150/campus/welcome-to-your-next-chapter-northeastern-celebrates-126th-incoming-class-at-matthews-arena-convocation/)).
- Beds per residence hall come from Northeastern's IMP Notification Form of December 2012, Table 3-1 ([PDF](https://bpb-us-e1.wpmucdn.com/sites.northeastern.edu/dist/3/787/files/2023/12/Northeastern-IMP-2013-2023-2012-12-21-1.pdf)). **They are 2012 figures**: West Village A 599, B 225, C 236, E 295, F 251, G 325, H 219, International Village 1,200, Davenport A 383, Davenport B 227.
- 8 September was the day before Northeastern's classes started (9 September), and Boston Public Schools' first day for grades 1-12.

**Tables per zone.** The organisers' live table list (kept locally, not committed, because it names clubs and a contact) has 564 rows in 11 zones, table numbers 1 to 565 with 31 unused. The official figure is 584 tables in 12 areas. The list merges Cabot Quad and Cabot Pathway, calls the O'Bryant Institute area "JDOAAI Quad", and lists only organisations that had completed the tabling requirements, so it is 20 tables short. Only the per-zone counts and number ranges are used (`configs/fall_fest_2026.yaml`):

| Zone | Tables | Numbers |
|---|---|---|
| West Campus | 105 | 461-565 |
| West Village Quad | 87 | 374-460 |
| Cabot Pathway and Quad | 52 | 152-203 |
| Centennial Common | 52 | 279-330 |
| Robinson Quad | 47 | 1-48 (31 unused) |
| Library Quad | 47 | 60-106 |
| Krentzman Quad | 46 | 204-249 |
| World Series Way | 45 | 107-151 |
| JDOAAI Quad (O'Bryant Institute) | 43 | 331-373 |
| Egan Pathway | 29 | 250-278 |
| Sculpture Park | 11 | 49-59 |

**The data give each table's zone and number, not its spot.** Where tables stand inside a zone is an assumption.

### Assumptions

- **Zone placement.** Each zone's tables are spread along its paths (footways, paths and pedestrian ways, not road carriageways, sidewalks, crossings, steps or corridors, and nothing within 10 m of a road). Krentzman Quadrangle, Centennial Common, West Village Quadrangle and Sculpture Park are OSM polygons (8 m buffer); World Series Way is the named way; Robinson, Snell Library (Library Quad), Cabot and Egan are paths within 30 to 40 m of the named building. Two zones are placed by hand:
  - **JDOAAI Quad:** the O'Bryant Institute is at 40 Leon Street in West Village F ([its contact page](https://jdoaai.sites.northeastern.edu/contact-us/)), mapped in OSM as way 240326472. Paths within 35 m of it.
  - **West Campus:** no source says where it is. "West Campus" is the old name of the West Village complex ([Huntington News](https://huntnewsnu.com/5030/campus/ceremony-for-building-f-completes-west-village/)), the table list keeps it apart from West Village Quad, and its table numbers continue straight on from the quad's. So it is placed on the walkways around the outer West Village halls on Parker Street (A North, A South and C). As a check, every run was repeated with West Campus at the first-year halls north of Huntington Avenue (Speare, Stetson East and West).

  The zone map is [here](neu_boston/fall_fest_2026_hotspots.png). Path lengths per zone range from 89 m (Sculpture Park) to 615 m (Centennial Common).
- **Origins.** Residence halls are the OSM dormitories inside the campus extent run by Northeastern or untagged, plus Davenport Commons A (tagged `building=yes`) and International Village (only its dining-hall POI, node 6233466006, is mapped): 47 halls, about 8,400 beds. Halls with an IMP figure use it; West Village A's 599 are split between its two mapped halves by footprint. The other halls get 0.179 beds per square metre of footprint, the IMP halls' median (an assumption; [list](neu_boston/fall_fest_residence_halls.csv)). Attendees not living on campus come half by T and half on foot from a walk-in ring 800 to 1,000 m along the network from the campus centre. The T split across Ruggles, Massachusetts Avenue, Symphony and the Northeastern stop is either even or weighted by gated entries on September-October weekdays, 12:00 to 18:00: Ruggles 63%, Massachusetts Avenue 27%, Symphony 5% (its 2025 entries, since its data stop in June 2026) and Northeastern 5% (no gates, so set equal to Symphony, an assumption). Each station's access point is its mapped entrance nearest the campus.
- **Behaviour.** Arrival at the first zone follows a beta(1.6, 2.4) curve over 12:30 to 15:30. Time on site is uniform between 60 and 120 minutes (the Huntington News figure), cut off at 16:30. Each attendee visits 2 to 5 zones (equally likely), drawn by table count without repeats and visited nearest-next; the time not spent walking between zones is split evenly between them. Routes are one of six noisy shortest paths per leg, at 1.2 m/s. Walkers don't slow down or reroute when paths fill.
- **Background.** The portable model's prediction for the day, with `school_term` on and `uni_teaching` off (classes started the next day). It is reported next to the walkers, not added to them.

### Grid

Attendance 3,000, 6,000, 10,000 and 15,000; on-campus share 0.4, 0.6 and 0.8; T split even or weighted; 3 seeds each: 72 runs per West Campus placement, 144 in all, about 20 s for a full grid on 4 cores.

| Attendance | People on site at the peak: mean (range over 18 runs) | Most people passing one segment in 5 min: mean (range) |
|---|---|---|
| 3,000 | 2,316 (2,287-2,365) | 90 (81-100) |
| 6,000 | 4,672 (4,592-4,750) | 164 (155-173) |
| 10,000 | 7,777 (7,663-7,890) | 272 (260-283) |
| 15,000 | 11,643 (11,486-11,845) | 401 (378-418) |

With West Campus at the first-year halls the on-site peak is the same, and the busiest segment carries more (124 to 670 people per 5 minutes across runs). The site peaks between 14:20 and 14:30 in every run, with about 78% of attendees there at once. Per-configuration means and ranges for every output are in [fall_fest_configurations_main.csv](neu_boston/fall_fest_configurations_main.csv) and the [alternative placement](neu_boston/fall_fest_configurations_alt_west_campus.csv).

### Hotspots

**Zones.** Ranked by the peak number of people per 100 m of zone path:

| Zone | Tables | Path (m) | Tables per 100 m | Median rank (range), 72 runs | Rank with West Campus moved |
|---|---|---|---|---|---|
| Robinson Quad | 47 | 146 | 32.3 | 1 (1-1) | 1 |
| Cabot Pathway and Quad | 52 | 233 | 22.3 | 2 (2-2) | 2 |
| West Village Quad | 87 | 403 | 21.6 | 3 (3-4) | 3 |
| World Series Way | 45 | 274 | 16.4 | 4 (3-5) | 4 |
| West Campus | 105 | 585 | 17.9 | 5 (5-7) | 6 |
| Sculpture Park | 11 | 89 | 12.3 | 6 (3-7) | 6 |
| Krentzman Quad | 46 | 324 | 14.2 | 7 (5-7) | 6 |
| Library Quad | 47 | 474 | 9.9 | 8 | 8 |
| Centennial Common | 52 | 615 | 8.4 | 9 (9-10) | 9 |
| JDOAAI Quad | 43 | 568 | 7.6 | 10 (9-10) | 10 |
| Egan Pathway | 29 | 612 | 4.7 | 11 | 11 |

This ranking barely moves across the grid, but that isn't evidence for it. Visits are drawn in proportion to tables and the dwell is shared evenly, so people per table come out about the same in every zone, and a zone's density is close to its tables per metre of path. The order is set by the zone placement above (how many metres of path each zone was given), which is the least certain input. The grid can't test it.

**Approaches.** Outside the zones, the walkers add something the placement doesn't fix: which streets carry people between halls, stations and zones. Segments in the top 25 by the most people passing in a 5-minute block, in at least 90% of runs ([main](neu_boston/fall_fest_approaches_main.csv), [West Campus moved](neu_boston/fall_fest_approaches_alt_west_campus.csv)):
- **In both placements (robust):** the Huntington Avenue sidewalks along the campus edge, by Krentzman Quad and by Cabot (segments 829947846-1 and 829947862-2); the path running south from World Series Way past Churchill and Hayden halls (829947866-5 and -6); and the West Village service way by Leon Street (`Field Street` in OSM, 220615640-0). On the Huntington Avenue sidewalk by Krentzman, the median run puts 93 people past in the busiest 5 minutes (34 to 211 across runs) and about 920 in the busiest hour, against the model's 596 an hour for that segment on a normal afternoon.
- **With West Campus at the West Village:** Parker Street and its sidewalks by the West Village are the busiest approaches (a median of 192 people per 5 minutes, 63 to 375), carrying people between International Village, Ruggles and the western zones. The event's peak hour there is seven to eight times the model's background for that segment.
- **With West Campus at the first-year halls:** Speare Place, Opera Place and Forsyth Street take that role instead (up to a median of 286 per 5 minutes on Speare Place).

So the approach result that survives both placements is the Huntington Avenue edge of campus and the north-south path through the middle. Which western street is busiest depends on where West Campus was, and no source says where it was.

### Live on the Explore page: who stumbles into which zone

The Explore page runs Fall Fest live on the Boston site (`configs/fall_fest_2026_boston.yaml`, `POST /fair`). It is the same simulation on Boston's graph, cut down to the campus, with the zone areas saved from the NEU extract (`configs/fall_fest_2026_zones.geojson`) and the gated station split fixed. Zone path lengths match the grid above to within a few per cent (Robinson Quad 146 m, Krentzman Quad 324 m). Boston's newer extract finds 49 halls with about 9,300 beds against 47 and 8,400 here. The default is 6,000 attendees with 60% living on campus, both assumptions the presenter can change.

**Club categories.** The organisers' table list names each table's club. We grouped the 564 tables by club name into ten categories (Greek life, sports and outdoors, faith, cultural and identity, arts and performance, service and advocacy, professional and academic, media, games and hobbies, campus offices), and only the per-zone counts are committed. Greek-letter names count as Greek life in Robinson Quad and the JDOAAI Quad, where the councils table, and as professional societies elsewhere. The zones turn out to be themed: Robinson Quad is mostly Greek life (27 of 47 tables), Cabot is club sports (50 of 52), World Series Way is service (42 of 45), Centennial Common is professional (49 of 52), Library Quad is arts and faith, the JDOAAI Quad is cultural groups and the multicultural Greek councils, and West Village Quad is performing arts and cultural groups.

**Walked through without picking it.** Attendees here go in blind: they pick zones by table count, not by interest. On the way between halls, stations and the zones they picked, many walk along the tables of zones they didn't pick. Counting those attendees per zone, across crowds of 3,000, 6,000 and 10,000, on-campus shares of 0.4, 0.6 and 0.8 and three seeds (27 runs):

| Zone | Mostly | Rank, median (range) | Walked through per attendee who chose it |
|---|---|---|---|
| Library Quad | Arts and performance, faith | 1 (1-1) | 1.19 |
| JDOAAI Quad | Cultural and identity | 2 (2-2) | 1.19 |
| Sculpture Park | Games and hobbies | 3 (3-3) | 3.40 |
| World Series Way | Service and advocacy | 4 (4-5) | 0.77 |
| Egan Pathway | Campus offices, professional | 5 (4-6) | 1.08 |
| Centennial Common | Professional and academic | 6 (4-8) | 0.56 |
| West Village Quad | Arts and performance | 7 (6-7) | 0.35 |
| West Campus | Professional and academic | 8 (6-8) | 0.28 |
| Robinson Quad | Greek life | 9 (9-10) | 0.32 |
| Krentzman Quad | Games and hobbies, media | 10 (9-10) | 0.27 |
| Cabot Pathway and Quad | Sports and outdoors | 11 (11-11) | 0.10 |

**Stops at stalls.** In the live run, people who pick a zone spend their time there at its stalls (the dwell above), and the page draws them there. Stall positions aren't published, so each zone's stalls stand evenly along its table paths. Someone walking past a stall in a zone they didn't pick stops with a 5% chance (an assumption the presenter can change) for 30 to 90 seconds. At 6,000 attendees that is 829 people stopping at a Library Quad stall in passing, 704 at World Series Way, 637 at the JDOAAI Quad and 605 at Sculpture Park, against 173 at Robinson Quad. Each attendee's time on site stays at 1 to 2 hours, so a stop on the way comes out of the time in the zones they picked: stops move people between zones rather than adding to the crowd. At a 15% chance the most people on Sculpture Park's paths at once rise from 111 to 130 and on Library Quad's from 372 to 389, while Robinson Quad's fall from 316 to 303.

So the arts and faith groups by Snell Library and the cultural groups by the O'Bryant Institute get the most passers-by who weren't looking for them, and Sculpture Park's eleven tables are passed by three times as many people as choose them. The Greek life quad and the club sports along Cabot are seen mostly by people who came for them. Unlike the density ranking above, this doesn't follow from the table counts: it comes from where each zone sits on the paths between halls, stations and other zones. It still rests on the zone placement, which is an assumption (West Campus most of all), and on blind walkers. Passing a table is a visible impression, not a visit to any club (CLAUDE.md rule 8).

## Partial checks

### Extra gated entries after Fall Fest

MBTA gated entries at Ruggles and Massachusetts Avenue on Tuesday 8 September 2026, against other Tuesdays (Symphony's data stop on 1 June 2026, and the Northeastern stop has no gates):

| Window | Station | 8 Sep | Median of the other 8 Tuesdays, Sep-Oct (range) | 1 Sep (the Tuesday before term) |
|---|---|---|---|---|
| 16:00-18:30 | Ruggles | 2,479 | 2,826 (1,765-3,787) | 1,765 |
| 16:00-18:30 | Massachusetts Avenue | 1,229 | 1,282 (998-1,574) | 998 |
| 12:30-18:30 | Ruggles | 4,749 | 5,140 (2,964-7,025) | 2,964 |
| 12:30-18:30 | Massachusetts Avenue | 2,188 | 2,270 (1,769-2,808) | 1,769 |

Against the median Tuesday there were no extra entries at all: 8 September is 400 below it at the two stations from 16:00 to 18:30. But the other Tuesdays are teaching days, and 8 September had no classes, so the usual commuters were fewer. Against 1 September, a week earlier, there are 945 extra entries from 16:00 to 18:30 and 2,204 from 12:30 to 18:30, but that comparison also counts everyone who came back for the start of term. The data can't separate Fall Fest's riders from the first week of term.

The walkers' riders returning to Ruggles and Massachusetts Avenue:
- from 16:00 to 18:30: 30 to 773 a run (most attendees have left by 16:00), all below the 945 bound from 1 September;
- in all: 154 to 4,016 a run. Four configurations exceed the 2,204 extra entries over 1 September from 12:30 to 18:30: 15,000 attendees at a 0.4 on-campus share (both splits), 15,000 at 0.6 with the weighted split, and 10,000 at 0.4 with the weighted split.

Read as a bound, this weakly argues against the configurations with the most T riders, and rules out nothing else. Entries are also unscaled (no free riders or evasion) and include anyone using the stations for other reasons.

### Krentzman Quad

The university's account names Krentzman Quad as a particularly crowded area. In the walkers it is not a top zone: it ranks 5th to 7th of 11 by people per metre of path in every run, in both placements, because the 46 tables are spread over 324 m of paths in and around the quadrangle polygon, a middling 14 tables per 100 m. Robinson Quad and Cabot rank higher only because they were given less path. What the walkers do pick out near Krentzman is the Huntington Avenue sidewalk alongside it, a robust approach hotspot in both placements, where people coming along Huntington Avenue and from the residence halls north of it join the campus. So the check partly agrees: the walkers show heavy through traffic at Krentzman's edge, but the zone itself isn't singled out. People squeezing past each other in a quad depends on how much of it the tables leave open, which the table list doesn't record.

## Limits

- **Zone-level placement only.** The data give zones and table numbers, not spots. The zone ranking above follows from our placement, and two zones (West Campus and the O'Bryant Institute area) were placed by hand.
- **No headcount.** Attendance is a grid between bounds, not an estimate, and none of the checks narrows it much.
- **Unvalidated transfer.** The normal-day predictions and the event-day background are the portable model in a city where it has no counts. Its NYC rank correlation is 0.37, and it over-predicts quiet Melbourne precincts by up to three times. Class-change surges aren't captured.
- **Simple walkers.** Visits by table share, an even split of time between zones, one walking speed, no queues at tables, no slowing or rerouting in crowds. The densities are people spread along paths, not a measure of crowding anyone could stand in, and are never a capacity or safety figure.
- **2012 bed counts** and a footprint rate for halls the IMP didn't list.
- A Krentzman Quad microsimulation (optional in the plan) wasn't run.

## Reproducing

```bash
# Data for the site (in a worktree whose data/ holds a writable neu_boston copy)
.venv/bin/python -m src.features.osm --site neu_boston
.venv/bin/python -m src.ingest.mbta_gated

# Normal day (needs a portable model folder: model/ + model.json, or a registry URI)
.venv/bin/python -m src.analysis.site_day --site neu_boston --model-uri <release>/portable \
    --figures docs/case_studies/neu_boston

# Fall Fest grid, both West Campus placements (about 20 s each on 4 cores)
.venv/bin/python -m src.simulation.campus_event --config fall_fest_2026 \
    --model-uri <release>/portable --figures docs/case_studies/neu_boston
.venv/bin/python -m src.simulation.campus_event --config fall_fest_2026 \
    --alternative west_campus_first_year_halls --model-uri <release>/portable \
    --figures docs/case_studies/neu_boston

# Serve NEU (portable only)
STOA_SITE=neu_boston STOA_MODEL_URI_RICH= STOA_MODEL_URI_PORTABLE=<release>/portable \
    .venv/bin/uvicorn src.api.app:app --port 8000
```

Outputs go to `data/simulation/site_day/neu_boston/` and `data/simulation/campus_event/<name>/` (not tracked); each run's `meta.json` lists its assumptions.
