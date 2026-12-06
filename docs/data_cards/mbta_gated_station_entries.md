# MBTA Gated Station Entries (event-day check)

| | |
|---|---|
| **Role** | **Evaluation only.** Checks the event walkers' timing and volume at stations after an event: the Red Sox game of 22 September 2026 at Kenmore ([redsox_2026_09_22.md](../case_studies/redsox_2026_09_22.md)) and the 2026 Boston Marathon finish at Back Bay, Arlington, Hynes, Prudential and Boylston ([boston_marathon_2026.md](../case_studies/boston_marathon_2026.md)). Never training data, and never a feature. |
| **Provider** | Massachusetts Bay Transportation Authority, MBTA Open Data Portal (ArcGIS Hub) |
| **License** | CC0 1.0 (the dataset's licence field, on both the feature service and the historical CSV) |
| **Access** | ArcGIS FeatureServer `https://services1.arcgis.com/ceiitspzDAHrdGO1/arcgis/rest/services/GSE/FeatureServer/0`, queried on 2026-12-05. Historical CSV: ArcGIS item `7859894afb5641ce91a2bb03599fdf5b`. Not stored in the repo or in DVC; the case study prints the query and the rows it uses |

## Fields

| Field | Meaning |
|---|---|
| `service_date` | Service day, a date field returned as epoch milliseconds at local midnight. Times after midnight still belong to the day before |
| `time_period` | Start of a 30-minute slot, as text in the form `(HH:MM:SS)` |
| `stop_id`, `station_name` | Station. Kenmore is `place-kencl` |
| `route_or_line` | Line, e.g. `Green Line` |
| `gated_entries` | Fare-gate entries in the slot, as text. Cast to a number |

Coverage on 2026-12-05: 1 November 2024 to 31 October 2026.

## What it measures, and what it doesn't

- **Fare taps at gated stations, not people.** Children, staff, people who walk through an open gate and riders who don't tap aren't counted. Read it as a lower bound.
- **Entries only.** Exits aren't counted, so it checks departures from an event, not arrivals.
- **Gated stations only.** Surface stops with no gates are missing. Fenway station on the Green Line D branch is one of them, so riders who leave Fenway Park that way don't appear.
- **Holiday events need a holiday baseline.** The marathon is on Patriots' Day, a state holiday with few commuters, so compare it with another holiday Monday (Memorial Day, 25 May 2026) as well as a working Monday. When a station is closed (Copley on race day: 29 entries), its regular riders turn up at the neighbours, so compare the whole cluster too.
- **Excess over a normal night is the event signal.** Compare a game night's slots with the same weekday a week before or after with no game, and check that day isn't an outage: Kenmore shows almost no entries on 19 and 20 September and from 26 September to 4 October 2026.

## Query used

```
https://services1.arcgis.com/ceiitspzDAHrdGO1/arcgis/rest/services/GSE/FeatureServer/0/query
  ?where=stop_id='place-kencl' AND service_date >= DATE '2026-09-22' AND service_date < DATE '2026-09-23'
  &outFields=service_date,time_period,route_or_line,gated_entries
  &orderByFields=time_period&f=json
```

URL-encode the `where` value (curl's `-G --data-urlencode` does it). The service returns at most 2,000 rows a call, so page a longer range with `resultOffset` until `exceededTransferLimit` is false. Some slots are missing on a quiet night: 22 September 2026 has 45 of 48.
