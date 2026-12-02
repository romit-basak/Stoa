# Train boardings by station and service: Transport Victoria "Train Service Passenger Counts"

| | |
|---|---|
| **Role** | Validation only: how many extra people an event sends to each nearby station, to check and set the access shares in the forecast mode and the microsimulation. Not a model feature. |
| **Provider** | Department of Transport and Planning (Transport Victoria open data portal) |
| **Page** | https://opendata.transport.vic.gov.au/dataset/train-service-passenger-counts (also on DataVic and data.gov.au) |
| **License** | CC BY 4.0. Attribution: "© Authorised by the Department of Transport and Planning, 1 Spring Street, Melbourne". Checked 2026-11-30. |
| **Access** | `python -m src.ingest.train_counts` streams each year's CSV and keeps only the stations under `train_counts.stations` in `configs/data.yaml`: `data/raw/train_counts/train_counts_fy_YYYY_YY.parquet`, with the source file's size and SHA-256 in `MANIFEST.json`. `--all` fetches every year again. |
| **Coverage** | 1 July 2018 to 30 June 2025, one CSV per financial year (about 2.8 GB each). Updated yearly; the page was last updated 31 August 2026. We pull FY 2022-23 to 2024-25. |
| **Stations kept** | Southern Cross, Flinders Street, Flagstaff, Melbourne Central, Parliament, Richmond, Jolimont, North Melbourne |

## Fields

One row per station per train service per business date:
- `Business_Date`, `Day_of_Week`, `Day_Type` (Normal Weekday, School Holiday, Saturday, Sunday, Public Holiday). Day of week and day type follow the business date, so a service after midnight belongs to the day before.
- `Mode` (Metro Trains or V/Line), `Train_Number`, `Line_Name`, `Group`, `Direction` (U towards Flinders Street, D away from it), `Origin_Station`, `Destination_Station`.
- `Station_Name`, `Station_Latitude`, `Station_Longitude`, `Station_Chainage`, `Stop_Sequence_Number`.
- `Arrival_Time_Scheduled`, `Departure_Time_Scheduled`: timetabled, not actual.
- `Passenger_Boardings`, `Passenger_Alightings`, `Passenger_Arrival_Load`, `Passenger_Departure_Load`: estimates, rounded to 10.

## How the counts are made

They are model estimates, not counts of people. The inputs are myki taps, scaled up by a transaction rate to cover people who don't tap, plus manual surveys, barrier data at gated stations and, for V/Line, conductor counts. The publisher says:
- accuracy drops on unusual days, such as disruptions. Event nights are unusual days, so a surge after a game may be underestimated;
- the model isn't capacity-constrained, so some loads may be unrealistically high;
- services with no data show zero, which means unknown, not empty.

## Known issues

- Trams and buses aren't covered. Tram riders in the free CBD zone don't tap at all, so no tap-based source would see them.
- Southern Cross includes V/Line passengers. Filter on `Mode` to separate them.
- Times are scheduled, not actual, and the counts are per service, so a delayed train's riders sit at its timetabled time.
- The Metro Tunnel stations (opened 30 November 2025) are after the last file.
- The rows aren't sorted by date, so a year can't be partly downloaded.

## Verification (pulled 2026-11-30)

- 7,633,576 rows for the eight stations, 1 July 2022 to 30 June 2025: 2,432,031, 2,569,794 and 2,631,751 a year. The server drops each stream at about 1.1 GB, so every file resumed once from its last byte; the SHA-256 in `MANIFEST.json` covers the whole file.
- **Marvel Stadium AFL games show clearly.** 58 games had at least three usual nights to compare with (same weekday and day type, within six weeks, no AFL game ending within three hours) and no MCG game at the same time. Southern Cross had extra metropolitan boardings in the 105 minutes after every one of them: a median of 7,590 against 1,340 on a usual night, or 24% of the crowd. Flinders Street added a median of 7%, and V/Line at Southern Cross 3%; the other six stations about nothing. Before the start, extra alightings were 27% of the crowd at Southern Cross and 16% at Flinders Street.
- Across all eight stations, the extra riders were a median 37% of the crowd after the game (10th to 90th percentile 19% to 53%) and 48% before the start (34% to 71%).

## Use in Stoa

The extra train riders an event sends to a station are its boardings on the services after the event, less the same station's boardings at the same times on usual nights of the same day type. Only this difference is used, as a measured train share for the event and a split between stations. It never feeds the flow model.
