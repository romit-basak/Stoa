# Cross-city transfer test: Melbourne to New York

This is the first test of the flow model outside Melbourne. The portable model, trained only on Melbourne, predicts NYC DOT's bi-annual pedestrian counts, and its predictions are scored against them. NYC's counts are evaluation only: nothing here fits a model on them (CLAUDE.md, "Generalization"; [data card](../data_cards/nyc_dot_pedestrian_counts.md)).

Run on 2 December 2026 with `stoa-flow-portable` v3, the current champion (LightGBM, from the release `rich-v4_portable-v3_t0a0bad2d`, MLflow run `5652ec10…`, model `m-af000a1a…`). The first run, on 21 November 2026 with v2, is compared in [v2 and v3](#v2-and-v3). Code: `src/models/flow/transfer_nyc.py`, settings in `configs/transfer.yaml`, outputs in [nyc_transfer/](nyc_transfer/).

## Update, 29 November 2026: fixes and a held-out half

A follow-up study ([nyc_fixes.md](nyc_fixes.md)) split NYC's locations into a selection half and a report half, and tried five fixes under two protocols: one choosing on Melbourne only, the other on the selection half.
- On the report half's 49 street locations, the Melbourne-chosen model ranks streets at 0.43 with log MAE 0.715, against 0.49 and 0.746 for v2.
- On all 97 street locations it scores 0.32 and 0.844, against v2's 0.36 and 0.865.
- Calibration fitted on the selection half made the report half worse in every form tried (city-wide, per tier, per borough), because the model's error depends on the neighbourhood: Midtown is about 4 times too low, while Lower Manhattan and Downtown Brooklyn are within about 1.4 times.
- A different seed alone moves the selection half's rank correlation by up to 0.38. The one change that improved it on every seed was GHSL built-up volume with monotone constraints (0.44 to 0.51, found post hoc; 0.53 on the report half).
- From now on, any NYC score used to choose between models must come from the selection half: `--split report` and `--split all` need `--final`.

## Result

On the 97 street locations with counts since 2022 (9 rounds, 2,615 location-window totals):

| | Portable model | Space Syntax | Betweenness |
|---|---|---|---|
| Rank correlation across locations (Spearman, mean of the three windows) | **0.37** | 0.21 | -0.12 |
| Weekday 07-09 / 16-19 / Saturday 12-14 | 0.32 / 0.41 / 0.37 | 0.19 / 0.21 / 0.23 | -0.12 / -0.13 / -0.12 |
| MAE on log totals, uncalibrated | 0.865 | 0.852 | 0.796 |
| Median log ratio (predicted against observed) | -0.48 | -0.39 | -0.26 |
| MAE on log totals after one city-wide scale from 5 locations | 0.820 | 0.831 | 0.812 |
| Share of totals inside the summed 80% bounds | 0.83 | | |

Against the team's goals (`docs/PROJECT_CONTEXT.md`, section 13):
- **Rank correlation of at least 0.6, uncalibrated: missed.** 0.37 on streets. The model ranks NYC's streets better than either baseline, but not well.
- **Error on log totals halved after calibrating on 5 locations: missed.** A city-wide scale from 5 locations takes it from 0.865 to 0.820, about 5%.

## v2 and v3

| | v2 (21 November) | v3 (2 December) |
|---|---|---|
| Rank correlation, streets since 2022 | 0.36 | 0.37 |
| Weekday 07-09 / 16-19 / Saturday 12-14 | 0.31 / 0.38 / 0.39 | 0.32 / 0.41 / 0.37 |
| MAE on log totals, uncalibrated | 0.865 | 0.865 |
| Median log ratio | -0.46 | -0.48 |
| MAE on log totals after a 5-location scale | 0.823 | 0.820 |
| Share of totals inside the summed 80% bounds | 0.86 | 0.83 |
| Standard deviation of log totals (observed: 1.06) | 0.65 | 0.65 |
| Correlation of log error with observed volume | -0.80 | -0.80 |
| Rank correlation, all 113 locations | 0.51 | 0.51 |
| Melbourne log MAE: location folds / holdout precincts | 0.888 / 1.017 | 0.879 / 0.996 |

Both runs use the same locations, snapping, count days, weather and calendar settings, and the baselines score exactly as they did for v2. The correlation of error with volume is computed per location and window for both; the first write-up gave -0.81 for v2.

v3 came from the retrain of 22 November 2026, on a newer data version (counts up to 21 November 2026, Melbourne dates; v2's ended on 15 November). Its bundle has the same 152 input features and the same LightGBM parameters as v2 (400 trees, 110 leaves, learning rate 0.112, at least 184 rows per leaf, `reg_lambda` 2.94, 54% of features per tree), so v3 is v2's model refitted on the newer data. Its Melbourne scores are a little better. On NYC no rank correlation or log error moves by more than 0.03, interval coverage drops from 0.86 to 0.83, and every conclusion of the v2 run still holds.

## What it shows

- **The model compresses New York's range.** It predicts Midtown Manhattan's busiest blocks (West 34th Street, Eighth Avenue, Fifth Avenue) 6 to 12 times too low, and quiet streets in the outer boroughs (Richmond Hill Road and Forest Avenue on Staten Island, Merrick Boulevard in Queens) 4 to 6 times too high. Across locations, how far off the model is correlates with the observed volume at -0.80, and its log totals vary about 60% as much as the observed ones (standard deviation 0.65 against 1.06). Melbourne has seen volumes like these: per sidewalk, Midtown's weekday evening hours carry 2,300 to 3,400 people, close to Melbourne's busiest sensors (up to about 2,900 an hour since 2022). The model doesn't recognise those blocks as Melbourne-busy, so whatever makes a street busy in Melbourne doesn't reach New York through the features.
- **So calibration helps little.** One city-wide scale removes the overall offset (predictions are about 38% low, a log ratio of -0.48). The spread, which is most of the error, stays. More locations help slowly: the calibrated error is 0.939 with 1 location, 0.848 with 2, 0.837 with 3, 0.820 with 5, 0.810 with 10 and 0.803 with 20. A scale plus a slope on log predictions, fitted on the same locations, does no better (0.840 with 5, 0.794 with 20), because the ranking itself is weak.
- **The learned model adds over network structure alone.** Space Syntax, fitted on Melbourne the same way it is in training, ranks NYC's streets at 0.21, and betweenness ranks them backwards (-0.12). So the model's extra ranking must come from its other features: amenities, transit stops, land cover, buildings and the hourly features.
- **Low absolute error isn't a good sign here.** Betweenness has the lowest uncalibrated log error (0.796) while ranking streets backwards. Its predictions barely vary between locations (a standard deviation of 0.41 in log totals, against 1.06 observed), so its errors stay moderate. That's why rank correlation is the headline measure for this test, as the data card says.
- **Including the bridges and greenway flatters the result.** On all 113 locations the model reaches 0.51 (Space Syntax 0.42), because bridge paths are far quieter than commercial streets, which makes them easy to rank. The street-only number is the fair one.

## How it was run

1. **Snapping.** NYC DOT counts both sidewalks of a street at a mid-block screenline, while Melbourne's sensors mostly count one footpath. So each count point is snapped to the street it names (the nearest road whose name matches, else the nearest road), and the nearest sidewalk on each side that runs along it. The two sidewalks' predictions are summed. 98 of the 100 street locations have a sidewalk on both sides. The other 16 points (13 bridges, the Hudson River Greenway, the Staten Island ferry walkway and one pedestrian street) use their nearest path once. The snapped segments are in [units.csv](nyc_transfer/units.csv).
2. **Count days.** The exact count dates aren't published: one weekday and the adjacent Saturday in May and September or October. The model predicts every Tuesday to Thursday of the month that isn't a public holiday, and every Saturday, with that day's hourly weather (ERA5 via Open-Meteo, at NYC's centre point). A window's prediction is the sum over its hours, averaged over the candidate days.
3. **Features.** Built as in training (`src/features/counts_hourly.py`), from the NYC graph and segment features built by `stoa_site_build`. Calendar features Melbourne has and NYC doesn't are labelled assumptions:
   - **School term** is set on. Every count month is inside New York City's public school year.
   - **University teaching and exams** are left missing, as in Melbourne's years before its university calendar starts (2009 to 2014). Setting teaching on instead moves the street result from 0.37 to 0.38 ([uni_teaching/](nyc_transfer/uni_teaching/)).
   - **COVID period** is off. The headline rounds are all after Melbourne's COVID period.
   - **Events** are none. NYC has no event log. Checking whether an event (at Madison Square Garden, say) fell on a count day isn't possible either, because the counts carry month labels, not dates.
   - **Tram stops** are at the cap distance, since NYC has none.
4. **Baselines.** Space Syntax and betweenness are fitted on every Melbourne fold sensor, as the final model is, and predict NYC from its network metrics and Melbourne's hour-of-week profile.
5. **Scores.** Rank correlation uses each location's mean log total over the rounds, per window, so the gap between busier and quieter windows can't inflate it. Calibration fits one city-wide scale (the mean log ratio) on k random locations' totals and scores the other locations, over 500 draws, reporting the median.

## Sensitivity

| Run | Locations | Rank correlation (v2) | log MAE (v2) | After 5-location scale (v2) |
|---|---|---|---|---|
| Headline: streets, rounds since 2022 | 97 | 0.37 (0.36) | 0.865 (0.865) | 0.820 (0.823) |
| University teaching set on | 97 | 0.38 (0.38) | 0.851 (0.841) | 0.815 (0.812) |
| Streets, every round since 2007 (37 rounds) | 98 | 0.32 (0.33) | 0.930 (0.931) | 0.858 (0.865) |
| All locations, rounds since 2022 | 113 | 0.51 (0.51) | 0.891 (0.896) | 0.862 (0.869) |

The result doesn't hinge on the assumptions. Older rounds score a little worse: the OSM snapshot is from 2026, and the oldest counts are 19 years earlier.

## Limits

- The count days are estimated, so each prediction averages over 4 to 15 candidate days. Rank correlation, which compares locations, is barely affected. Absolute error carries some of it.
- Summing two sidewalks assumes Melbourne's sensors each count one footpath. About two thirds are matched to sidewalks; the rest sit on other footways, streets or paths. That affects the city-wide scale, which calibration removes, more than the ranking.
- The 80% bounds are hourly bounds summed over a window, which is wider than a true 80% interval on the total, so the 0.83 coverage overstates how well calibrated the intervals are.
- v3 has v2's features and parameters, and v2's final fit was the same as v1's. A champion retrained the same way on newer counts will likely score about the same here; a change to the features or parameters is what could move the result.

## What this means for the project

The project's claim (CLAUDE.md, "Generalization") was that the model learns patterns in Melbourne, the within-city test covers unfamiliar areas, the cross-city test covers a new city, and a few local counts close much of the gap. On NYC, the first three parts hold only weakly and the last doesn't: the model ranks the city's streets better than network structure alone, but a few local counts don't fix a range much wider than the model's predictions. Under core rule 10, the write-up shouldn't claim the model works in other cities as it stands.

Next steps worth trying:
- Train with features that carry scale across cities: residential and job density near the segment, and transit ridership at nearby stations. The OSM features describe what's there, not how many people use it.
- Calibrate with more than a city-wide scale: per-borough or per-density-tier scales, which a city with a few dozen counts could fit.
- Check the hourly shape on NYC's four automated counters (bridges and waterfront paths, so atypical), which the data card set aside for exactly this.
- Repeat the test for every new champion, logged to MLflow with the model it scored.

## Running it

```
.venv/bin/python -m src.ingest.weather --site nyc     # NYC hourly weather, if not pulled
.venv/bin/python -m src.models.flow.transfer_nyc --model-uri models:/stoa-flow-portable@champion
.venv/bin/python -m src.models.flow.transfer_nyc --model-uri <release>/portable/model   # a published release
.venv/bin/python -m src.models.flow.transfer_nyc --model-uri <uri> --uni-teaching    # sensitivity
.venv/bin/python -m src.models.flow.transfer_nyc --model-uri <uri> --since 2007      # every round
.venv/bin/python -m src.models.flow.transfer_nyc --model-uri <uri> --split report --final   # once, at the end
```

The default `--split selection` scores the selection half only (`configs/transfer.yaml`, `split`), which may be scored as often as needed. The report half and all locations need `--final`. The headline numbers above are on all locations; both runs predate the split reaching main.

`--model-uri` also takes a downloaded model directory, such as a published release's `portable/model/` (the v3 run used one), and `--weather-dir` a folder of `nyc_openmeteo_<year>.json` files. It needs the NYC graph and features (`stoa_site_build` with `site=nyc`) and takes about a minute. Outputs go to `data/models/transfer/nyc/<split>/` (or `<output-dir>/transfer/nyc/<split>/` with `--output-dir`): `units.csv`, `totals.csv`, `calibration.csv` and `summary.json`. A model registered before the interval bundle (v1) is scored on its mean predictions only.
