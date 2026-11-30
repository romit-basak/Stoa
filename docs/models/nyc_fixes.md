# Fixes for the NYC transfer test

The first cross-city test ([nyc_transfer.md](nyc_transfer.md)) found that the portable model, trained on Melbourne, ranks New York's street locations at 0.36 and compresses their range: Midtown comes out 6 to 11 times too low, and quiet outer-borough streets 3 to 5 times too high. This study tried five fixes, cheapest first, and scored them under two protocols that were fixed before any fix was scored. Run on 29 November 2026, branch `romit/nyc-fixes`.

**NYC's counts never trained a model.** In protocol B they chose between candidates and fitted calibration scales, all on the selection half. The report half was scored once, at the end. Every model here was fitted on Melbourne's counts only (CLAUDE.md, "Generalization").

## Summary

- **Neither protocol beat the registered model by much on the report half.** Uncalibrated, protocol A's final model ranks the report half's 49 street locations at 0.43 with log MAE 0.715. Protocol B's (the baseline: it kept no fix) ranks them at 0.52 with log MAE 0.733. The registered v2 model scores 0.49 and 0.746. On all 97 street locations protocol A scores 0.32 and 0.844, against v2's 0.36 and 0.865.
- **The calibration story doesn't hold in New York.** Protocol B's final step, one city-wide scale fitted on the selection half, raises the report half's error from 0.733 to 0.888. Per-tier and per-borough scales also do worse than no calibration. Even scales fitted on the report half's own locations never beat leaving it uncalibrated. The model's error in New York depends on the neighbourhood (Midtown is about 4 times too low; Lower Manhattan and Downtown Brooklyn are about right), so a scale fitted on one set of streets doesn't carry to another.
- **What helps Melbourne's unseen precincts mostly hurt New York's ranking.** Protocol A, deciding on Melbourne alone, kept four of five fixes and cut the held-out precinct error from 1.099 to 0.920, the best any portable model has scored (the rich model scores 0.878). Along the way the NYC selection-half ranking fell from 0.37 to about zero and then recovered to 0.28 once monotone constraints went in.
- **Why, in one line:** Melbourne's sensors span a narrow band of urban intensity around the CBD, so the model learns what varies there (hour, weather, small-scale layout) and not the city-wide gradient that dominates New York. On the selection half, built-up volume alone ranks NYC's locations at 0.85 and the number of rail routes within 800 m at 0.83, against the model's 0.37. In Melbourne the same features relate to volume at only 0.2 to 0.55.
- **The most promising change came from outside both protocols:** GHSL built-up volume with monotone constraints, on the baseline. It reaches 0.51 on the selection half and 0.53 on the report half (log MAE 0.702), the best of any model on both. The one-at-a-time rule couldn't find it, because GHSL made things worse until the constraints went in. It is reported as post hoc, not as a protocol result.

Under core rule 10, none of this supports a claim that the model works in other cities. It supports one claim: the model ranks New York's streets better than network structure alone (Space Syntax 0.21, betweenness -0.12 on all 97), and the fixes here move that ranking by less than the gap between the two halves.

## Setup

### Two protocols

- **Protocol A, "general case":** fixes are chosen using Melbourne only. The deciding scores are buffered location-fold CV (`log_mae_cv`) and the held-out precincts (`log_mae_holdout`) for the portable variant. NYC is scored once, at the end, on the final protocol-A model. A fix that restricts or reworks something (percentiles, dropped features, constraints) is kept if neither score gets worse by more than 0.01. A fix that adds something (features, row weights) must also improve their mean by at least 0.005.
- **Protocol B, "calibration story":** fixes are chosen on NYC's selection half. A fix is kept if the rank correlation rises by at least 0.02 without the calibrated error (one city-wide scale fitted on 5 random selection locations) rising by more than 0.01, or the calibrated error falls by at least 0.02 without the rank correlation falling by more than 0.01, and Melbourne's CV error doesn't rise by more than 0.03.

Fixes are cumulative within each protocol. When the protocols disagree, each chain continues from its own last kept model, so later candidates come in an `_a` and a `_b` version. The rules are in `configs/transfer.yaml` (`fixes`), committed with the split before anything was scored. `python -m src.models.flow.nyc_fixes decide` applies them to the ledger and writes [decisions.csv](nyc_fixes/decisions.csv).

### The split

NYC's 114 count locations were split into a selection half (55; 48 street locations with counts since 2022) and a report half (59; 49 street locations). Locations within 1 km of each other share a group (single linkage) and stay on one side. Groups were assigned largest first to keep every borough evenly split (seed 7374): Manhattan 18 and 18, Brooklyn 13 and 13, Queens 13 and 12. The East River bridges link Lower Manhattan and Downtown Brooklyn into one group of 19, which went to the report half. Midtown (a group of 18) went to the selection half. The lists are in `configs/transfer.yaml` (`split`), and a test checks that `transfer_nyc.split_locations` still reproduces them. `transfer_nyc --split report` and `--split all` refuse to run without `--final`.

### The harness

`src/models/flow/nyc_fixes.py` refits the portable LightGBM model (v2's tuned parameters) for each candidate, on the same buffered fold plan as `train` (5 folds, 600,000 rows per fold, seed 7), then fits it on every fold sensor (2,000,000 rows) and scores the holdout precincts as `select` does. The final fit predicts NYC's selection half with the transfer test's code (`transfer_nyc.prepare`). Each candidate is logged to a local MLflow store (experiment `stoa-flow-nyc-fixes`; nothing was registered) and added to the [ledger](nyc_fixes/ledger.csv).

The harness baseline doesn't match v2 exactly: it is refitted on the hourly table of 20 November, four days newer than v2's. Its CV error is 0.882 (v2's buffered runs: about 0.885), its precinct error 1.099 (v2: 1.017; the extra post-Metro-Tunnel weeks are harder), and its NYC selection-half rank correlation 0.37 (v2's saved predictions: 0.30).

## Ledger

Selection-half scores are on its 48 street locations. "After 5-location scale" is the log MAE on the other selection locations after one city-wide scale fitted on 5 random ones (median of 500 draws).

| Candidate | Built on | CV log MAE | Precincts log MAE | NYC sel. rank corr. | NYC sel. log MAE | NYC sel. after 5-location scale | A | B |
|---|---|---|---|---|---|---|---|---|
| `baseline` | | 0.882 | 1.099 | 0.37 | 0.958 | 0.766 | start | start |
| `relative` | baseline | 0.886 | 1.099 | 0.21 | 0.976 | 0.829 | kept | dropped |
| `shift_a` | relative | 0.881 | 1.079 | -0.03 | 1.024 | 0.905 | kept | |
| `shift_b` | baseline | 0.888 | 1.088 | -0.06 | 1.015 | 0.882 | | dropped |
| `routes_a` | shift_a | 0.887 | 1.014 | 0.10 | 1.006 | 0.857 | kept | |
| `routes_b` | baseline | 0.882 | 1.030 | 0.13 | 1.088 | 0.837 | | dropped |
| `ghsl_a` | routes_a | 0.876 | 0.977 | -0.06 | 0.991 | 0.890 | kept | |
| `ghsl_b` | baseline | 0.882 | 0.999 | 0.06 | 0.948 | 0.811 | | dropped |
| `floor_a` | ghsl_a | 0.896 | 0.952 | -0.04 | 1.012 | 0.886 | dropped | |
| `floor_b` | baseline | 0.885 | 1.021 | 0.15 | 1.037 | 0.826 | | dropped |
| `monotone_a` | ghsl_a | 0.869 | 0.920 | 0.28 | 0.976 | 0.781 | kept | |
| `monotone_b` | baseline | 0.867 | 1.052 | 0.37 | 0.939 | 0.754 | | dropped |
| Tiers (fix 5) on `baseline` | | | | | 0.765 tiered, 0.746 city-wide | | curve only | dropped |
| `diag_rework_only` | baseline | 0.880 | 1.076 | 0.17 | 1.051 | 0.818 | diagnostic | diagnostic |
| `diag_ghsl_monotone` | ghsl_b | 0.867 | 0.941 | 0.51 | 0.930 | 0.713 | diagnostic | diagnostic |
SEED_ROWS

The fix 5 row is scored differently: over 500 random halves of the selection half, scales are fitted on one half and the other is scored ([tiers_selection_baseline.json](nyc_fixes/tiers_selection_baseline.json)).

**How noisy are these numbers?** SEED_NOTE

## The fixes

### 1. Within-city percentiles

Network metrics (every radius), node degree and amenity counts were replaced by their percentile among all of the city's graph segments (crossings aside), so a street is described by how central or busy it is relative to its own city (CLAUDE.md, "Shape vs. scale"). Within one city this is a monotone transform, so the Melbourne fit barely changes (CV +0.004, precincts +0.000). Protocol A kept it. On NYC's selection half the rank correlation fell from 0.37 to 0.21, and protocol B dropped it.

The reference population is likely the problem. Melbourne's graph covers about 11 by 11 km of inner Melbourne; New York's covers all five boroughs. A Midtown block is at the top of New York's distribution, as a CBD footpath is of Melbourne's, but a Brooklyn high street sits much lower in New York's than an equivalent street would in inner Melbourne's. Mid-rank percentiles also turn the many zero counts of small-radius amenities into city-specific values, which the shift diagnosis later picked up.

### 2. Feature shift

A LightGBM classifier told Melbourne's segments from New York's, using segment features only, on every segment within 200 m of a count location in each city: 15,949 in Melbourne and 26,074 in New York ([shift_baseline.csv](nyc_fixes/shift_baseline.csv), [shift_relative.csv](nyc_fixes/shift_relative.csv)). Its spatially grouped CV AUC was 1.00.

- **`tram_stop_dist_m` separates the cities almost perfectly** (shift 0.99): New York has no trams, so it sits at the 2,000 m cap everywhere, which in Melbourne only the urban fringe does. The fix merged trams into `bus_stop_dist_m` as the nearest on-street stop (merged shift 0.17) and dropped the tram feature.
- Then, under a rule written before any fix 2 candidate was scored, features with shift of at least 0.5 and under 1% of mean |SHAP| were dropped: angular integration at all three radii, long-radius total depth and reach, and fountain and toilet counts (chain B), or four small-radius amenity percentiles (chain A).
- No segment feature carries more than 3.3% of mean |SHAP|; the hourly features carry most of the model.

Protocol A kept it (precincts 1.099 to 1.079). On the selection half the rank correlation fell to about zero in both chains, and protocol B dropped it. The diagnostic `diag_rework_only` shows that the tram rework alone takes the selection rank correlation from 0.37 to 0.17, so most of the damage comes from the rework.

**Importance weighting was skipped.** Even after the rework and drops the classifier's AUC stays at 0.999 or higher, so every Melbourne sensor gets p(NYC) near zero, every density-ratio weight hits the same floor, and the weights are all equal. Weighting can't work when no Melbourne sensor looks like a New York one.

### 3. Features that carry scale

Three sources were checked for licences first ([data_licenses.md](../data_licenses.md)):

| Source | Licence | Decision |
|---|---|---|
| Transport Victoria GTFS (Melbourne timetable) | CC BY 4.0 | Permissive, but not used: a frequency feature needs New York's timetable too |
| MTA GTFS (New York timetable) | MTA's own terms: allow re-hosting, forbid modifying the data, silent on commercial use and derived products, can change at any time | **Skipped: unclear** |
| GHSL R2023A population and built-up volume, 100 m | CC BY 4.0 | Used ([data card](../data_cards/ghsl.md)) |
| WorldPop 100 m population | CC BY 4.0 | Not needed (GHSL covers it) |
| OSM building footprints and heights | ODbL (already in use) | Used |
| OSM public transport route relations | ODbL (already in use) | Used as a stand-in for timetable frequency |

Each feature set was added and decided one at a time (`src/models/flow/nyc_extras.py`), and all are declared portable features that carry no IDs, coordinates or dates:

- **Transit routes** (`routes_surface_400`, `routes_rail_800`): distinct bus or tram routes stopping within 400 m and rail routes within 800 m, from OSM route relations. Protocol A kept them (precincts 1.079 to 1.014); protocol B dropped them (selection rank correlation 0.13). Melbourne's radial network puts a median of 31 rail routes within 800 m of its sensors; the median New York count point has 5.
- **GHSL** (residents, built-up volume, non-residential volume, each within 250, 500 and 1000 m). Protocol A kept it (precincts to 0.977); protocol B dropped it (0.06).
- **OSM floor area** (footprints times floors within 200 and 400 m). Both protocols dropped it: for A, CV rose 0.020. Heights are tagged on most New York buildings and few Melbourne ones, so the feature measures tagging as much as buildings.

### 4. Monotone constraints

Closer stops, more routes, more shops and cafés and more built-up volume were constrained never to lower the prediction (LightGBM `monotone_constraints`, method `advanced`). Melbourne improved in both chains: chain A's precincts went from 0.977 to 0.920 and CV from 0.876 to 0.869, and chain B's CV from 0.882 to 0.867. Protocol A kept it. In chain A the NYC selection rank correlation recovered from -0.06 to 0.28. In chain B the NYC gains (+0.006 rank, -0.011 calibrated error) fell short of the thresholds, so protocol B dropped it.

The diagnostic `diag_ghsl_monotone` puts GHSL and the constraints together on the baseline. It scored best on the selection half on both deciding measures (0.51 and 0.713), with Melbourne CV 0.867 and precincts 0.941. GHSL alone made the NYC ranking worse; with the constraints it made it better. A rule that adds one fix at a time can't find that.

### 5. Calibration by density tier

Locations were split into quiet, medium and busy terciles by the model's own predicted total, so tiering needs no counts. Each tier got its own scale from the calibration locations, with the city-wide scale standing in for a tier with fewer than 2 of them. On the selection half, protocol B's check (fit on random halves, score the other) found the tiered scales worse than one city-wide scale (0.765 against 0.746, tiers better in 40% of draws), so B dropped them. For protocol A it is reported as a curve below.

### 6. More cities

Scoped only, in the proposal section at the end.

## Final results on the report half

Scored once, with `python -m src.models.flow.nyc_calibrate final --a monotone_a --b baseline --extra diag_ghsl_monotone --final`, after the final choices were committed ([final.json](nyc_fixes/final.json), [final_curves.csv](nyc_fixes/final_curves.csv)). Street locations with counts since 2022.

| Model | Report half: rank corr. | log MAE, uncalibrated | One city-wide scale from the selection half | Tier scales from the selection half |
|---|---|---|---|---|
| Protocol A final (`monotone_a`) | 0.43 | **0.715** | 0.861 | 0.760 |
| Protocol B final (`baseline` + city-wide scale) | 0.52 | 0.733 | **0.888** (B's final) | 0.846 |
| Registered v2 (the first transfer run) | 0.49 | 0.746 | 0.887 | 0.862 |
| Post hoc: `diag_ghsl_monotone` | 0.53 | 0.702 | 0.822 | 0.862 |

Protocol A on all 97 street locations, next to the first run:

| | Rank corr. | log MAE | After one city-wide scale from 5 random locations |
|---|---|---|---|
| Registered v2 (21 November) | 0.36 | 0.865 | 0.823 |
| Protocol A final | 0.32 | 0.844 | 0.812 |

Protocol A's calibration curve on the report half, with k random selection-half locations (median of 500 draws):

| k | 1 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| City-wide scale | 1.039 | 0.951 | 0.886 | 0.865 | 0.855 | 0.859 |
| Tier scales | 1.039 | 0.951 | 0.881 | 0.847 | 0.804 | 0.769 |

Every point is worse than the uncalibrated 0.715.

### Why calibration hurts here

The two halves are offset differently. The selection half's predictions are about 2.2 times too low overall (median log ratio -0.78), most of it Midtown. The report half's are about right (protocol A: -0.10; B: +0.01). A scale fitted on the selection half drags the report half down, and tier scales only partly undo it.

Two more checks, both decided after seeing the report-half results and so post hoc ([locality_post_hoc.json](nyc_fixes/locality_post_hoc.json), [within_report_curve_post_hoc.csv](nyc_fixes/within_report_curve_post_hoc.csv)):

- **Per-borough scales** fitted on the selection half's locations in each borough also do worse (protocol A: 0.777, against 0.715 uncalibrated). Manhattan's selection locations are Midtown, 4.1 times too low (log ratio -1.41); its report locations are Lower Manhattan, 1.35 times too low (-0.30). A borough is too coarse to count as a locality.
- **Scales fitted on the report half's own locations** (k random report locations, scored on the rest) never beat uncalibrated either: protocol A goes from 0.884 at k = 1 to 0.731 at k = 20. Once the offset is near zero, a scale only adds noise.

So the story "a little local calibration data meaningfully improves performance in your locality" can't be told from New York with these models. What New York shows is that the model's error varies more between neighbourhoods than one scale can absorb. Melbourne's own calibration curve (per sensor, `docs/models/flow_model.md`) is a different case: there each sensor is scaled to its own first weeks of counts.

## Disclosures

- A dry run of the final scoring, with the report half swapped for the selection half, still read the registered v2 model's saved totals for every location, so v2's report-half numbers were seen before the report half was scored. Every choice had been committed by then (`configs/nyc_fixes.yaml`, `final`), and none depends on them.
- The first `final` run dropped the post-hoc model because of a bug in its command-line wiring. It was fixed and rerun; protocol A's and B's numbers came out identical.
- Protocol B used the selection half for 7 decisions (and 3 diagnostics), on 48 locations. The selection-half numbers are optimistic for whichever candidate the rules favoured; the report-half numbers aren't.

## What the team should decide

1. **Which result to report.** Protocol A's final model is the best Melbourne portable model so far (precincts 0.920 against 1.099 for the refitted baseline and 1.017 for v2) and ranks New York about as well as v2. If it replaces the portable champion, it needs the usual `train`, `select` and registry run on main, and its new inputs (GHSL tiles, OSM route stops) need DVC tracking and a step in the pipeline.
2. **Whether to drop the claim** that a few local counts close much of the gap in a new city. New York doesn't support it; the README and `docs/PROJECT_CONTEXT.md` (section 13) state it as a goal.
3. **GHSL with monotone constraints** (post hoc here) deserves a fresh test with its own pre-registered rule, ideally on a third city, since the NYC report half has now been seen.
4. **MTA GTFS:** ask MTA for written confirmation if timetable frequency is wanted; Transport Victoria's feed is already CC BY 4.0.
5. **More cities** (below), which is the change most likely to teach the model the gradient New York needs.

## Proposal: more cities (fix 6, scoped only)

PROPOSAL

## Running it

```
export MLFLOW_TRACKING_URI=sqlite:///$PWD/mlruns/mlflow.db       # local store only
.venv/bin/python -m src.models.flow.nyc_fixes run baseline relative   # score candidates
.venv/bin/python -m src.models.flow.nyc_fixes decide                  # apply the rules
.venv/bin/python -m src.models.flow.nyc_shift diagnose --spec baseline --importance-from baseline
.venv/bin/python -m src.models.flow.nyc_calibrate tiers baseline
.venv/bin/python -m src.models.flow.nyc_calibrate final --a monotone_a --b baseline --extra diag_ghsl_monotone --final   # once
```

Candidates are in `configs/nyc_fixes.yaml`. The GHSL tiles go in `data/raw/ghsl/tif/` (see the data card). Route stops are read from the OSM extracts and cached in `data/processed/features/<site>/nycfix_route_stops.parquet`. Each candidate takes about 4 minutes on a laptop.
