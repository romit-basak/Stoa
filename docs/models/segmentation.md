# Path segmentation

Detects walkable paths in aerial imagery of the NEU Boston campus, looking especially for paths OSM doesn't have (desire lines, unmapped footways), and turns the detections into candidate graph edges for a planner to confirm. Code is in `src/models/segmentation/`, settings in `configs/segmentation.yaml`, tests in `tests/models/segmentation/`. This is Tier 1 item 5 (`PROJECT_CONTEXT.md` section 11); the fallback if it underperforms is OSM paths only.

Where it stands on 2026-12-02: on held-out campus blocks the U-Net agrees with OSM far better than the pixel baseline (pixel F1 0.63 against 0.35; 82% of mapped path length found within 1.5 m, against 70%). It finds sidewalks and crossings well (90%) and off-street footways much less well (57%). **The informal-path criterion (recall >= 0.7) is not met:** recall of known informal paths in the NEU test blocks is 0.45 (seed mean; 0.43 for the averaged model) over 45 ways and 2.0 km, and 0.43 (seed mean) over all 72 held-out informal ways in the wider area. With so few ways, and many of them not visible in the imagery, the criterion is only roughly testable here. Of the top 40 held-out candidates that OSM doesn't have, the agent's visual audit judged 23 to be visible paths, 10 unmapped sidewalks or plaza edges, 2 alleys, 4 false positives and 1 a mapped path drawn off its line. The output is usable as a list of candidates for a planner to check. It is not good enough to add paths to the graph without that check, so the default graph stays OSM-only (the stated fallback).

This deviates from `PROJECT_CONTEXT.md` section 6.2 ("fine-tune a pretrained segmentation model"): the model is trained from scratch, because ImageNet weights are non-commercial and other pretrained weights need a team decision ("Pretrained weights" below).

## Pipeline

| Step | Module | Output (under `data/`, not in git) |
|---|---|---|
| Imagery mosaic, OSM labels, block splits | `prepare` | `interim/segmentation/<site>/`: `mosaic.tif`, `labels.tif`, `split.tif`, `blocks.parquet`, `osm_ways.parquet`, `split_stats.json` |
| Extra MassGIS tiles (only for the wider area) | `extra_imagery` | `raw/imagery_extra/` with its `MANIFEST.json` |
| Per-pixel LightGBM baseline | `baseline` | `predictions/lgbm_<image>.tif`, `models/segmentation/<site>/lgbm_<image>.txt` |
| U-Net, one run per seed | `train` | `predictions/unet_<image>_s<seed>.tif`, `models/segmentation/<site>/unet_<image>_s<seed>.pt` |
| Metrics on held-out blocks, seed averaging | `evaluate` | `results/<model>_test.json`, `results/summary_test.json` |
| Candidate lines | `vectorize` | `processed/features/<site>/detected_paths.parquet` |
| Augmented graph copy | `augment` | `interim/segmentation/<site>/graph_augmented/` |
| Crops for the visual audit | `audit` | `interim/segmentation/<site>/audit/` |
| Block map, reliability figure, tables | `report` | `docs/models/figures/segmentation_*.png` |

Commands are in the README ("Running steps by hand"). U-Net runs and every evaluation are logged to MLflow in a local SQLite store, `data/models/segmentation/mlruns/mlflow.db` (gitignored; MLflow 3 keeps the plain file store in maintenance mode), experiment `stoa-segmentation`; metrics are also written as JSON next to each prediction. The `train.yml` workflow ignores pushes under `src/models/segmentation/`, so this code never triggers a flow-model retrain.

Install the `segmentation` extra in its own environment. With torch installed next to the flow-model code, `tests/models/test_flow_mitigate.py` crashes with a segmentation fault on macOS (it passes in an environment without torch), most likely the OpenMP clash between torch and LightGBM. The Docker image installs only the core dependencies, and the U-Net tests run torch in a subprocess for the same reason.

## Input imagery

- Primary: MassGIS 2025 leaf-off orthos (acquired 2025-03-18 to 2025-04-23, 15 cm, RGBN, public domain, credit MassGIS). Leaf-off, so paths under deciduous trees are visible. The 8 tiles around the campus cover 4.5 x 4.5 km less one corner tile; 12 more tiles of the same flight make the wider training area (below).
- Read straight from the zips through GDAL's `/vsizip/`, at 30 cm: the JPEG 2000 decoder reads a reduced-resolution level, so a tile takes under a second and nothing is unpacked. The mosaic is one deflate-compressed GeoTIFF on a grid in EPSG:6348 snapped to 30 cm (505 MB for the 8 tiles). 15 cm was not tried (see "Not done").
- NAIP 2023 leaf-on (0.3 m, the portable input for other US sites) is put on the same grid with `prepare --naip` for a comparison. It covers only the OSM site bbox, about a quarter of the MassGIS area.

## Labels from OSM

OSM is ODbL; the labels are a derived database used only for training and evaluation here. Every way with a `highway` tag (and every parking or pedestrian area) in the imagery extent is read from the pinned NEU extract (`data/raw/osm/neu_boston.osm.pbf`, which covers -71.3 to -70.82, 42.18 to 42.59) and drawn on the grid:

| Class | What | Width |
|---|---|---|
| 1 path | footway (sidewalk, crossing, traffic island, plain), path, pedestrian, steps, track, bridleway, cycleways with foot access tagged | per type, 1.5 to 4 m, or the way's own `width` tag between 0.8 and 25 m |
| 2 road | road types at their carriageway width (4 m service to 14 m motorway); surface parking areas | per type |
| 255 ignored | the 1.2 m beyond every labelled edge; a 3.5 m strip outside each road edge where unmapped sidewalks may run; ways hidden from above (`tunnel`, `covered`, `indoor`, `layer<0`); cycleways without foot access; pedestrian areas | |
| 0 background | everything else | |

Later layers overwrite earlier ones, so a mapped sidewalk inside a road's side strip is path and a crossing is path where it crosses the road. Garages and underground car parks (`parking=multi-storey|underground|rooftop`) are left out. Corridors and elevators are skipped. The rules are in `labels.classify` and tested in `tests/models/segmentation/test_labels_splits.py`.

A spot check of the label raster against the 2025 imagery on campus showed the lines lying on the visible paths, within about a metre.

The labels are noisy, and the evaluation is built around that. Any path OSM misses is labelled background, so a correct detection of an unmapped path counts as a false positive in pixel metrics. OSM lines can also sit a metre or two off the imagery and their widths are guesses. Hence:
- the ignore bands above, so the model is neither rewarded nor punished at uncertain edges;
- a relaxed pixel F1 that counts a match within 1.5 m;
- recall of known paths measured along OSM lines with a 1.5 m tolerance, which doesn't depend on widths;
- a visual audit of the detections OSM doesn't have, since pixel precision can't tell a missed path from a false alarm.

Known informal paths, for the recall criterion, are OSM ways with `informal=yes`, or highway `path`, `footway`, `track` or `bridleway` with `surface` in dirt, ground, grass, earth, unpaved, compacted, gravel, fine_gravel, mud, sand or woodchips. Most of the ones near campus are gravel or dirt paths in the Back Bay Fens, the Riverway and along the Charles.

## Splits: by location (core rule 2)

The grid is cut into 300 m blocks aligned to multiples of 300 m in map coordinates. Blocks touching the campus core (-71.0935 to -71.0855, 42.3370 to 42.3420: the central quads between Huntington Ave and Columbus Ave) go to **test**. Every other block draws a number in [0, 1) from a hash of the seed and its position: below 0.18 is test, the next 0.12 is val, the rest train. Because the draw depends only on the block's position, the wider area below gives every NEU block the same split as the NEU-only grid (checked: all 200 usable NEU blocks match).

Wherever blocks of different splits meet, 20 m on each side is left out of every split (a 40 m gap). Training patches (256 x 256 px, 77 m) are drawn only where every pixel is in a training block, so no training patch contains a val or test pixel. Val is used only for the best epoch and for the probability threshold; every number below is on test blocks.

| Area | Train | Val | Test | Gap (unused) |
|---|---|---|---|---|
| NEU (8 tiles) | 127 blocks, 10.36 km2 | 22 blocks, 1.55 km2 | 51 blocks, 3.77 km2 | 2.33 km2 |
| Wider area (20 tiles) | 332 blocks, 27.29 km2 | 68 blocks, 4.86 km2 | 100 blocks, 7.31 km2 | |

OSM path length in the NEU blocks: 304 km train, 51 km val, 116 km test (about 5.5% of labelled pixels are path, 18-20% road). Known informal paths: 50 ways (3.6 km) in train, 7 in val, 50 (2.4 km) in test.

![NEU block split](figures/segmentation_blocks_neu_boston.png)

![Wider-area block split](figures/segmentation_blocks_boston_ext.png)

## Models

| Name | Trained on | Notes |
|---|---|---|
| `lgbm_mosaic` | NEU training blocks, 900k class-balanced pixels | Baseline: LightGBM, 3 classes, 400 trees, on R, G, B, NIR, NDVI, brightness, gradient, and local mean and spread of brightness, NDVI and NIR in 5, 15 and 41 px windows. Runs in its own process (LightGBM and torch deadlock on OpenMP together on macOS). |
| `unet_neuonly_s0` | NEU training blocks | U-Net, one seed, uniform patch sampling |
| `unet_mosaic_s0` | Wider-area training blocks | U-Net, one seed, uniform patch sampling |
| **`unet_mosaic_off_s{0,1,2}`** | Wider-area training blocks | **Final model.** U-Net, three seeds, 60% of patches drawn from those containing an off-street path; `unet_mosaic_off_mean` averages the three probability maps |

The U-Net has 4 levels and 16 base channels (1.9M parameters); 24 channels doubled the step time on MPS. Training: 30 epochs of 2,400 random 256 x 256 patches (batch 12), AdamW with a one-cycle learning rate peaking at 0.002, cross-entropy with the path class weighted 3x plus a soft Dice term on the path class, random flips, 90-degree rotations and brightness/contrast jitter. The epoch with the best path F1 on 240 fixed val patches is kept. The probability threshold is the one with the best path F1 on the val blocks.

### Why the wider area

The NEU test blocks hold only 50 known informal ways, so 12 more MassGIS tiles of the same flight were pulled (data card note in `docs/data_cards/neu_boston.md`) for more training area and more held-out informal paths. Because splits are by block position, every NEU block kept its split. On the NEU test blocks the wider area did not improve pixel agreement (F1 0.635 against 0.644 for the NEU-only model, one seed each); it did help on the wider area's own test blocks (0.569 against 0.539). On NEU, more training area didn't help; what the labels and imagery show looks like the limit.

### Why oversample off-street paths

Sidewalks and crossings are about two thirds of the labelled path length, and the first U-Nets found them at 90% but off-street footways at about 50%. Drawing 60% of patches from those containing an off-street path raised known-path recall and informal recall, at a cost of about 1 point of pixel F1. The three seeds of the final model span less than that difference (below), but the comparison with uniform sampling is a single seed.

## Results on held-out blocks

All numbers are on test blocks, against OSM labels, scored on the wider grid so every model is measured on the same pixels (the NEU-only models score within 0.002 of their NEU-grid scores). "Known-path recall" is the share of OSM path length within 1.5 m of a predicted path pixel. "Informal recall" is the same for known informal paths (the >= 0.7 criterion). Seed means are over `unet_mosaic_off_s0..2`, range in brackets.

**NEU test blocks** (51 blocks, 3.8 km2; 45 informal ways with length inside the scored pixels, 2.0 km):

| Model | Pixel F1 | Pixel IoU | Relaxed F1 (1.5 m) | Known-path recall | Informal recall | ECE |
|---|---|---|---|---|---|---|
| `lgbm_mosaic` (baseline) | 0.353 | 0.214 | 0.450 | 0.699 | 0.537 | 0.182 |
| `unet_neuonly_s0` | 0.644 | 0.475 | 0.715 | 0.809 | 0.361 | 0.033 |
| `unet_mosaic_s0` | 0.635 | 0.465 | 0.709 | 0.798 | 0.393 | 0.029 |
| `unet_mosaic_off`, seed mean | 0.626 [0.624-0.628] | 0.456 [0.454-0.457] | 0.704 [0.702-0.706] | 0.819 [0.812-0.824] | 0.450 [0.440-0.461] | 0.039 [0.036-0.041] |
| `unet_mosaic_off_mean` (averaged) | 0.634 | 0.465 | 0.713 | 0.808 | 0.430 | 0.039 |

**Campus core** (the 8 test blocks on the central campus; 14 informal ways, 0.4 km, mostly gravel footways):

| Model | Pixel F1 | Known-path recall | Informal recall |
|---|---|---|---|
| `lgbm_mosaic` | 0.319 | 0.573 | 0.338 |
| `unet_mosaic_s0` | 0.573 | 0.633 | 0.152 |
| `unet_mosaic_off`, seed mean | 0.587 [0.583-0.593] | 0.677 [0.666-0.685] | 0.244 [0.208-0.304] |

**Wider-area test blocks outside NEU** (49 blocks; 28 informal ways, 2.6 km) and **all 100 test blocks** (72 informal ways, 4.6 km):

| Model | Outside NEU: pixel F1 | Outside NEU: known-path recall | Outside NEU: informal recall | All: informal recall |
|---|---|---|---|---|
| `unet_neuonly_s0` | 0.539 | 0.859 | 0.349 | 0.354 |
| `unet_mosaic_s0` | 0.569 | 0.869 | 0.381 | 0.386 |
| `unet_mosaic_off`, seed mean | 0.540 [0.538-0.542] | 0.881 [0.872-0.887] | 0.405 [0.380-0.418] | 0.425 [0.407-0.437] |

The baseline was trained on NEU only and scored only on NEU blocks, so it has no row here.

### Recall by path type

On the NEU test blocks, `unet_mosaic_off_mean` against the baseline: sidewalk 0.90 / 0.68, crossing 0.90 / 0.72, cycleway 0.90 / 0.89, footway (off-street) 0.57 / 0.71, path 0.61 / 0.63, steps 0.30 / 0.61, pedestrian street 0.22 / 0.30. The baseline's higher recall on footways and steps comes with marking far more of the image as path (pixel precision 0.30 against 0.59).

### The criterion against the threshold

Informal recall moves with the threshold more than overall recall does. For `unet_mosaic_off_mean` on the NEU test blocks it is 0.43 at the chosen 0.65, 0.50 at 0.5 and 0.65 at 0.2, while known-path recall goes from 0.81 to 0.91 and val pixel F1 falls from 0.63 to 0.57. Single seeds are more confident: `unet_mosaic_s0` goes only from 0.39 to 0.46 over all test blocks. The baseline reaches 0.7 at 0.45, where it marks most textured pixels as path. Neither model reaches 0.7 at a threshold chosen on val.

### Informal recall >= 0.7: not met, and only roughly testable

45 informal ways in the NEU test blocks (72 across the wider area) is a small sample, and looking at the longest of them in the imagery (rendered with the predictions) showed several dirt footways along the Charles River bank and gravel paths by the Fens ponds with no visible trace at 30 cm in spring 2025. Only 5 of the NEU test ways carry `informal=yes`; the rest qualify by surface tag, and most are landscaped gravel or dirt paths, not desire lines.

### Calibration

On the NEU test blocks the U-Net's expected calibration error is 0.03-0.04 (the baseline's is 0.18, from balanced sampling). Between 0.2 and 0.8 the U-Net is over-confident: fewer pixels are labelled path than predicted. Part of that is OSM missing paths the model finds.

![Reliability on the NEU test blocks](figures/segmentation_reliability_boston_ext.png)

### Error by land cover

Pixel F1 of `unet_mosaic_off_mean` against the baseline on the NEU test blocks, by ESA WorldCover 2021 class (10 m): trees 0.62 / 0.44, grass and open 0.55 / 0.44, built-up 0.60 / 0.27. WorldCover's tree class at 10 m mostly marks tree-lined streets, so it says little about paths under a canopy.

### Spread across blocks

Per-block pixel F1 of `unet_mosaic_off_mean` over the NEU test blocks with at least 500 path pixels has quartiles 0.45, 0.63 and 0.72 (baseline 0.21, 0.30, 0.39); some blocks are mostly parkland or rail with few mapped paths.

### NAIP leaf-on, baseline only

In the NAIP footprint (a quarter of the NEU area), LightGBM on NAIP 2023 gets pixel F1 0.28 against 0.32 for LightGBM on MassGIS, but informal recall 0.90 against 0.48 over 16 informal ways: unpaved paths beside summer grass stand out in NIR. The NAIP model was trained only on training blocks inside that footprint. A U-Net on NAIP wasn't trained (see "Not done"), so whether leaf-on imagery helps for unpaved paths with the main model is open.

## Candidates and the visual audit

`vectorize` on `unet_ext_off_mean` (the three final seeds, predicted on the NEU grid) at the val-chosen threshold 0.65, keeping pieces at least 12 m long and more than 6 m beyond any mapped way, gives **141 candidates, 5.0 km**, median length 33 m: 43 in test blocks, 19 in val and 79 in training blocks. Candidates in training blocks come from imagery the model was trained on (where those pixels were labelled background); they are still candidates for a planner but say nothing about accuracy. 15 lie in the campus core. 48% have at least one end snapped to the graph within 12 m and 21% both.

This is a visual audit by the agent, not ground truth. The 40 held-out candidates (28 test, 12 val; 1.5 km) with the highest mean probability were rendered as crops of the 2025 imagery with the candidate drawn, and sorted by looking at them:

| Judgement | Count | What they were |
|---|---|---|
| Visible path missing from OSM | 23 | Paved walkways through courtyards and between buildings, park and playground paths, an old walkway across a vacant lot, and 2-3 worn dirt lines across lawns (desire lines) |
| Unmapped sidewalk or plaza edge | 10 | Sidewalks along building fronts and parking lots, a court apron |
| Road, alley or parking | 2 | Rear service alleys |
| False positive | 4 | Sports court and field edges, a row-house rear yard strip, the edge of a spray-pool area |
| Already mapped, OSM line offset | 1 | A park path whose OSM line sits more than 6 m off the visible path |

So 33 of 40 are walkable surfaces OSM doesn't have as lines, and 23 of those are paths a planner would most likely want. One of the "visible path" calls (a faint trace into trees by the Muddy River) is uncertain. The crops are in `data/interim/segmentation/neu_boston/audit/` (scratch, not in git).

## Into the graph

Detected paths are model output that a planner confirms (core rules 4 and 11). Nothing here changes the default NEU graph that serving reads; a confirmed candidate enters a scenario only.

- `vectorize` writes `data/processed/features/neu_boston/detected_paths.parquet` (EPSG:26919, the graph's CRS). Columns: `candidate_id` (`seg-` plus a hash of the geometry rounded to 0.5 m, so the same line keeps its id across runs), `geometry`, `length_m`, `mean_probability`, `u_node`/`v_node` (graph node it was snapped to), `u_edge`/`v_edge` (edge it was snapped to when no node was within reach), `u_snapped`/`v_snapped`, `model_version` (model name and a hash of its weights), `imagery`, `imagery_date`, `threshold`, `block_id`, `split` and `in_core`. Only candidates inside the graph's extent are kept.
- `augment` writes a separate copy of the graph to `data/interim/segmentation/neu_boston/graph_augmented/`. OSM edges get `source=osm`, `confirmed=true`; each candidate becomes an edge with `segment_id` = its candidate id, `highway=path`, `is_detected=true`, `source=segmentation`, `confirmed=false`. Where a candidate was snapped to the middle of an edge, that edge is replaced by two pieces (`<segment_id>.<candidate_id>{u,v}{a,b}`). `--min-probability` and `--ids` choose which candidates go in.
- The feature pipeline already has a hook for detected paths: `src/features/graph.py` adds `det-<n>` edges if `data/interim/osm/<site>/detected_paths.parquet` exists. Writing that file would put unconfirmed candidates into the default graph, with ids that depend on row order, so the segmentation code never writes it. Once a planner has confirmed candidates, that hook (or the augmented copy) is the way in.
- **As a scenario edit (3 December 2026).** A planner can add one candidate to a scenario as an `add_path` edit (`src/scenarios/closures.py`; docs/features/closures.md, "Adding a path"). The API serves the candidates as a map layer (`GET /map/detected_paths`); a candidate goes into a scenario only when the user picks it, either directly on the map (annotation kind `path` with its `candidate_id`) or through the agent, whose proposal the user then confirms. Each end joins the network as an entrance does: the nearest node within 10 m, else the nearest walkable path within 30 m, split there; an end with nothing in reach stays a dead end. The added segment is tagged `highway=path` with `is_detected` false, because the flow model was trained in Melbourne, where no segment is detected. Every run with a detected path carries a caveat that the detection isn't validated. Of the 40 audited candidates, 21 join the network at both ends, 7 at one end only, and 12 at neither (they lie more than 30 m from any mapped walkable path, so they are refused until a planner draws the connection).

### Before and after, one candidate at a time (unvalidated transfer)

`src/analysis/detected_path_effects.py` adds one candidate at a time to the NEU network and predicts Tuesday 15 September 2026 (the teaching day in `docs/case_studies/neu_boston.md`) with the portable champion (`stoa-flow-portable` v3, release `rich-v4_portable-v3_t0a0bad2d`). It reports the new path and every segment within 200 m of it, before and after. The five candidates are among those the audit judged visible paths and that join the network at both ends: a worn diagonal line across a lot by Hemenway Street (`seg-258083e0c2`), two courtyard paths (`seg-a5fd07eca6`, `seg-b4005f4427`), a path along the side of a building (`seg-10ae79c938`) and a lawn path whose two ends join the same footway (`seg-79c4915e7c`). Predictions are as the agent shows them, with trips conserved around the edit (configs/agents.yaml, `closures`); the model's own change before that scaling is in the CSVs. Outputs: [detected_path_effects.csv](segmentation/detected_path_effects.csv), [detected_path_neighbours.csv](segmentation/detected_path_neighbours.csv), [detected_path_effects.png](segmentation/detected_path_effects.png).

| Candidate | Path length (m) | Ends join | New path, daily | New path peak (hour, per hour) | Segments within 200 m | Their daily total, change | Biggest neighbour changes |
|---|---|---|---|---|---|---|---|
| seg-258083e0c2 | 76 | a footway (split); Hemenway Street, 8 m | 2,274 | 08:00, 257 | 299 | -0.1% | a parallel footway -40%; footways at the far end +12 to +15% |
| seg-a5fd07eca6 | 58 | a footway (split); Trotter Court (split), 21 m | 1,151 | 08:00, 103 | 258 | -0.02% | the footway it joins +37%; Kendall Street +22% |
| seg-10ae79c938 | 87 | a service road (split), 14 m; Putnam Street (split), 19 m | 1,300 | 17:00, 120 | 159 | -0.5% | Putnam Street +10%; the service road -6% |
| seg-79c4915e7c | 47 | the same footway at both ends (split twice), 17 m and 0 m | 768 | 08:00, 73 | 280 | -0.1% | two nearby footways +20 to +22% |
| seg-b4005f4427 | 96 | two footways (split), 27 m and 29 m | 1,505 | 08:00, 161 | 433 | +0.3% | a footway at one end +43%; Columbus Avenue +16% |

Reading these numbers:
- The model puts 770 to 2,270 people a day on each new path, with a morning peak for four of the five, and moves flow among the nearby footways by up to about 40% on single segments. The area's total barely moves (within half a percent): conservation holds the total within 400 m fixed, and the model's own change before that scaling is under 1% as well. The median neighbour changes by 0.2 to 0.7%.
- A new path's own figure leans on what it copies. Its surroundings, surface and lighting come from the segment its nearer end joins, and its network position is recomputed. The model has never seen a detected path, a dirt desire line or a campus courtyard path as such.
- `seg-b4005f4427` was drawn 40 m long, but its ends are 27 and 29 m from the nearest mapped paths, so the added segment is 96 m, mostly the straight joins. A planner would draw those joins where people actually walk.
- These are unvalidated transfer. NEU has no pedestrian counts, the portable model over-predicts in held-out Melbourne precincts and ranks NYC count sites weakly (`docs/case_studies/neu_boston.md`, "How much to trust the model here"), and it doesn't capture class-change surges, which is when campus short cuts get most use. They show how the model redistributes flow, as planning guidance. They aren't evidence that a path carries that many people.

## Limits

- The reference is OSM, and OSM is incomplete. Every pixel metric counts an unmapped path the model finds as an error, and some OSM paths (especially dirt paths along the Charles and in the Fens) aren't visible in the imagery at all. The numbers above are agreement with OSM, not accuracy against what is on the ground. Nobody has hand-checked a sample against the ground; the audit is the agent's visual check of the imagery.
- One place, one date. Everything is Boston, spring 2025 leaf-off imagery at 30 cm. Held-out blocks are close to training blocks (40 m apart at the nearest), so they test new places within the same city and flight, not a new city, season or sensor. Nothing here is validated beyond those blocks.
- "Informal" is a tag rule. The known informal paths are mostly gravel and dirt footways in parks, which are often landscaped, not desire lines. Only 5 test-block ways carry `informal=yes`. The criterion measures recall of unpaved mapped paths; it says little about worn desire lines across lawns, which is what planners would most want and which OSM rarely maps.
- Leaf-off helps under deciduous trees only. Evergreens and building shadows still hide paths; WorldCover's 10 m tree class is too coarse to separate "under a canopy" from "on a tree-lined street".
- Candidates are lines, not widths or surfaces. Each candidate is a centreline; width, surface and access are unknown and need the planner.
- Not a crowd-safety or accessibility judgement. A detected path says something is visible on the ground, not that it is safe, step-free or public.

## Failure modes

- It is mostly a sidewalk and crossing detector. Sidewalks and crossings are about two thirds of the labelled path length, and the U-Net finds 90-95% of them. Off-street footways and paths in parks and courtyards are found at 45-55%, steps at about 30-45%, tracks hardly at all. Oversampling patches with off-street paths (`patches.offstreet_share`) was tried; see the results.
- Campus plazas. Inside the campus core many mapped footways cross brick or concrete plazas, where nothing on the ground marks a line. The model can't see them and OSM's choice of line is arbitrary there; known-path recall in the core blocks is 0.63-0.69 across the U-Nets, against 0.80-0.82 for all NEU test blocks.
- Unpaved paths that aren't visible. Several of the "informal" test paths are dirt footways along the Charles River bank and gravel paths by the Fens ponds that show no clear trace in the spring 2025 imagery at 30 cm. A model can't recover those from this imagery, which caps the informal recall that is reachable here.
- Mapped paths drawn off their visible line. Some OSM footways in parks sit 4-6 m from the path in the imagery. With a 4 m buffer these came back as duplicate candidates; the buffer is now 6 m, which also hides any genuinely new path within 6 m of a mapped way.
- Single seeds are confident. One U-Net's path probabilities sit close to 0 or 1, so lowering its threshold barely raises recall (`unet_mosaic_s0`: informal recall 0.39 at its threshold, 0.46 at 0.2). Averaging three seeds spreads the probabilities out (0.43 to 0.65 over the same range). The LightGBM baseline's recall can be pushed up the same way, but only by marking most of the image as path.

## Model card: path segmentation U-Net

- Model: `unet_mosaic_off`, a 4-level U-Net (16 base channels, 1.9M parameters) in plain PyTorch, trained from scratch; three seeds (0, 1, 2) whose probability maps are averaged for the candidates. Weights: `data/models/segmentation/boston_ext/unet_mosaic_off_s{0,1,2}.pt`, 7.8 MB each, not in git. Each checkpoint stores its band statistics, architecture, imagery date and seed.
- Intended use: proposing candidate walkable paths missing from OSM on the NEU Boston campus and its surroundings, for a planner to look at and confirm. Not for automatic edits of the walking graph, not for surface, width or accessibility, and not for other cities, seasons or imagery without new evaluation.
- Input: MassGIS 2025 leaf-off orthophoto, RGBN, resampled to 30 cm, standardised with the training-block band statistics. The model expects this imagery; NAIP or another flight is a different input distribution.
- Output: per-pixel probabilities for background, path and road. Candidates use the path probability at the threshold chosen on val blocks.
- Training data: 332 training blocks (27.3 km2) of the 20-tile Boston area with weak labels from OSM (ODbL); 60% of patches drawn from those containing an off-street path. 30 epochs of 2,400 random 256 x 256 patches, AdamW with a one-cycle schedule, cross-entropy (path weighted 3x) plus soft Dice on the path class, flips, 90-degree rotations and brightness jitter. Epoch chosen by val path F1. About 29 minutes per seed on Apple MPS.
- Evaluation: held-out 300 m blocks with 40 m gaps (results above). Reference labels are OSM, which misses paths and is sometimes offset; see "Limits".
- Licences: imagery public domain (credit MassGIS); labels derived from OSM (ODbL; a distributed derived database must stay ODbL); code dependencies BSD (PyTorch, scikit-image, rasterio) and MIT (LightGBM). No pretrained weights.
- Ethics and scope: no people or personal data are in the input or output. A detected path is an observation about the ground surface, not a statement about who walks there, and not a safety or accessibility judgement (core rule 7).

## Pretrained weights: a team decision

The U-Net is trained from scratch. ImageNet weights are out: ImageNet's terms are non-commercial, which runs against core rule 5's intent, and any new pretrained weights need a licence check and team approval. Nothing below was downloaded. These are permissively licensed remote-sensing options, with licences as their publishers state them (checked 2026-12-02; check again before adopting one):

| Weights | Imagery it was trained on | Weight licence | Fit here |
|---|---|---|---|
| Clay v1.5 (ViT-L encoder, Clay Foundation) | Several sensors including NAIP RGBN at 0.6 m | Apache-2.0 (code and weights) | Closest to our input (4-band aerial); a large encoder, so CPU/MPS inference over a campus is slow; needs a segmentation head |
| SatlasPretrain high-res (Swin, Allen AI) | 0.5-2 m aerial (NAIP) and satellite | ODC-BY (weights); code Apache-2.0 | Good fit for NAIP; attribution required; trained partly on OSM-derived labels, which overlap ours |
| Prithvi (NASA/IBM) | HLS, 30 m | Apache-2.0 | Too coarse for 1-3 m paths |

If the team approves one, the natural experiment is the same splits and evaluation with the encoder frozen first, then fine-tuned, compared on seed means with the from-scratch U-Net.

## Reproducing the final model

```bash
uv pip install --python .venv/bin/python -e ".[dev,segmentation]"
.venv/bin/python -m src.models.segmentation.prepare --naip                  # NEU grid (~2 min)
.venv/bin/python -m src.models.segmentation.extra_imagery                   # 12 tiles, 227 MB
.venv/bin/python -m src.models.segmentation.prepare --site boston_ext       # wider grid (~3 min)
.venv/bin/python -m src.models.segmentation.baseline                        # LightGBM, own process (~27 min)
.venv/bin/python -m src.models.segmentation.baseline --site boston_ext \
    --predict-with data/models/segmentation/neu_boston/lgbm_mosaic.txt --region neu_tiles --name lgbm_mosaic_neuonly
for s in 0 1 2; do .venv/bin/python -m src.models.segmentation.train --site boston_ext --seed $s --name unet_mosaic_off_s$s; done
.venv/bin/python -m src.models.segmentation.evaluate --site boston_ext \
    --ensemble unet_mosaic_off_s0 unet_mosaic_off_s1 unet_mosaic_off_s2 --as unet_mosaic_off_mean
for s in 0 1 2; do .venv/bin/python -m src.models.segmentation.train --site neu_boston \
    --predict-with data/models/segmentation/boston_ext/unet_mosaic_off_s$s.pt --name unet_ext_off_s$s; done
.venv/bin/python -m src.models.segmentation.evaluate --ensemble unet_ext_off_s0 unet_ext_off_s1 unet_ext_off_s2 --as unet_ext_off_mean
.venv/bin/python -m src.models.segmentation.vectorize --model unet_ext_off_mean --threshold 0.65
.venv/bin/python -m src.models.segmentation.augment
.venv/bin/python -m src.models.segmentation.audit
.venv/bin/python -m src.models.segmentation.report --site boston_ext --models lgbm_mosaic_neuonly unet_neuonly_s0 unet_mosaic_off_mean --region neu_tiles
```

The threshold passed to `vectorize` is the one chosen on the wider grid's val blocks; on the NEU grid alone the val blocks are fewer and pick 0.7.

Timings on the team Mac (M-series, 16 GB, shared with other jobs): mosaic under 2 minutes (8 tiles) to 130 s (20 tiles); OSM labels 40-60 s; LightGBM 60 s to train and 25 min to predict the NEU val and test blocks on 4 cores; U-Net 29-35 min per seed on MPS (about 65 s per epoch) and 30-90 s to predict a whole grid; evaluation under a minute per model. Disk: 2.8 GB under `data/` for both grids, predictions and weights; 7.8 MB per U-Net checkpoint, 8.5 MB for the LightGBM model.

## Not done

- 15 cm input. All models use 30 cm. 15 cm quadruples pixels and memory (the 20-tile mosaic would be about 8 GB in RAM on a 16 GB machine shared with other jobs); worth trying on the campus alone if narrow paths turn out to matter.
- A U-Net on NAIP. Only the LightGBM baseline was run on NAIP. Given its informal-path result above, a NAIP U-Net (and a leaf-on plus leaf-off stack) is the most promising next experiment for unpaved paths.
- A hand-checked label sample. `PROJECT_CONTEXT.md` 6.2 asks for validation on a hand-checked sample. The audit above is the agent looking at crops, not a person tracing paths; a team member drawing the paths in a few test blocks would give a reference that doesn't inherit OSM's gaps.
- Validation of the before/after. Nothing here checks the predicted flow on a detected path against counts. A short manual count on two or three of the candidates above, at a class change and mid-afternoon, would be the first check.
- Width and surface for an added path. It copies its nearer end's surface whatever the candidate looks like on the ground: of the five above, two take a paved surface and three an unpaved one.
