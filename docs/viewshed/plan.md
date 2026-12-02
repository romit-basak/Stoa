# Viewshed plan

How the viewshed engine joins Stoa: what it's for, where it runs, and the order to build it in. The engine comes from public GSoC work on 3D viewshed analysis, a PyTorch ray caster on a height raster that agrees with GRASS `r.viewshed` on 97-99% of cells (`docs/PROJECT_CONTEXT.md` 6.4). This plan is a proposal. The open questions at the end need team decisions.

## Uses

The useful quantity is visibility weighted by where people walk. Stoa asks four questions with it, in two groups.

### People and what they see

**1. What can people see from where they walk?** (Tier 1 feature, kept only if the ablation shows it helps.) Each segment gets visibility columns: how much ground is in view, how far people can see, and how many amenities are in sight. People walk toward what they can see, so these may improve the flow model. They go in only if they lower held-out error (step 6).

**2. What is most visible from where people walk?** (Tier 1 for storefronts, Tier 2 for signs and billboards.) For each candidate spot on a building face, add up the predicted pass-by on every segment that can see it, weighted by distance and by direction of travel. A store owner compares storefronts this way, and an advertiser picks a wall from the highest-scoring spots. This is the exposure score in `docs/PROJECT_CONTEXT.md` 6.6 and 6.8, opened up from one storefront to every spot on every face.

### Explaining movement

**3. Could a sign or landmark explain how people moved?** (Tier 1 for the overlay, research for the evidence.) A planner sees people bunch up at a spot or take one turn more than another, and asks whether a sign did it. Stoa can't answer that, but it can help the planner look into it:

- **Viewshed overlay.** The planner places the sign (or picks a landmark), and Stoa shows where it can be seen from, over the predicted flows and the walkers' turns. The planner sees whether the movement happens where the sign is in view.
- **Reverse view.** From a spot where people bunch up or turn, show what is visible from there. This is the same overlay with the eye at the spot.
- **What the model misses (Melbourne only).** At sensors, observed counts minus predicted counts show where the model under-predicts. A large miss next to a visible sign or landmark points to something the features don't capture. That supports a hypothesis worth testing; it doesn't prove the sign caused it.

**4. Would adding a sign change how people move?** Out of scope. The model has never seen a sign, and no sign data exists to learn from, so a "what if we add a sign here" scenario has nothing learned behind it (core rule 10). The overlay in question 3 is as far as Stoa goes.

### What Stoa can and can't say

- **Turns come from the walkers, not from data.** The flow model predicts counts per segment. The walkers produce turns by choosing routes on the graph, and their route choice has no signage in it, so a turn in Stoa can never be the effect of a sign. Melbourne's sensors count people walking past midblock, not turns at junctions.
- **Counts measure people walking past, not people standing.** A high count means a busy route, not a crowd that stays. Only the microsimulation shows people standing, and only for the small areas it covers.
- **Exposure is visible impressions, not customers** (core rule 8). The counts measure passersby, not store visits.
- **The overlay shows what is visible from where.** UI text says "visible from here", never "caused by" or "because of".
- **Signs are user input.** OSM barely maps signs (`advertising=*` tags are sparse). A sign the planner places records its source as user text (core rule 3).

## Architecture

The engine runs once per site, in the pipeline image, beside shade and the network metrics. It writes two outputs. The API and the app read those outputs and never import the engine, so torch stays out of the Cloud Run API image.

| Output | Used by | Keyed by |
|---|---|---|
| `osm_segment_visibility.parquet`: visibility columns per segment | The flow model's training frame and the API's feature lookup (question 1) | `segment_id` |
| `visibility_links.parquet`: which segment eye points see which face points, with distance and angle | Exposure and the overlay (questions 2 and 3) | `segment_id`, `face_point_id` |

**Exposure is a lookup, not a ray cast.** Exposure for a face point in a given hour is the sum, over the segments that see it, of predicted pass-by × a distance weight × a direction weight. It is a sparse sum, so it updates for every hour and for every scenario that changes flows ("close this path", "game day") without the engine.

**A new site or a user's own bbox.** Every site already needs `stoa_site_build` before the API can serve it: graph, network metrics and shade are all computed per site. Visibility becomes one more task in that build. Serving a user's own bbox means running the site build on demand (a Cloud Run Job or a triggered DAG run), which is needed whether or not visibility exists. The user waits for the build once; requests after that read tables.

**What doesn't update live.**
- **Scenarios that change geometry.** A new building or a removed wall doesn't change visibility until the site build reruns. The UI labels visibility as unchanged in those scenarios.
- **A placed sign.** The question 3 overlay needs one viewshed from that point, which the precomputed links can't give. Either run a small on-demand job with the engine (about one viewshed per click) or approximate it from the nearest face points in the links table. Decide this when the app needs it.

**Direction of travel.** People mostly see what's ahead of them. Melbourne's counts give each sensor's direction split from 1 November 2022 (`direction_1`, `direction_2`), and the walkers give a heading per segment traversal. Exposure uses the measured split at 64 sensor segments and an even split elsewhere, a labelled default.

## What to take from the engine

Take only these parts:

| Part | What it does | Used for |
|---|---|---|
| `HeightfieldScene` with `select_device` | Height raster on CUDA, Apple MPS or CPU; ground height lookup | Everything |
| `visible_mask`, `visible_mask_multi` | One or many eyes against many target points, batched | Links table, overlay |
| `first_hit` | Ray march to the first obstruction along a bearing | Isovists for the segment columns |
| `visible_fraction`, `quad_visible_fraction` | Visible share of a line or of a vertical face, sampled adaptively | Storefront and sign faces |

Leave the rest: the mesh and aperture scene, the dome overlay, the volume outputs, the QC images and the CLI.

**Don't port `build_viewgraph`; rewrite it.** It tests every pair of observers one at a time, and its targets are building centroids at roof height. That suits a few dozen observers, not tens of thousands of eye points. The links table needs a batched version on `visible_mask_multi`, with face points at storefront and sign height, a distance cutoff, and sparse output.

**Clean-up while porting.**
- **Configuration.** Take paths and arrays as arguments instead of reading the source project's data-path file, and put the eye height (1.6 m), ray step and radii in `configs/viewshed.yaml`.
- **Names.** Strip site names from docstrings and comments.
- **Licence.** The public repository now carries an MIT licence, and `src/viewshed/engine.py` keeps its notice in the header.

## Steps

1. **Licence and port.** Add the licence to the public repository, then copy the parts above into `src/viewshed/engine.py`, cleaned up as described.
2. **Surface raster.** `src/viewshed/surface.py` burns building heights into the DEM, with the same two height sources as `src/features/shade.py`. The rich variant uses city heights where a site has them; the portable variant uses OSM heights, then levels, then the 9 m default. Trees are left out at first; add canopy later if the ablation is promising.
3. **Segment columns.** `src/viewshed/features.py` puts eye points along each segment every ~20 m at 1.6 m, casts `first_hit` rays at fixed bearings, and writes `osm_segment_visibility.parquet`:
   - visible area within 100 m and 200 m;
   - mean and maximum sight distance;
   - amenities in view within 100 m.

   Time it on one precinct before running a whole city.
4. **Links table.** Sample face points along building footprints every few metres, at storefront height (and sign height later), then run the batched link builder and write `visibility_links.parquet`. Faces beyond the cutoff from any segment are skipped.
5. **Pipeline.** Add an `osm_visibility` task to `stoa_pipeline` and `stoa_site_build`, skipped when its inputs haven't changed, like shade. Add range checks to the segment validation.
6. **Ablation before the schema change.** Train with and without the visibility columns in a separate MLflow experiment (`stoa-flow-visibility`), on the buffered folds, for both variants. Add the columns to `src/features/schema.py` only if fold and holdout error improve. A schema change on main starts a training run, so it shouldn't merge until the ablation says yes. Rerun the NYC transfer test with the new columns.
7. **Exposure.** `src/viewshed/exposure.py` combines the links table with predicted flows. Wire it into the API (`POST /exposure` for a set of face points and hours) and the store-siting view, with the impressions caveat on every result.
8. **Overlay.** The question 3 overlay in the app: placed sign or picked spot, its viewshed, the flows and turns inside it, and the observed-minus-predicted layer at Melbourne sensors.
9. **Tier 2.** Sign size, viewing angle and readability at distance (`docs/PROJECT_CONTEXT.md` 6.8), and walk views along routes.

**Tests.** Port the engine's self-checks to pytest on synthetic scenes: flat ground is fully visible, a wall hides what's behind it, and an open disc's visible area is πr². Exposure tests use a hand-made links table with known sums. Torch becomes an optional extra, `viewshed`; the engine tests use `pytest.importorskip`, and CI installs the CPU wheel for them.

## Status (December 2026)

Built on `romit/store-siting`:

- **Step 1, licence and port:** done. `src/viewshed/engine.py` holds the parts listed above, with the march shared between `visible_mask` and `visible_mask_multi`. Synthetic tests in `tests/viewshed/` (flat ground visible, a wall hides what's behind it, batched and single casts agree, first hit at a wall, open ground escapes, shadow bands along a line). Torch is the optional `viewshed` extra; CI installs the CPU wheel.
- **Step 2, surface:** done for absolute tops (Melbourne) and roof-minus-ground heights (Boston, configured but not yet run). OSM heights for the portable variant aren't wired in yet.
- **Step 4, links:** done for the CBD box (`melbourne_cbd`): 6.9 s on the Apple GPU, 603,076 segment links. Settings in `configs/viewshed.yaml`; details in [storefront_exposure.md](storefront_exposure.md). Face spacing 4 m, eye spacing 15 m and an 80 m cutoff were kept after timing.
- **Step 7, exposure:** done as `POST /storefronts/compare` ([docs/api/storefronts.md](../api/storefronts.md)), which step 7 had sketched as `POST /exposure`, with measured direction splits at sensors. Case study: [docs/case_studies/melbourne_store_siting.md](../case_studies/melbourne_store_siting.md).

Left:

- **Step 3 and step 6:** the segment visibility columns and their ablation. They change the schema and start a retrain, so they wait for a decision.
- **Step 5, pipeline:** the links aren't a pipeline task yet; they are built by hand into `data/viewshed/` (not DVC-tracked), and the serving image doesn't carry them. Adding them to the site build, DVC and the release's optional files is the next step for deployment.
- **Whole site:** the CBD box is served. The build is fast enough for all of Melbourne; the question is table size for the API image (the CBD's links are 13 MB).
- **Steps 8 and 9:** the overlay and signs (Tier 2). The placed-sign question below is still open.
- **Trees and verandahs:** not in the surface.

## Open questions

- **Where the engine lives.** CLAUDE.md and the project context say the serving image packages it. This plan puts it in the pipeline image and ships its outputs to the API. The team should confirm, and CLAUDE.md should be updated to match.
- **Placed signs.** For the overlay: an on-demand engine job, or an approximation from the links table.
- **Spacing and radii.** Eye-point spacing, face-point spacing and the distance cutoff decide the links table's size. Set them after timing step 3 on one precinct.
- **Direction weights.** How strongly heading discounts what's behind a walker, until the walkers give headings.
