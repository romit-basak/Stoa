# Storefront exposure: the links table and the score

How Stoa scores a storefront's visibility to people walking past. The plan is in [plan.md](plan.md) (questions 2 and 3); the API is in [docs/api/storefronts.md](../api/storefronts.md); the Melbourne case study is in [docs/case_studies/melbourne_store_siting.md](../case_studies/melbourne_store_siting.md).

Exposure is **visible impressions, not predicted customers** (CLAUDE.md core rule 8). Melbourne's sensors count people walking past and never store visits, so whether being seen brings people in can't be checked with this data. Pass-by is not walk-in. A store also changes the traffic around it, the same reverse-causality caveat as amenities.

## Build once per site, sum per request

The ray casting happens once, in the site build. A request only sums over the stored table, so exposure updates for any hour and any flow scenario without casting a ray.

```
python -m src.viewshed.links --area melbourne_cbd_carlton   # needs the viewshed extra (torch)
python -m src.viewshed.splits --site melbourne        # measured direction splits
```

Both write to `data/viewshed/` (git-ignored, not DVC-tracked; rebuilt from the DEM, the footprints and the graph). Settings are in `configs/viewshed.yaml`.

| Step | Module | What it does |
|---|---|---|
| Engine | `src/viewshed/engine.py` | Line-of-sight ray marching on a height raster, on CUDA, Apple MPS or the CPU. Ported from public GSoC work on 3D viewshed analysis (MIT licence, kept in the file header): `HeightfieldScene`, `select_device`, `visible_mask`, `visible_mask_multi`, `first_hit`, `visible_fraction`, `quad_visible_fraction` |
| Surface | `src/viewshed/surface.py` | The DEM warped to 1 m in the site's CRS, voids and pits filled from the nearest ground, building tops burned in (the highest tier where tiers overlap). Bridges, jetties, ramps and tunnels aren't walls |
| Points | `src/viewshed/points.py` | Eye points every 15 m along each segment at 1.6 m; face points every 4 m along the outside of building faces, 1 m out from the wall, 3 m above the ground |
| Links | `src/viewshed/links.py` | Every eye paired with every face point within 80 m that it stands in front of, all pairs cast in batches |
| Splits | `src/viewshed/splits.py` | The measured share walking each sensor segment's drawn direction, by weekday or weekend and hour |
| Exposure | `src/viewshed/exposure.py` | The sum below |

Eyes on indoor segments, in tunnels or below ground are skipped, and so are eyes that land inside a building on the surface (an arcade drawn through a footprint). Footprints are merged before face points are sampled, so a party wall between two buildings gets none. A face point that falls inside another building faces a gap narrower than 1 m and is dropped.

## The score

For a face point f and an hour h:

```
exposure(f, h) = Σ over segments s that see f of
                 pass_by(s, h) × [split(s, h) × w_fwd(s, f) + (1 − split(s, h)) × w_bwd(s, f)]
```

- `w_fwd(s, f)` is the mean over the segment's eye points of: f is visible from the eye, times the distance weight `0.5 ^ (distance / 25 m)`, times whether f is within 60° of straight ahead for someone walking the segment's drawn direction. `w_bwd` is the same for the other direction.
- `split(s, h)` is the share walking the drawn direction: measured at 64 count sensors whose axis agrees with their segment (`direction_1`/`direction_2` from 1 November 2022, matched to the compass labels of the sensor-locations layer), and an even 0.5 elsewhere, a labelled default.
- A storefront is the face points within 6 m of the snapped point that face the same way (normals within 45°), and its exposure is their mean.
- The range uses every segment's lower and upper predicted pass-by (the model's 80% interval). That range is as wide as an 80% range when the segments' errors move together, and wider when they don't.

The half distance, the cone and the even split are assumptions, not fitted values. Nothing in the data says how far away a shopfront stops registering or how much people glance sideways. The case study varies each one and reports how the ranking moves.

### What an impression counts

A walker counts on every segment from which they see the storefront, in proportion to how much of that segment they walk with it in view ahead. A storefront in the middle of a long block of one segment counts a passer-by about once; one seen from three short segments of the same street can count them up to three times. So the score depends a little on how OSM splits streets into segments. Treat it as an index for comparing frontages in the same site build, not as a head count.

## Size and timing (Melbourne CBD, Apple M-series GPU via MPS)

| Area | Eyes | Face points | Candidate pairs | Visible pairs | Segment links | Time |
|---|---|---|---|---|---|---|
| One block (Swanston, Collins, Elizabeth, Bourke) | 1,123 | 1,092 | 69,943 | 35,191 | 24,262 | 1.7 s (0.9 s casting) |
| CBD (Hoddle Grid box, 2.0 × 1.7 km) | 17,477 | 34,203 | 1,715,652 | 833,558 | 603,076 | 6.9 s (4.3 s casting) |
| CBD and Carlton to Faraday St (2.0 × 2.9 km, an M4) | 30,256 | 68,136 | 3,449,272 | 1,550,812 | 1,132,286 | 17.4 s (11.1 s casting) |

The CBD's `visibility_links.parquet` is 13 MB, and `eye_links.parquet` (kept for sensitivity runs) 15 MB. The surface is 2,039 × 2,392 cells at 1 m. A whole site is within reach at this speed. The API serves `melbourne_cbd_carlton` (`serving.melbourne` in the config): the CBD box with its north edge moved to -37.796, so shopfronts on Lygon St sit in front of the held-out Carlton sensors ([melbourne_store_siting_live.md](../case_studies/melbourne_store_siting_live.md)). Its `visibility_links.parquet` is 23 MB. The CBD box stays in the config for the case study below.

## Limits

- **Buildings as mapped.** The City of Melbourne 2023 footprints, mostly captured in 2018. No trees, awnings, verandahs, signs or parked vehicles, and tram shelters count as solid. A verandah over a footpath hides a shopfront's upper part from across the street; the 3 m face height is roughly at verandah level, which the case study varies.
- **Arcades and indoor routes.** Eyes inside footprints are skipped, so frontages inside an arcade get no exposure. An arcade's street entrance is scored from the street.
- **Visibility isn't updated for scenario edits.** A closure changes pass-by and therefore exposure, but a new or removed building doesn't change visibility until the site build reruns. The API says so in its caveats.
- **No validation of "visibility brings visits".** The counts are pass-by, so the step from impressions to customers can't be tested with Stoa's data.
