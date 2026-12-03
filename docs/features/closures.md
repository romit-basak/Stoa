# Closures: what-if edits to the walking network

`src/scenarios/closures.py` closes or reopens segments in a scenario and recomputes every segment feature that depends on how the network connects, so the flow model can predict the what-if ("close this path"). The agent tools and the API call it; the scenario's edits come from the user's confirmation on the map, never from the language model.

```python
from src.api.features import SiteTables, build_features
from src.scenarios.closures import Edit, apply_edits

tables = SiteTables.load("melbourne")
edited = apply_edits(tables, [Edit("close", ("12558458-1",))])
rows, feats, sources = build_features(edited, segment_ids, hours, weather)
```

`apply_edits` always starts from the stored network and applies the whole edit list in order, so a scenario keeps its list and reapplies it. The result is a `SiteTables` with three more fields: `closed` (the segments closed after the edits), `changed` (every feature value that moved: segment, feature, before, after) and `notes` (caveats). Closed segments keep their rows, so their ids stay valid, but they're cut from the network; callers report them as closed instead of predicting them. Unknown ids raise `UnknownSegments`.

The code sits in `src/scenarios/`, not `src/features/`. Every file in `src/features/` is part of the OSM stages' fingerprint and DVC dependencies (`src/features/osm.py`, `dvc.yaml`), so a new module there would make every OSM stage stale, shade included.

## What is recomputed

A closure changes every feature measured along the network:
- the network metrics: metric betweenness, closeness, harmonic closeness, reach and junctions, and angular choice, node count, depth and integration, at 400, 800 and 1,600 m;
- amenity counts within 100, 200 and 400 m of walking;
- jobs within 400 and 800 m and businesses within 200 and 400 m;
- walking distance to the nearest tram stop, bus stop and station;
- junction degree, and whether a segment is in the main connected part;
- walking distance to each event venue, which the event features use.

Features of the segment itself (tags, width, lighting, built form, land cover, slope, shade) don't depend on the network and stay as stored.

Everything is recomputed by the training code itself, never a copy.

**Network metrics** are the slow part: about two and a half minutes for the whole city. A closure only changes what the sources within the radius of the closed segment add, because every source's search stops at the radius. So the training kernels (`_primal_chunk` and `_dual_chunk` in `network_metrics.py`) run on just those sources, once on the stored network and once on the edited one. The difference is added to the stored betweenness and choice. The per-source measures (closeness, reach, junctions, angular node count, depth and integration) are replaced with the edited run's values, for both ends of every segment that touches those sources. Every other source's contribution is the same in both runs and cancels. For angular measures, a least-angle route is never shorter in metres than the shortest route, so no source farther than the radius in metres can reach the closure either.

This is exact, not an approximation inside a zone: on synthetic grids, one and three closures give the same values as recomputing the whole network (`tests/scenarios/test_closures.py`), and on Melbourne three CBD closures give the same values as a whole-city recompute (below).

**Counts and distances** are cheap, about 7 seconds for the whole city, so they're rerun on the whole edited graph. Rerun on the unedited graph, all 44 of these columns and all 318,087 venue distances match the stored tables exactly.

**Venue distances** reach the event features through `training_frame.event_columns`, which reads them from `fcfg["processed_dir"]`. The edited tables point that at a temporary folder holding the edited distance table, so serving picks them up with no change to the training code.

## Checks on Melbourne

Checked on 1 December 2026, on the pinned extract the stored feature table was built from (same extract hash and config hash), on a laptop.

- **Timing.** One closure in the CBD (a segment of Degraves Street) takes about 35 to 38 seconds. Three closures across the CBD (Degraves Street, Hardware Lane and Block Place) take 45 seconds, since their sources overlap. A whole-city recompute of the network metrics alone takes 88 seconds. Most of a closure is angular analysis at 1,600 m (about 20 seconds for about 12,900 sources, run twice); the metric graph at 1,600 m takes 5 seconds, the 400 and 800 m radii 2 seconds, and the counts and distances on the whole graph about 7 seconds. A scenario's edits change rarely, so caching the edited tables per edit list makes every later prediction in the scenario as fast as an unedited one.
- **Against a whole-city recompute.** For the three closures, the metrics of all 106,431 open segments in the metric graph (4.47 million values) match a whole-city recompute of the edited network, except 10 values: angular choice on three segments of one pedestrian area (OSM area 17216522), each off by exactly half a path. The same 10 values differ between the stored table and a whole-city recompute of the unedited network, so they come from the stored table (a near-tie among equal turns that the current kernel counts once more), not from the closure method.
- **Extent.** One closure changed 187,174 values on about 13,000 segments, nearly all of them the 1,600 m measures, which reach that far by design.

## Sanity scenario

CLAUDE.md asks that closing a path lowers its predicted flow and raises flow on the alternatives. The test closes the pedestrian block of Degraves Street (segments 12558458-0, 12558458-1, 12558460-0 and 12558460-1, about 98 m) and predicts every segment within 300 m for 08:00 to 19:00 on Tuesday 17 November 2026, with the rich model v4:

```
python -m src.scenarios.closure_sanity --model-uri <release>/rich \
    --close 12558458-0 12558458-1 12558460-0 12558460-1
```

- The closed block's predicted 36,151 walkers that day are removed.
- The nearby alternatives rise: Mill Place by 44% (5,931 to 8,537), two segments of Little Collins Street by 15% and 13%, the Degraves Street Subway by 22%, and three footways and a flight of steps by about a third. In all, 95 segments rise by more than 1%, adding 30,418.
- The segments the closure cuts off fall more: the rest of Degraves Street drops 80% (9,972 to 1,976), Degraves Place 70%, and the Campbell Arcade entrance 72%. In all, 296 segments fall by more than 1%, losing 188,640.
- Across the 1,551 segments within 300 m, predicted flow falls by 158,284 (1.2%), more than four times what the closed block carried.

So the first half of the check passes and the second half passes only in part. Flow does move to the alternatives, but the model doesn't hold the number of walks fixed: it treats a less connected network as a less walked one, so the area as a whole loses more than the closed path carried. That's a reasonable reading for a permanent change, where some trips stop or go elsewhere, and a poor one for a short closure, where nearly everyone still has to get through. Results shown to planners should say so, and redistribution for an event closure belongs to the walkers, which keep the crowd fixed. The agent's runtime now keeps trips fixed around a closure (below).

## Keeping trips fixed (2 December 2026)

The team decided a closure should change how people spread across an area, not how many come: finding and managing crowd hotspots by changing the layout is one of Stoa's aims. So the agent's runtime (`src/agents/runtime.py`) keeps trips fixed around a closure, as a labelled assumption (`configs/agents.yaml`, `closures`):
- The area is the closed segments plus the open segments whose features the closure changed, within 400 m (straight line) of a closed segment.
- For each hour, the open segments in that area are scaled together so their total equals the base total over the same area, closed segments included. Their 80% ranges scale with them.
- Segments outside the area are predicted on the edited network and not scaled. The model still decides which streets gain and which lose; only the total is fixed.

Why 400 m. Betweenness shifts a little on nearly every segment within the 1,600 m metric radius, so the whole changed area for the Degraves Street closure is 13,331 segments. Unscaled, the model (rich v3, 08:00 to 19:00 on 17 November 2026) loses 337,000 walks across it, more than eight times the 40,188 the closed block carried. Scaling the whole area restored the total, but most of the walks came back 800 m to 1.6 km away, while the streets within 100 m still lost about 4%. Within 400 m (2,315 open segments), the block's walks and the model's losses come back on the nearby streets: Flinders Street (+2.6%), Swanston Street (+1.6%), Elizabeth Street (+1.1%), Little Collins Street (+0.9%), City Road (+4.1%) and a flight of steps (+43%). The cut-off stubs still fall, as they should: Degraves Place by 47 to 71%, and two footways and a flight of steps by 55 to 79%. `conserve_radius_m: null` scales the whole changed area instead.

Recomputed tables are cached per edit list (the last 8), so only a scenario's first run with a given set of closures pays for the recompute. Through the API, the first closure run took 37 s (35 s of it the recompute) and a repeat 1.3 s; the conservation's two predictions over the area add about 1 s for 11 hours.

## Adding an entrance (2 December 2026)

`Edit("add_entrance", point=(lon, lat), ref="entrance-5", label=...)` adds an entrance at a point the user confirmed on the map. The language model never places one (core rule 4).

**Where it joins.** The rule is the one the pipeline uses for mapped entrances (`graph.routing_graph`, with `node_snap_m` 10 and `max_link_m` 30 from `configs/features.yaml`, `entrances`). The entrance joins the nearest node within 10 m of the point. Failing that, it joins the nearest path within 30 m at the closest point on it, and that path is split in two there. Farther away, `EntranceTooFar` is raised and the tools ask the user for a nearer point. Only open segments the API serves and that are in the metric graph can be joined, so the link is in both graphs. A path closed earlier in the edit list is skipped. A piece split by an earlier entrance can be split again.

**New ids.** The link is `entrance-<n>` and the pieces are `<segment>.e<n>a` and `<segment>.e<n>b` (`src/scenarios/new_ids.py`). OSM ids are `<way>-<k>`, `xing-...` or `area-...`, so these can't collide. New nodes get negative ids. A split segment keeps its row and is out of the graph, like a closed one. Closing it later closes its pieces.

**Features of the new segments.** The network features are recomputed like a closure's: the metric kernels run on the sources within each radius of the edit (the ends of removed segments and the nodes the new segments join, with distances taken on both graphs, plus every new node and new segment), and the counts and distances run on the whole edited graph. The rest comes from the path the entrance joins. That covers the surroundings (buildings, greenery, land cover, canopy), slope and shade, copied with `place_source` "copied from <segment>". The tags come from the training code's `tag_features`. The link is a footway with `sidewalk_state` "no", as nearly all footways in the graph are, and it takes the joined path's surface and lighting. It's at least 1 m long. These copies are assumptions, and every run with an entrance says so.

**Exact against a whole-city recompute.** On synthetic grids (`tests/scenarios/test_closures.py`), an entrance that splits a path, one that joins a node, a second entrance that splits a piece of the first, and closures and entrances together all give the same values as recomputing the whole edited network, new segments included. On Melbourne (1 December 2026, same extract as above), an entrance 8 m off the middle of Degraves Street's 12558458-1 split it into two 22 m pieces with an 8 m link. Against a whole-city recompute of the edited metric graph (106,436 segments, 4.47 million values), 32 values differ, all by about one part in a billion and all on angular total depth or integration. The same 32 values differ between the stored table and a whole-city recompute of the unedited network, so they come from the stored table, not from the method. The same holds with the Degraves block closed first: the entrance then joins the next nearest open path (715181638-4) and the same 32 values differ. Every new segment gets a value for every network feature.

**Timing and extent.** On the shared laptop under load, the full apply took 64 s for the entrance and 75 s with the closure; the network metrics were 52 s of that. A whole-city recompute of the metrics took 155 to 185 s. The entrance changed 222,347 values on 12,947 segments, mostly the 1,600 m measures, as a closure does.

**Predictions.** The agent's runtime predicts the link and the open pieces in place of a split segment, and adds every entrance link to a run. Trip conservation (`closures.conserve_trips`) applies to entrances as to closures: an entrance changes how people spread, not how many come. The area is the segments whose features changed within 400 m of a removed or new segment. Each hour, its open segments, new ones included, are scaled to the base total over the same area, split segments included.

## Adding a path (3 December 2026)

`Edit("add_path", line=((lon, lat), ...), ref="path-2", label=..., candidate_id=None)` adds a path along a line of two or more points. The line is one the user drew on the map, or a path that segmentation detected in aerial imagery and the user picked (`candidate_id`, from `detected_paths.parquet`; see `docs/models/segmentation.md`). A detected path is a model candidate, so it goes in only through that pick and the user's confirmation, never on its own (core rules 4 and 10). The language model never draws or picks one.

**Where it joins.** Each end joins the way an entrance's point does: the nearest node within 10 m, else the nearest open path within 30 m, split at the closest point. An end with no open path within 30 m is left as a dead end on a new node. A path that joins nothing at either end, or whose two ends join the same point, raises `PathNotJoined` (a kind of `EntranceTooFar`), and the tools ask the user to redraw it. The second end can split a piece the first end made, so a path with both ends on one segment works.

**One new segment.** The path is a single segment `path-<n>` from where its first end joins, through the drawn points, to where its last end joins. Segments its ends split become `<segment>.p<n>a` and `<segment>.p<n>b` (`src/scenarios/new_ids.py`); a piece split again keeps the mark (`s40.p1b.p1a`), so undoing the path also drops its pieces from later closes. The path joins the network at its two ends only. Where the line crosses a street, it passes over it the way a bridge would.

**Features.** The network features are recomputed as for an entrance. The rest comes from the segment its nearer end joins (`template`): surroundings, slope, shade, surface and lighting. Its tags are a mapped `highway=path` with no width. `is_detected` stays False even for a detected candidate. Every Melbourne training segment has it False, so the model learned nothing from it, and a True would claim knowledge the model doesn't have. Every run with a detected path says instead that the detection isn't validated.

**Exact against a full recompute.** On the synthetic grids (`tests/scenarios/test_closures.py`), a path between two nodes, a path whose ends split two segments, a path with one free end, a path with both ends on one segment, a path with closures and an entrance in the same list, and the list left after undoing a path all give the same network metrics as recomputing the whole edited network, new segments included.

**Predictions.** The runtime predicts the path and the open pieces in place of a split segment, and adds the path to every run. Trips are conserved around it as around an entrance. On NEU Boston (9,345 segments) one detected path took about 10 to 20 s to apply on the shared laptop; the before/after for five candidates is in `docs/models/segmentation.md`, "Into the graph".

## Limits

- An added path has no width, surface or access of its own: it copies its nearer end's surface and lighting. A dirt desire line that ends on a paved footway is treated as paved.
- A path joins only at its ends. A drawn line that crosses another path or a street doesn't connect there; draw two paths to make a junction.
- Walkers (`run_walkers`) route on the stored graph with closures only; they don't use added paths or entrances yet.
- An entrance is a link and a node, with nothing behind it: the model has no feature for what it leads to (a station, a shop, a park). It changes the network around it, not the destinations. Moving a station's access point would need the transit layer edited too.
- An entrance joins one path. A new link between two existing paths is an added path (above).
- The engine needs the site's graph, POIs, transit stops, jobs and business points and the venue outlines, from the same build as the feature table. The serving release ships only the feature tables today, so it has to carry these too before the API can use closures. The base must match exactly: the v4 release's feature table differs from the one this was checked on in 428 of about 15 million values (drinking-water counts, land cover, slope), so a release would need its own graph.
- A closure changes features, and the flow model decides how much flow responds. The model learned how flow relates to network position across the city; it hasn't seen closures, so the redistribution it predicts is a model estimate, not a measured effect.
