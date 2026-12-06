# Chokepoint microsimulation (live, any site)

The Explore map can run JuPedSim at one point a planner picks on an event forecast: a gate, a crossing, a station entrance. The route is `POST /agent/sessions/{sid}/bundles/{bid}/chokepoint` ([explore_api.md](../api/explore_api.md), "Chokepoint microsimulation"). Unlike [microsim.py](../../src/simulation/microsim.py), which runs offline around a Melbourne sensor, this works on any site with a forecast.

## How it works

1. Area (`src/simulation/chokepoint.py`, `build_area`):
   - each forecast route's stretch inside 150 m of the point is widened by 3 m on each side and the stretches are merged;
   - OSM building footprints from the site's extract are cut out;
   - where a mapped path runs through a footprint (an arcade or a passage), a 1.2 m strip along it stays walkable, so no route is cut in two;
   - only the piece nearest the point is kept, and routes outside it are dropped.
2. Entries and exits. A route enters where it crosses the area's edge, or where it starts if that is inside (a gate, a station). Ends within 6 m of each other are grouped, and each group gets a line across the walkway.
3. Counting line. It runs through the point, across the route nearest to it, up to 15 m each way within the area. It stays at least 5 m from either end of that route: at a gate, where routes start and finish, a line through the end would sit inside the exits and spawn points and count no one.
4. Demand (`demand`):
   - each block's expected starts on a route are spread evenly over the block;
   - they reach the area after walking the distance to it at the forecast's speed (1.3 m/s);
   - the busiest 15 minutes, starting on the block grid, are kept;
   - expected walkers are made whole with a seeded rounding that keeps the total. Each cell gets its floor, and the remainder goes to cells drawn in proportion to their fractions;
   - spawn times are spread at random within each minute.
5. Run (`src/simulation/chokepoint_run.py`):
   - `microsim.simulate` runs with the microsimulation's settings: the Collision Free Speed Model, 0.2 m body radius, 0.05 s step and 1 s time gap (`chokepoint.model` in `configs/simulation.yaml`, which YAML-merges `areas.melbourne_park.microsim`);
   - each agent follows waypoints along its route and leaves at the route's end;
   - positions are kept every 0.5 s;
   - crossings of the counting line, either way, are counted per 5-minute block from the tracks.
6. Service (`src/simulation/chokepoint_service.py`): `POST /run` and `GET /health` over the standard library's HTTP server, one run at a time. The site API calls it at `STOA_MICROSIM_URL` with a 280 s timeout (`chokepoint.timeout_s`), short of the service's own 300 s and converts the tracks to WGS84.

Two changes to `microsim.simulate` serve this; the Melbourne runs behave as before:
- it can record tracks (`tracks=`), and routes with no counting line aren't counted;
- exits are kept convex and inside the area, since JuPedSim refuses any other. Where many routes end at one gate, the flat ends of their corridors leave notches, so the exit falls back to a disc a metre back along the route.

## Limits

- At most 2,000 agents and 15 simulated minutes. Past 2,000, the latest walkers in the window are left out and the response says how many: each agent stays one person, so densities stay real.
- The area starts empty. Walkers already inside at the window's start aren't simulated, and those still inside after 15 minutes stop there (`still_in_area`).
- The forecast's routes are all there is: no background pedestrians unless the forecast has them, and no route choice inside the area.
- A track ends when the agent reaches its exit or the run stops.
- With 2,000 agents a response holds about 15 MB of tracks in site coordinates (more in WGS84 text), so a gzip-capable client helps.

## Measured run times

JuPedSim 1.4.2 on an Apple M4, 15 simulated minutes, wall time of `chokepoint_run.run`:

| Area | Agents | Most at once | Run time | Response |
|---|---|---|---|---|
| Synthetic cross, 6 m wide, 300 m arms | 500 | 159 | 1.3 s | 3.6 MB |
| Synthetic cross | 2,000 | 690 | 6.9 s | 15.9 MB |
| NEU, 40 sampled routes to one node, real buildings (5,818 m²) | 1,500 | 233 | 3.1 s | 8.9 MB |
| NEU, same | 2,000 (400 left out) | 363 | 4.8 s | 12.9 MB |

Cloud Run (2 vCPU, 4 GiB) is much slower than the M4 once the area is crowded. Measured through the live Boston API on 5 Dec 2026, at Kenmore station after a Red Sox game (radius 150 m), with request time including the area build and the response:

| Window | Agents | Most at once | Request time |
|---|---|---|---|
| 5 minutes | 1,960 | 1,336 | 89 s |
| 15 minutes | 2,000 (capped) | unknown (the API gave up) | about 165 s |

The 15-minute run passed the API's old 150 s timeout, so the timeout is now 280 s and the Explore page asks for 5 minutes unless the user picks 10 or 15.

## Caveats the response carries

- Planning guidance only: a simulation of walking at this spot, never a crowd-safety assessment (core rule 7).
- At these settings the simulator moves dense crowds through narrow gaps about three times too slowly ([microsim_validation.md](microsim_validation.md): 0.29 to 0.43 of the measured bottleneck flow). At low densities it matches.
- Walkway widths are an assumption, 3 m either side of each mapped path, and only the outdoor approach is simulated, never a venue's interior.
- When the site's building footprints aren't available, the response says none were cut out.

## Licence boundary

JuPedSim is LGPL-3.0. It is used unmodified and only inside the `stoa-microsim` image (`ops/gcp/microsim.Dockerfile`), never in the API image. The API sends JSON over HTTP and imports nothing from it. The image installs the PyPI wheel with `--no-deps` and adds only what `import jupedsim` needs (numpy, shapely, deprecated). That leaves out the visualiser's PySide6 and VTK, which a run never imports. It holds no project data: each request carries its own area and agents.

## Running it

```bash
# Locally, in the JuPedSim environment (getting_started.md):
PORT=8081 PYTHONPATH=$PWD jps-env/bin/python -m src.simulation.chokepoint_service
export STOA_MICROSIM_URL=http://localhost:8081

# As a container (x86 only: JuPedSim has no Linux ARM wheel):
docker build --platform linux/amd64 -f ops/gcp/microsim.Dockerfile -t stoa-microsim .
docker run --rm -p 8081:8080 stoa-microsim
```

The test `tests/simulation/test_chokepoint.py::test_a_real_jupedsim_run_on_the_cross` runs JuPedSim when it is installed and is skipped otherwise.
