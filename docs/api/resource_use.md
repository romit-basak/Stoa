# Resource use of the prediction and agent API

Measured on 2 December 2026, to size the Cloud Run service ([deployment.md](deployment.md)). The API ran from the `romit/forecast-routing` branch with the local release `rich-v4_portable-v3_t0a0bad2d` (both models from the release folders, as the image loads them), the Melbourne site, the LLM off (`STOA_AGENT_LLM=off`), and no OSM extract reachable: `data/raw/osm/melbourne.osm.pbf` was absent, so venue outlines, transit lines and walker destinations came from the build's tables (`src/features/osm_tables.py`, [osm_features.md](../features/osm_features.md#tables-for-serving-without-the-extract)), and the gazetteer was built from them too.

## How it was measured

- Machine: Apple M4 (4 performance and 6 efficiency cores), 16 GB, macOS. Python 3.12 with pandas 3.0.6, where the image has Python 3.11 and the models' own pins. The numbers are this laptop's, not Cloud Run's.
- One process per configuration: the app built by `create_app` with the real tables, models, weather forecast and agent runtime, served by uvicorn in a thread, called over HTTP on localhost. Peak RSS is the process's resident memory sampled every 20 ms while an endpoint's calls ran. Each endpoint was called 5 times unless the table says otherwise; median and p95 are over those calls (with 5 calls, p95 is the slowest).
- Thread caps mimic the vCPU count: `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` set to 1, 2 or 4. LightGBM predicts with `n_jobs=-1`, so it follows `OMP_NUM_THREADS`. macOS can't pin a process to cores, so a capped run still lands on any free core, performance or efficiency, and can't be kept off cores other jobs use. "None" is no cap (10 threads).
- Load: the 1-minute load average was 6 to 26 during the runs. Another agent's jobs shared the machine: short segmentation checks at the start, and from 12:38 a segmentation baseline using about 4 cores, which overlapped the 4-thread run and everything after it. The 1-thread run overlapped the 2-thread run's last 15 minutes. Treat the 4-thread heavy numbers as pessimistic.
- Requests: `/predict` for 100 sensor segments x 168 hours (16,800 rows) and for 1 segment x 168 hours; `/run` for 50 segments x 7 hours; a closure is `annotations` `close` on one sensor segment then `/run` (the run does the recompute); an entrance is `annotations` `entrance` 8 m beside a sensor segment then `/run`; each closure and entrance call used a new segment, so none hit the edit cache; `explain` on the first run's bundle; `route` from a point at Flinders Street Station to a sensor segment, without edits (`route_unedited`) and in a session with a closure (`query_graph`, which also routes without the edits); the walker forecast is `POST .../walkers` for a confirmed AFL game at Marvel Stadium (30,000 people, half by train, 30% by tram, 20% walking), with `walkers.enabled` switched on in the measuring process only. `/storefronts/compare` isn't on this branch.

## Startup

| | None | 4 | 2 | 1 |
|---|---|---|---|---|
| Imports, tables, both models (s) | 1.8 | 3.7 (under load) | 2.3 | 3.3 |
| RSS after load (MB) | 634 | 633 | 617 | 632 |
| `python -m uvicorn src.api.app:app` to `/health` 200 (s), median of 3 | 1.57 | | 1.57 | |
| RSS at `/health` 200 (MB) | 621 | | 599 | |

The agent runtime is built on the first agent call and takes under 0.1 s; the first `route` call in a process also loads the routing graph (1.5 to 2.5 s, RSS +200 MB).

## Latency and memory per endpoint

Median / p95 in seconds, and the peak RSS in MB while that endpoint ran.

| Endpoint | None | 4 threads | 2 threads | 1 thread | Peak RSS (2 threads) |
|---|---|---|---|---|---|
| `/predict`, 100 segments x 168 h | 0.78 / 0.97 | 1.35 / 2.22 | 1.06 / 1.24 | 1.49 / 1.61 | 756 |
| `/predict`, 1 segment x 168 h | 0.43 / 0.43 | 0.74 / 0.79 | 0.55 / 0.61 | 0.79 / 0.82 | 725 |
| Session create | 0.001 / 0.007 | 0.001 / 0.013 | 0.001 / 0.009 | 0.001 / 0.015 | 723 |
| `/run`, 50 segments x 7 h, no edits | 0.45 / 0.52 | 0.77 / 0.84 | 0.52 / 0.67 | 0.80 / 0.85 | 732 |
| `explain` | 0.40 / 0.43 | 0.64 / 0.68 | 0.52 / 0.56 | 0.71 / 0.78 | 733 |
| `route` (first call loads the graph) | 0.02 / 1.47 | 0.04 / 2.30 | 0.03 / 2.15 | 0.04 / 2.52 | 959 |
| Closure, then `/run` (recompute) | 37.7 / 51.0 | 108 / 135 (2 calls) | 126 / 178 | 392 (1 call) | 3,652 |
| The same run again (edit cache) | 1.6 / 1.6 | 1.7 / 1.9 | 2.9 / 3.2 | 3.6 | 1,156 |
| `query_graph` under a closure | 0.93 / 0.97 | 0.97 / 0.97 | 1.82 / 1.93 | 2.15 | 1,391 |
| Entrance, then `/run` (recompute) | 39.9 / 58.0 | 67 / 76 (2 calls) | 139 / 169 | 260 (1 call) | 3,073 |
| Walker forecast (`run_walkers`) | 26.1 / 32.9 | 18.5 / 22.4 | 20.8 / 20.9 | 33.3 / 35.7 | 1,594 |

Peak RSS during a closure or entrance recompute was 3,898 to 3,902 MB with no cap, 3,263 to 3,536 MB at 4 threads, 3,073 to 3,652 MB at 2 and 2,376 to 2,720 MB at 1. The network kernels split their sources into `4 x threads` chunks, each with its own accumulators, which is the likely reason one thread peaks lower. After a recompute the process keeps 1.0 to 1.5 GB: the edited tables stay in the runtime's cache (`closures.cache_size`, 8 edit lists per instance).

Where a recompute's time goes, at 2 threads (first closure, 176 s): angular choice at 1,600 m is 119 s (17,260 source segments), primal betweenness at 1,600 m 31 s, the 400 m and 800 m radii 8 s together, and the counts on the whole edited graph the rest. The heavy calls scale with cores almost linearly; everything else is under a second and barely changes.

Recomputes at 1 and 2 threads took 2 to 6 minutes here. Cloud Run vCPUs are slower than Apple silicon cores. Assuming a factor of 1.5 to 2 (an assumption, not measured), a recompute on 2 vCPU takes about 3 to 6 minutes, on 4 vCPU 2 to 4 minutes, and on 1 vCPU 10 to 13 minutes.

## Concurrent heavy requests

With no thread cap, under heavy load from the other job (load average 33 to 35), in one process:

| Requests at once | Wall time (s) | Each request's latency (s) | Peak RSS (MB) |
|---|---|---|---|
| 2 closures, then `/run` | 109 | 60, 109 | 3,383 |
| 4 closures, then `/run` | 188 | 45, 101, 147, 188 | 3,732 |
| 2 x `/predict` 100 segments x 168 h | 1.6 | 1.6, 1.6 | 994 |
| 4 x `/predict` 100 segments x 168 h | 3.3 | 3.3 each | 2,150 |

Before the runtime serialized recomputes, the first run with two concurrent closures aborted the process (numba, below). With the lock, closures queue: the n-th waits for the n-1 before it, and the peak stays at one recompute's (3.7 GB with 4 queued, against 3.9 GB for one alone). Light requests still run side by side; each `/predict` of 16,800 rows adds about 350 MB while it runs. The worst case at a concurrency of 4 is one recompute and three large predictions: about 3.9 + 1.1 GB, plus the 1.0 to 1.5 GB the edit cache holds.

## numba

These functions are JIT-compiled with `cache=True`; all are called by the closure and entrance recompute, none by `/predict`, `explain`, `route` or the walkers:
- `src/scenarios/closures.py`: `_primal_sources`, `_dual_sources` (`parallel=True`);
- `src/features/network_metrics.py`: `_primal_chunk`, `_dual_chunk` (called by the two above);
- `src/features/segment_features.py`: `_reach_pairs`, `_grow_i`, `_grow_f` (the amenity and reach counts).

With an empty `NUMBA_CACHE_DIR`, the first recompute compiled them in 13.3 s (4 threads, under load; `_primal_sources` 7.2 s and `_dual_sources` 4.7 s including the kernels they inline, the counts 2 s). With the cache warm, a fresh process compiled nothing: a numba compile listener recorded no events in the 1-thread run. The cache is 2.2 MB in 18 files. So without a cache, each new instance adds about 13 s on this laptop (20 to 27 s at the assumed Cloud Run factor) to its first closure or entrance.

Setting `NUMBA_CACHE_DIR` alone isn't enough to skip that, for two reasons:
1. The cache is keyed by the CPU. Each entry's index key holds the codegen's target triple, CPU name and CPU features (`numba/core/codegen.py`, `magic_tuple`). The image is built on a GitHub Actions runner and runs on whatever CPU Cloud Run gives it; when the CPU name or features differ, every entry misses and numba compiles again. `NUMBA_CPU_NAME=generic` makes the key `generic` with no features (numba sets `NUMBA_CPU_FEATURES` to empty when the name is `generic`), so a cache built on one x86-64 machine is valid on another. Checked here in two steps: with a cache filled under the host CPU name, a process run with `NUMBA_CPU_NAME=generic` missed every entry and compiled again (7.9 s), and the next process with `generic` compiled nothing. That shows the CPU name is part of the key on this machine; that a `generic` cache moves between two different x86-64 hosts wasn't tested, since only one machine was available. Generic code skips host-specific instructions; the one closure run with it took 75 s at a load average of 33, in line with the others, so no slowdown was visible at this precision.
2. Something has to fill it at build time: numba compiles on the first call, so the image needs a warm-up step after `COPY src/`: run one closure and one entrance through the closure engine on the image's own tables, as the user that serves (`USER stoa`), with the same `NUMBA_CACHE_DIR` and `NUMBA_CPU_NAME` as the runtime. Each entry also checks the source file's modification time and size, so the warm-up must run in the same image layer stack as the code it compiles (any later `COPY src/` invalidates it). The warm-up costs one recompute at build time, a minute or two on a runner.

With `USER stoa`, the default cache location (`__pycache__` beside the sources in `/app/src`, owned by root) isn't writable, so numba falls back to the user's cache directory and compiles per instance. On Cloud Run the container's file system is in memory, so a cache written at run time counts against the instance's memory (small: 2.2 MB).

On this Mac numba has only the workqueue layer (TBB and OpenMP don't load), and two requests recomputing at once aborted the process ("Numba workqueue threading layer is terminating: Concurrent access has been detected", exit 134). The runtime now runs one recompute at a time per process (`FlowRuntime.edited_tables`, a lock), which also bounds the memory. In the Linux image numba should pick its OpenMP layer, since `libgomp1` is installed for LightGBM; `python -m numba -s` in the image shows which. Setting `NUMBA_THREADING_LAYER=omp` makes a missing layer fail at startup instead of falling back to workqueue.

## Why `--session-affinity`

Sessions live in the process's memory. `AgentDeps.sessions` is a `SessionStore` (`src/api/agent_routes.py`), an `OrderedDict` of at most 200 sessions, created once per process by `create_app`'s `agent_deps()`. A session holds the scenario, its pending changes, confirmed places, points and bundles (`tools.Session`), and `SessionStore.get` answers 404 "no session ... (sessions end on a restart)" for an ID it doesn't hold. The edited tables are cached per process too (`FlowRuntime._edited`). With two instances, a request routed to the instance that didn't create the session fails, and one that lands on a cold instance pays the recompute again. `--session-affinity` makes Cloud Run send a client's requests to the same instance, using a cookie it sets. It is best effort: a scale-in or a new revision still loses sessions, and the client must send the cookie back (a browser does; a server-side client such as a dashboard backend needs a cookie jar, `requests.Session` or `httpx.Client`). Running more than one uvicorn worker per container would split sessions the same way, so keep one.

## Recommended Cloud Run settings

These are now the deploy's settings (`ops/gcp/deploy_api.sh`, `ops/gcp/api.Dockerfile`; the table in [deployment.md](deployment.md#service-settings)).


| Flag | Value | Why |
|---|---|---|
| `--cpu` | 4 (2 at least; never 1) | A recompute scales with cores: 392 s at 1 thread, 126 s median at 2, 80 to 108 s at 4 under load, 38 s at 10. At 1 vCPU it would take 10 minutes or more on Cloud Run |
| `--memory` | 8Gi with 4 vCPU (6Gi with 2) | One recompute peaks at 3.3 to 3.9 GB at 4 or more threads (3.7 GB at 2), the edit cache keeps 1.0 to 1.5 GB, and each large `/predict` adds about 350 MB while it runs. Cloud Run needs at least 2 vCPU above 4 GiB. 2Gi runs out of memory on the first closure |
| `--timeout` | 900 | A recompute on 4 vCPU takes 2 to 4 minutes (laptop times x 1.5 to 2, an assumption), and a request queued behind another recompute waits for it first. 120 s cuts off every closure and entrance |
| `--concurrency` | 4 | Light requests take under a second and add little memory, but recomputes queue one at a time; 4 bounds the queue so a fifth request goes to another instance instead of waiting behind three recomputes. Lower it to 2 if planners will edit the network at the same time |
| `--min-instances` | 1 during demos and the expo, 0 otherwise | Sessions and the edit cache are lost when an instance scales to zero, and the first closure on a new instance also pays the numba compile (13 s here) unless the image carries the cache |
| `--max-instances` | 2 (unchanged) | |
| `--session-affinity` | on | Sessions are per instance (above) |
| `--cpu-boost` | on (unchanged) | Startup is about 1.6 s to `/health`; the boost helps the first recompute on a new instance more than startup |

In the image (`ENV`; the deploy replaces the service's variables with the thread counts only):
- `NUMBA_CACHE_DIR=/app/.numba-cache`, a directory the `stoa` user owns, filled by a warm-up run at build time (above);
- `NUMBA_CPU_NAME=generic`, at build and at run time, so the cache built on the runner is valid on Cloud Run's CPU;
- `NUMBA_THREADING_LAYER=omp`, so the image fails at startup if numba can't use OpenMP;
- `OMP_NUM_THREADS` and `NUMBA_NUM_THREADS` equal to `--cpu`. Inside Cloud Run, `os.cpu_count()` reports 8 (gen1) or 10 (gen2) on a 4 vCPU service, so these variables are what keep numba and LightGBM at 4 threads ("What the container sees", below).

## On Cloud Run (5 December 2026)

Measured on the live service (`stoa-api`, revision `stoa-api-00046-quv`, release `rich-v4_portable-v3_te219fd26`; 4 vCPU, 8 GiB, the settings below) from a laptop on the US east coast, between 02:01 and 02:12 UTC. A `/health` round trip took 0.12 s, so the times are nearly all server time. Each precomputed call was made 20 times in a row on one warm instance; a closure was made twice, each on a new sensor segment in a new session, then the same run repeated. The request logs give the same server latency (about 4.5 s for the 100-segment `/predict`).

| Endpoint | Median (s) | p95 (s) | Max (s) | Laptop, 2 threads: median / p95 (s) |
|---|---|---|---|---|
| `/predict`, 1 segment x 168 h | 2.97 | 3.34 | 3.49 | 0.55 / 0.61 |
| `/predict`, 100 segments x 168 h | 4.64 | 4.91 | 5.01 | 1.06 / 1.24 |
| `/run`, 50 segments x 7 h, no edits | 3.07 | 3.56 | 3.63 | 0.52 / 0.67 |
| Closure, then `/run` (recompute) | 197 and 208 (2 calls) | | | 126 / 178 |
| The same run again (edit cache) | 10.0 and 11.4 | | | 2.9 / 3.2 |

- **Precomputed calls missed the 2 s target on Cloud Run** (criterion 9): p95 3.3 to 4.9 s, about four to five times the laptop's. The next section finds where the time went and fixes it.
- **A closure took 3.3 to 3.5 minutes**, within the service's 900 s timeout and inside the 2 to 4 minutes assumed for Cloud Run. The image's numba cache is built for a generic CPU (above); no compile was needed, but the code runs without host-specific instructions.
- The build's own warm-up on the GitHub runner took 88.5 s for a closure and 71.9 s for an entrance (the deploy log).

## Where the time goes on Cloud Run

Profiled on 5 December 2026 (07:15 to 08:10 UTC), release `rich-v4_portable-v3_te219fd26`, from the `romit/latency-profile` branch.

### Method

- Every response now carries a `Server-Timing` header (`src/api/timing.py`), for example `weather;dur=5.0, features;dur=238.0, features.events;dur=135.0, model;dur=506.0, assemble;dur=79.0, other;dur=37.0, total;dur=876.0`, in milliseconds:
  - `weather` is the forecast lookup;
  - `features` is the feature build, split into `features.time` (calendar and sun), `features.weather` (the join), `features.shade` (slope and shade), `features.events`, `features.segments` (the segment table) and `features.sources`;
  - `model` is the three LightGBM models;
  - `assemble` is the response body (for `/predict`);
  - `other` is the rest of `total`: routing, parsing and FastAPI's own encoding;
  - `total` stops when the headers go out.

  A stage costs two clock reads, so the header is always on. In a browser, the header shows in the network panel's Timing tab.
- With `STOA_PROFILE=1` set on a revision, `?profile=1` returns a text profile instead of the body: the 40 functions seen most often on a sampled stack, plus what the container reports about its CPUs and thread pools (`os.cpu_count()`, affinity, the cgroup quota, threadpoolctl, the kernel). It samples every thread's stack every 2 ms. cProfile can't do this job: FastAPI runs sync endpoints in a worker thread, and cProfile only sees the thread it was started in. Under gVisor a tick took about 6 ms, not 2 ms, so read the counts as proportions. Normal deploys don't set the variable.
- Each variant was its own revision with no traffic, under a tag (`ops/gcp/deploy_api.sh --no-promote --tag <name> --cloud-build`, with `STOA_API_EXTRA_ENV=STOA_PROFILE=1`). They had the live service's settings: 4 vCPU, 8 GiB, concurrency 4, `OMP_NUM_THREADS=NUMBA_NUM_THREADS=4`, Cloud Run's default execution environment. The same image went to Cloud Build (native amd64), because this Mac had no Docker running. Traffic stayed on `stoa-api-00046-quv` throughout. All tags were removed at the end.
- Each endpoint was called 20 times in a row from a laptop on the US east coast with `requests` (`/health` round trip 0.08 s), after one warm-up call. The calls were `/predict` 1 segment x 168 h, `/predict` 100 sensor segments x 168 h, and `/run` 50 segments x 7 h. Median and p95 are client wall times; stage times are medians of the header.
- The same calls ran against a local uvicorn with the release's tables and models at 1, 2 and 4 threads. The load average was 9 to 25 from other agents' jobs (lower, 2 to 10, for the final runs), so the laptop numbers are noisy.

### What the container sees

| | Gen1 (the default here) | Gen2 |
|---|---|---|
| Kernel | `4.19.0-gvisor` (gVisor sandbox) | `6.18.60` |
| `os.cpu_count()` / affinity | 8 / 8 | 10 / 10 |
| CPU quota (cgroup v1) | 800000/100000 (8) | 417100/100000 (about 4.2) |
| Thread pools (threadpoolctl) | OpenMP 4 (LightGBM's libgomp), OpenBLAS 4 | the same |

Python sees more CPUs than the 4 vCPU it is billed for. LightGBM and numba take their thread counts from `OMP_NUM_THREADS` and `NUMBA_NUM_THREADS` (4), so they don't oversubscribe. OpenBLAS also follows `OMP_NUM_THREADS`. Any code that sizes a pool from `os.cpu_count()` would start 8 or 10 threads. The `/predict` path runs no numba code, so `NUMBA_CPU_NAME=generic` doesn't affect it. `/predict` runs one model, the variant asked for.

### Stage breakdown before the fix

Median milliseconds per stage; laptop at 1 and 2 threads, Cloud Run gen1 at 4 (revision `stoa-api-00049-xuq`: the live code plus the timing header).

| Stage | 1 x 168, laptop 1 / 2 thr | 1 x 168, Cloud Run | 100 x 168, laptop 1 / 2 thr | 100 x 168, Cloud Run | `/run` 50 x 7, Cloud Run |
|---|---|---|---|---|---|
| `features.events` | 396 / 416 | 1,742 | 440 / 688 | 1,694 | 1,651 |
| `features.segments` | 49 / 50 | 126 | 55 / 82 | 134 | 126 |
| `features.shade` | 12 / 12 | 73 | 32 / 44 | 128 | 92 |
| `features.time` + `features.weather` | 13 / 14 | 51 | 39 / 63 | 120 | 51 |
| `model` | 5 / 5 | 10 | 202 / 310 | 495 | 12 |
| `assemble` | 1 / 1 | 4 | 138 / 213 | 400 | |
| `weather`, `other` | 5 / 5 | 18 | 12 / 24 | 30 | 42 |
| Total | 486 / 510 | 2,043 | 922 / 1,481 | 3,140 | 1,992 |

The laptop's 4-thread run gave the same picture (100 x 168: events 685, model 307, assemble 218, total 1,462 ms).

Most of the time went to work that doesn't depend on the request.
- Event features took 1.7 s of every call, whatever its size. `training_frame.event_columns` re-read `configs/events.yaml`, the AFL attendance CSV, the bias config and the 318,000-row venue distance table on every request, and rebuilt every venue's event hours with a Python loop (5,000 `pd.date_range` calls). That took about 0.4 s on the laptop and four times as long on Cloud Run, where file reads cross the gVisor sandbox and single-core Python is slower.
- `training_frame`'s column lists re-read the YAML configs three times per request (`features.segments`).
- Larger calls also paid for per-row work: one pydantic object per row in the response (`assemble`, 0.4 s for 16,800 rows), time and weather features computed per row when they depend only on the hour, and a scan of the 1.7-million-row shade table.
- The model took 0.5 s for 16,800 rows (three LightGBM models), 1.6 to 2.5 times the laptop's time, and grows with the rows.

Python ran three to four times slower per core than on the laptop, and this fixed work ran on every request. The thread settings were right for the vCPUs, and no stage pointed at the sandbox beyond that per-core slowdown.

### What was changed

All on this branch, with tests (`tests/api/test_timing.py`, `tests/features/test_events.py`):
1. `SiteTables.events` reads the event log and venue distances once per site. It holds `training_frame.event_inputs`, a new split of `event_columns` into the part that reads files and the part that works on rows. `event_columns(..., inputs=)` uses them and takes only the rows' segments from the distance table. Training calls it as before. The scenario engine's edited tables read their own venue distances, because the cache isn't a dataclass field and isn't copied.
2. The column lists are cached on `SiteTables`.
3. `/predict` writes its JSON directly (`predict_body`): the same fields and values as `PredictResponse`, which still documents the schema.
4. Time and weather features are built once per distinct hour and repeated for each segment.
5. Shade rows are found by position from a per-segment index built once.
6. Responses over 4 KB are gzipped for clients that ask (level 5). A 16,800-row `/predict` goes from 2.4 MB to about 0.23 MB, which cut its wall time by about 0.1 to 0.25 s.

Before and after, the outputs were compared on the release's real tables: 100 sensor segments x 168 h, both variants, two weeks with events at the MCG and Marvel Stadium (28 October and 9 November 2026). All 67,200 predictions and the `sources` blocks were identical.

### Results

Client wall time in seconds, median / p95 of 20 calls, 4 vCPU.

| Revision | `/predict` 1 x 168 | `/predict` 100 x 168 | `/run` 50 x 7 |
|---|---|---|---|
| Live `stoa-api-00046-quv`, same hour | 2.96 / 5.64 | 4.16 / 4.51 | 2.88 / 3.27 |
| Live code + timing header (`00049`, gen1) | 2.13 / 2.24 | 3.32 / 3.59 | 2.05 / 2.16 |
| the same, repeated 45 minutes later | 2.03 / 2.15 | 3.25 / 3.60 | 2.13 / 2.25 |
| Changes 1 to 3 (`00050`, gen1) | 0.40 / 0.48 | 1.78 / 1.93 | 0.41 / 0.51 |
| the same, repeated | 0.39 / 0.48 | 1.70 / 1.92 | 0.42 / 0.50 |
| Changes 1 to 3, 2 threads (`00052`, gen1) | 0.35 / 0.38 | 1.46 / 1.61 | 0.37 / 0.43 |
| Changes 1 to 3, gen2 (`00051`) | 0.31 / 0.40 | 1.26 / 1.42 | 0.35 / 0.38 |
| Changes 1 to 6, shade by index lookup (`00053`, gen1) | 0.48 / 0.52 | 1.02 / 1.08 | 0.34 / 0.41 |
| Changes 1 to 6 (`00054`, gen1), on this branch | 0.31 / 0.31 | 0.99 / 1.02 | 0.28 / 0.33 |
| Changes 1 to 6, gen2 (`00055`) | 0.36 / 0.41 | 1.23 / 1.33 | 0.41 / 0.41 |

Stage times on `00054` (median ms): for 100 x 168, `features` 238 (events 135, time 48, shade 18), `model` 506, `assemble` 79, `other` 37, total 876. For 1 x 168, total 206; for `/run`, total 220. On the laptop the same code takes 0.05 s for 1 x 168 and 0.25 s for 100 x 168 at 1, 2 or 4 threads.

- The p95 is now 0.3 to 1.0 s for all three calls, under the 2 s target (criterion 9). The remaining large cost is the model on large requests (0.5 s for 16,800 rows).
- Gen2 and the thread count made no consistent difference. Gen2 was faster than gen1 with changes 1 to 3 and slower with changes 1 to 6, and 2 threads beat 4 by less than repeats of one revision differ. Each revision runs on its own instance, so instance-to-instance spread (about 0.2 s on the large call) is as big as these effects.
- The live revision was 0.8 s slower than the same code on a fresh revision measured at the same time. Its instance had been up for hours with closures in its edit cache. Loading the routing graph didn't slow later predictions on the laptop (garbage collection over the extra 140,000 objects cost nothing visible), so the cause wasn't found.

### Recommendation

- Deploy this branch. Keep the service settings as they are (gen1 default, 4 vCPU, 4 threads): the closures need the cores, and neither gen2 nor 2 threads helped reliably.
- Keep the `Server-Timing` header, and use `--no-promote` with `STOA_PROFILE=1` to profile a revision without moving traffic. Don't set `STOA_PROFILE` on a revision that serves traffic.
- If large requests need to get faster still, the next step is the model: 16,800 rows x 3 LightGBM models. Fewer hours per request, or predicting the quantile models only when the caller wants the range, would cut it. Neither was tried.
- One closure on `00054` (a new sensor segment, then `/run` 50 x 7) took 148 s, against 197 and 208 s on the live revision earlier; the recompute is numba code this branch doesn't touch, so read that as instance spread. Running the same edited scenario again took 2.0 and 1.9 s, against 10.0 and 11.4 s before: the edited tables now read their event inputs once. It predicts more segments than the run asked for (the ones near the closure as well), so its `model` stage is 0.75 s and `features.events` 0.4 s.
- Not measured: concurrent requests and cold starts.

## What wasn't measured

- Cloud Run under concurrent requests, and a cold start's first request (the instance was warm for every call above).
- Thread caps on macOS limit thread counts only; the runs couldn't be pinned to cores or kept apart from other jobs (see "How it was measured").
- The 1-thread and 4-thread heavy rows have 1 and 2 calls, not 5, to fit the time available; the light rows have 5.
- The LLM (`/messages`), which calls Vertex AI and was off.
