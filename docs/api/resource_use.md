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
- `OMP_NUM_THREADS` and `NUMBA_NUM_THREADS` equal to `--cpu`. Whether Python inside Cloud Run sees the allocated vCPUs or the host's cores as `os.cpu_count()` wasn't checked; if it sees the host's, numba and LightGBM start more threads than there are vCPUs and slow each other down.

## On Cloud Run (5 December 2026)

Measured on the live service (`stoa-api`, revision `stoa-api-00046-quv`, release `rich-v4_portable-v3_te219fd26`; 4 vCPU, 8 GiB, the settings below) from a laptop on the US east coast, between 02:01 and 02:12 UTC. A `/health` round trip took 0.12 s, so the times are nearly all server time. Each precomputed call was made 20 times in a row on one warm instance; a closure was made twice, each on a new sensor segment in a new session, then the same run repeated. The request logs give the same server latency (about 4.5 s for the 100-segment `/predict`).

| Endpoint | Median (s) | p95 (s) | Max (s) | Laptop, 2 threads: median / p95 (s) |
|---|---|---|---|---|
| `/predict`, 1 segment x 168 h | 2.97 | 3.34 | 3.49 | 0.55 / 0.61 |
| `/predict`, 100 segments x 168 h | 4.64 | 4.91 | 5.01 | 1.06 / 1.24 |
| `/run`, 50 segments x 7 h, no edits | 3.07 | 3.56 | 3.63 | 0.52 / 0.67 |
| Closure, then `/run` (recompute) | 197 and 208 (2 calls) | | | 126 / 178 |
| The same run again (edit cache) | 10.0 and 11.4 | | | 2.9 / 3.2 |

- **Precomputed calls miss the 2 s target on Cloud Run** (criterion 9): p95 3.3 to 4.9 s, about four to five times the laptop's. Where the time goes wasn't measured. Candidates to check: how many vCPUs the container actually gets for LightGBM's threads, the sandbox's overhead, and the feature build per request. A profile on a deployed revision would tell them apart.
- **A closure took 3.3 to 3.5 minutes**, within the service's 900 s timeout and inside the 2 to 4 minutes assumed for Cloud Run. The image's numba cache is built for a generic CPU (above); no compile was needed, but the code runs without host-specific instructions.
- The build's own warm-up on the GitHub runner took 88.5 s for a closure and 71.9 s for an entrance (the deploy log).

## What wasn't measured

- Cloud Run under concurrent requests, and a cold start's first request (the instance was warm for every call above).
- Thread caps on macOS limit thread counts only; the runs couldn't be pinned to cores or kept apart from other jobs (see "How it was measured").
- The 1-thread and 4-thread heavy rows have 1 and 2 calls, not 5, to fit the time available; the light rows have 5.
- The LLM (`/messages`), which calls Vertex AI and was off.
