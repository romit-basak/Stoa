# Model cards

One card per model that Stoa trains and serves, following Mitchell et al., "Model Cards for Model Reporting" (2019). Each card gives the model's version, intended use, what it shouldn't be used for, its training and evaluation data, its results and its caveats. Every number in a card cites the document it comes from.

| Model | Registered as | Serving | Card |
|---|---|---|---|
| Flow model, rich (Melbourne) | `stoa-flow-rich` v4 | Release `rich-v4_portable-v3_t0a0bad2d` | [flow_rich.md](flow_rich.md) |
| Flow model, portable (other cities) | `stoa-flow-portable` v3 | Release `rich-v4_portable-v3_t0a0bad2d` | [flow_portable.md](flow_portable.md) |
| Path segmentation U-Net | Not in the model registry (three seed checkpoints under `data/models/segmentation/`) | Not served; its output is a list of candidate paths for a planner to check, and the graph stays OSM-only | [segmentation.md, "Model card"](../segmentation.md#model-card-path-segmentation-u-net) |

The flow cards describe the champions as of 4 December 2026. A retrain can move the `champion` alias to a newer version; when it does, the card for that variant needs updating from the new run's report and metrics.

The simulation layer (forecast mode, route-sampling walkers, microsimulation) is built on physical rules rather than a trained model, so it has no card. Its validation is in [docs/simulation/](../../simulation/).
