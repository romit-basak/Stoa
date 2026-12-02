"""Why the flow model predicted a number: Tree SHAP contributions grouped into families.

The runtime gets the contributions from LightGBM itself (`pred_contrib=True`), on the run's
feature rows. The mean model is Poisson with a log link, so the contributions are on the log
scale and add up with the bias to log(prediction):

    prediction = exp(bias) * exp(c_1) * exp(c_2) * ...

A family's contribution is the sum of its features' contributions, and it multiplies the
model's average prediction, exp(bias), by exp(sum). That's exact for the model, and it says
nothing about cause: a family's effect is how the model used those features, not what makes
people walk there. Families and their plain names are in configs/agents.yaml `explain`.
"""

from __future__ import annotations

import math
from typing import Any

from src.agents.event_spec import agents_config


def families(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    cfg = cfg if cfg is not None else agents_config()
    return list(cfg["explain"]["families"])


def family_of(feature: str, fams: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The first family that lists the feature's name or a prefix of it."""
    for f in fams:
        if any(feature == m or feature.startswith(m) for m in f["match"]):
            return f
    return None


def group(
    columns: list[str],
    contributions: Any,
    values: Any,
    fams: list[dict[str, Any]] | None = None,
    top: int = 3,
) -> list[dict[str, Any]]:
    """One entry per family, largest effect first: key, name, amenity, log (the summed
    contribution), factor, effect_pct, and the family's `top` features by size."""
    fams = fams if fams is not None else families()
    out: dict[str, dict[str, Any]] = {}
    other = {"key": "other", "name": "other features", "amenity": False}
    for col, c, v in zip(columns, contributions, values):
        f = family_of(col, fams) or other
        e = out.setdefault(
            f["key"],
            {
                "key": f["key"],
                "name": f["name"],
                "amenity": bool(f.get("amenity", False)),
                "log": 0.0,
                "features": [],
            },
        )
        e["log"] += float(c)
        e["features"].append(
            {
                "feature": col,
                "value": None if math.isnan(float(v)) else float(v),
                "contribution": float(c),
            }
        )
    rows = []
    for e in out.values():
        e["features"] = sorted(e["features"], key=lambda x: -abs(x["contribution"]))[
            :top
        ]
        e["factor"] = math.exp(e["log"])
        e["effect_pct"] = 100.0 * (e["factor"] - 1.0)
        rows.append(e)
    return sorted(rows, key=lambda e: -abs(e["log"]))
