"""Load a registered flow model (the bundle from src/models/flow/bundle.py) for serving.

`uri` is anything mlflow.pyfunc.load_model takes: `models:/stoa-flow-rich@champion` through
a tunnel to the team's MLflow during development, or a local directory holding a saved
bundle. The serving image carries a published release (src/serving/publish.py): a folder
per variant with the MLflow model in `model/` and its registry details in `model.json`, so
the label still names the registered version without a registry to ask. Loading checks
that the model expects exactly the columns src/api/features.py builds for its variant, so a
schema change in training can't reach serving unnoticed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.api.timing import stage
from src.features import training_frame as tf


@dataclass
class LoadedModel:
    variant: str
    uri: str
    columns: list[str]
    predictor: Any  # has .predict(DataFrame) -> DataFrame with predicted, lower, upper
    name: str | None = None
    version: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    run_id: str | None = None

    @property
    def label(self) -> str:
        if self.name and self.version:
            return f"{self.name} v{self.version}"
        return self.uri

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        with stage("model"):
            return self.predictor.predict(features[self.columns])


def expected_columns(variant: str) -> list[str]:
    return (
        tf.row_features(variant)
        + tf.derived_features(variant)
        + tf.segment_features(variant)
    )


def resolve(
    uri: str,
) -> tuple[str, str | None, str | None, dict[str, float], str | None]:
    """(URI to load, name, version, the training run's metrics, its run id).

    An alias (models:/stoa-flow-rich@champion) is turned into its version number first and
    that version is loaded, so the label always names the loaded model even if a promotion
    moves the alias in between. Other URIs load as given, without a name or version.
    """
    m = re.fullmatch(r"models:/([^/@]+)(?:@([^/]+)|/(\d+))", uri)
    if not m:
        return uri, None, None, {}, None
    from mlflow import MlflowClient

    client = MlflowClient()
    name, alias, number = m.groups()
    mv = (
        client.get_model_version_by_alias(name, alias)
        if alias
        else client.get_model_version(name, number)
    )
    metrics = client.get_run(mv.run_id).data.metrics if mv.run_id else {}
    keep = ("log_mae_cv", "coverage80_cv", "log_mae_holdout", "wape_cv")
    return (
        f"models:/{name}/{mv.version}",
        name,
        str(mv.version),
        {k: v for k, v in metrics.items() if k in keep},
        mv.run_id,
    )


def published(
    uri: str,
) -> tuple[str, str | None, str | None, dict[str, float], str | None] | None:
    """resolve()'s answer for a published variant folder (model/ + model.json), else None."""
    meta_path = Path(uri) / "model.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    return (
        str(Path(uri) / "model"),
        meta.get("name"),
        str(meta["version"]) if meta.get("version") is not None else None,
        meta.get("metrics", {}),
        meta.get("run_id"),
    )


def load(variant: str, uri: str) -> LoadedModel:
    import mlflow.pyfunc

    load_uri, name, version, metrics, run_id = published(uri) or resolve(uri)
    pyfunc = mlflow.pyfunc.load_model(load_uri)
    bundle = pyfunc.unwrap_python_model()
    columns = list(getattr(bundle, "columns", []))
    want = expected_columns(variant)
    if set(columns) != set(want):
        missing = sorted(set(want) - set(columns))[:5]
        extra = sorted(set(columns) - set(want))[:5]
        raise ValueError(
            f"{uri} doesn't expect the {variant} features: missing {missing}, extra {extra}"
        )
    return LoadedModel(
        variant, uri, columns, bundle_predictor(bundle), name, version, metrics, run_id
    )


def bundle_predictor(bundle: Any) -> Any:
    class _Predictor:
        def predict(self, features: pd.DataFrame) -> pd.DataFrame:
            return bundle.predict(None, features)

    p = _Predictor()
    # The bundle's own models, for explanations (src/agents/runtime.py FlowRuntime.explain).
    p.bundle = bundle
    return p
