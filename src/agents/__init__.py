"""The LLM intake agent (docs/agents/llm_agents.md): event spec, site gazetteer, place lookup."""

from pathlib import Path
from typing import Any

import yaml

from src.ingest.common import REPO_ROOT

CONFIG = REPO_ROOT / "configs" / "agents.yaml"


def load_agents_config(path: Path = CONFIG) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())
