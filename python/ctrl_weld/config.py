"""YAML config loading shared by all subpackages.

Configs live in ``configs/<kind>/<name>.yaml`` (kind = robot, camera, cage, ...).
Callers pass either a name (``"d405"``) or a path to a YAML file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "configs"


def config_path(kind: str, name_or_path: str | Path) -> Path:
    """Resolve a config name or path to an existing YAML file."""
    candidate = Path(name_or_path)
    if candidate.suffix in {".yaml", ".yml"} and candidate.exists():
        return candidate
    path = CONFIG_ROOT / kind / f"{name_or_path}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in (CONFIG_ROOT / kind).glob("*.yaml"))
        raise FileNotFoundError(
            f"no {kind} config {name_or_path!r}; available: {available}"
        )
    return path


def load_config(kind: str, name_or_path: str | Path) -> dict[str, Any]:
    """Load a YAML config as a dict."""
    with config_path(kind, name_or_path).open() as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise TypeError(f"{kind} config {name_or_path!r} is not a mapping")
    return data
