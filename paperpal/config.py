"""Load YAML configs and apply dotted overrides like `retrieval.alpha=0.3`."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()


def set_key(cfg: dict, dotted: str, value) -> None:
    """Set a nested key in place: set_key(cfg, "retrieval.alpha", 0.3) -> cfg["retrieval"]["alpha"] = 0.3.
    Missing intermediate dicts are created.
    """
    node = cfg
    *parents, last = dotted.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Read a YAML config file and apply CLI-style overrides such as ["retrieval.method=bm25"].
    Each value is parsed as YAML, so "0.3" becomes a float and "null" becomes None.
    """
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides or []:
        key, value = item.split("=", 1)
        set_key(cfg, key, yaml.safe_load(value))
    return cfg


def with_overrides(cfg: dict, overrides: dict) -> dict:
    """Copy of cfg with {"retrieval.method": "bm25", ...} applied."""
    new = copy.deepcopy(cfg)
    for k, v in overrides.items():
        if k != "name":
            set_key(new, k, v)
    return new
