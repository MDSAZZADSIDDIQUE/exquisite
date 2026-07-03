"""Configuration loading, deep-merge, override parsing, and seed control.

A run's effective config is:  default.yaml  <-  --config file  <-  --set overrides.
Everything is plain nested dicts so it serialises cleanly to results/<run>/config.yaml.
"""
from __future__ import annotations

import os
import random
from copy import deepcopy
from typing import Any

import numpy as np
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "configs", "default.yaml")


def _read_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = deepcopy(val)
    return out


def _coerce_scalar(text: str) -> Any:
    """Parse a CLI --set value into a Python scalar/list via YAML semantics."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply ``--set a.b.c=value`` style overrides (dotted keys)."""
    cfg = deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must be of form key.subkey=value")
        dotted, raw = item.split("=", 1)
        keys = dotted.split(".")
        node = cfg
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot set '{dotted}': '{k}' is not a mapping")
        node[keys[-1]] = _coerce_scalar(raw)
    return cfg


def load_config(config_path: str | None = None,
                overrides: list[str] | None = None) -> dict:
    """Load the effective configuration dict."""
    cfg = _read_yaml(DEFAULT_CONFIG)
    if config_path and os.path.abspath(config_path) != os.path.abspath(DEFAULT_CONFIG):
        cfg = deep_merge(cfg, _read_yaml(config_path))
    cfg = apply_overrides(cfg, overrides)
    return cfg


def set_seeds(seed: int) -> None:
    """Fix all RNG sources we control. XGBoost/sampler seeds are passed explicitly."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def save_config(cfg: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, default_flow_style=False)
