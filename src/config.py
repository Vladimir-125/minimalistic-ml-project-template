"""Minimal YAML config loader with attribute access and experiment merging."""

import copy
from pathlib import Path

import yaml


class Config(dict):
    """A dict that also allows attribute access, e.g. ``cfg.model.backbone``.

    Nested dicts are wrapped lazily so the whole tree is attribute-accessible.
    """

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[key] = value
        return value


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a deep copy of ``base`` with ``override`` recursively merged in."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str = "config/config.yaml", experiment: str | None = None) -> Config:
    """Load the base YAML config, optionally merging an experiment override on top."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if experiment:
        exp_path = Path(config_path).parent / "experiment" / f"{experiment}.yaml"
        with open(exp_path) as f:
            override = yaml.safe_load(f)
        cfg = _deep_merge(cfg, override)
    return Config(cfg)


def to_dict(cfg) -> dict:
    """Recursively convert a Config (or any dict) into plain dicts for serialization."""
    if isinstance(cfg, dict):
        return {key: to_dict(value) for key, value in cfg.items()}
    return cfg
