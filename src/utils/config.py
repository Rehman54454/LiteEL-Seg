"""Layered config: configs/default.yaml <- train config <- its model config <- CLI --set overrides."""
import copy

import yaml

from src.utils.logger import abspath, load_config


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_overrides(cfg: dict, overrides) -> dict:
    """overrides: list of "a.b.c=value" strings; values parsed as YAML (numbers, bools, null, lists)."""
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def load_train_config(path: str, overrides=None, base: str = "configs/default.yaml") -> dict:
    cfg = load_config(base)
    train_cfg = load_config(path)
    cfg = deep_merge(cfg, train_cfg)
    cfg = apply_overrides(cfg, overrides)  # overrides may change model_config
    model_cfg = load_config(abspath(cfg["model_config"]))
    cfg = deep_merge(cfg, model_cfg)
    cfg = apply_overrides(cfg, overrides)  # ... and may also override model.* keys
    cfg["config_path"] = path
    return cfg
