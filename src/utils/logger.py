"""Console + file logging and config loading."""
import logging
import os
import re
import sys
from datetime import datetime

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


_ENV = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def expand_env(v):
    """Replace ${VAR} / ${VAR:-default} in config strings (DATA_ROOT, CSB_ROOT); other values are returned unchanged."""
    if isinstance(v, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), v)
    if isinstance(v, dict):
        return {k: expand_env(x) for k, x in v.items()}
    if isinstance(v, list):
        return [expand_env(x) for x in v]
    return v


def load_config(path: str = "configs/default.yaml") -> dict:
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    with open(path, "r", encoding="utf-8") as f:
        return expand_env(yaml.safe_load(f))


def abspath(p: str) -> str:
    """Resolve a config path relative to the project root."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def get_logger(name: str, log_dir: str = "outputs/logs") -> logging.Logger:
    log_dir = abspath(log_dir)
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fh = logging.FileHandler(os.path.join(log_dir, f"{name}_{stamp}.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger
