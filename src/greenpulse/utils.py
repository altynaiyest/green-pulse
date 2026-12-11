from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "figures"
MET = ROOT / "reports" / "metrics"
MODELS = ROOT / "models"
SEEDS = [0, 1, 2, 3, 4]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_json(obj, name: str) -> Path:
    MET.mkdir(parents=True, exist_ok=True)
    p = MET / name
    p.write_text(json.dumps(obj, indent=2, default=_default))
    return p


def load_json(name: str):
    return json.loads((MET / name).read_text())


def savefig(fig, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / name
    fig.savefig(p, dpi=130, bbox_inches="tight")
    return p


def mean_sd(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "n": int(len(x))}


def bootstrap_ci(values, stat=np.mean, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    bs = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(n_boot)]
    return float(stat(values)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))
