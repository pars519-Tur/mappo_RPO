"""utils.py

Small utilities for experiment management (logging, seeding, serialization).
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_global_seeds(seed: int) -> None:
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_seed(seed: int) -> None:
    """Backwards-compatible alias for :func:`set_global_seeds`.
    """
    set_global_seeds(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_jsonable(obj: Any) -> Any:
    """Convert objects (dataclasses, numpy types) to JSON-serializable form."""
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_json(path: str | Path, data: Dict[str, Any]) -> None:
    """Serialize *data* to a JSON file at *path*, creating parent directories.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=to_jsonable)


def load_json(path: str | Path) -> Dict[str, Any]:
    """Load and return the JSON object stored at *path*."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
