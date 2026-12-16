"""Strict JSON encoder walking dataclasses directly without asdict(); rejects NaN and Inf (ADR-010)."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import json
import math
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from enter_core.types.lifted import Lifted
from enter_core.types.pvalue import PValue


def _walk_strict(obj: Any) -> Any:
    """Recursively convert enter_core objects to strict JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} rejected by strict JSON encoder.")
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite numpy float {fv!r} rejected by strict JSON encoder.")
        return fv
    if isinstance(obj, np.ndarray):
        return [_walk_strict(x) for x in obj.tolist()]
    if isinstance(obj, Lifted):
        return _walk_strict(obj.to_dict())
    if isinstance(obj, PValue):
        return _walk_strict(obj.to_dict())
    if isinstance(obj, Enum):
        return _walk_strict(obj.value)
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _walk_strict(getattr(obj, f.name))
            for f in dataclasses.fields(obj)
        }
    if isinstance(obj, Mapping):
        return {str(k): _walk_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_walk_strict(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_walk_strict(v) for v in obj), key=str)
    raise TypeError(f"Object of type {type(obj).__name__} is not strictly JSON-serializable.")


def dumps_strict(payload: Any, *, indent: int | None = 2, sort_keys: bool = True) -> str:
    """Serialize payload to deterministic strict JSON (allow_nan=False, no asdict())."""
    sanitized = _walk_strict(payload)
    return json.dumps(sanitized, indent=indent, sort_keys=sort_keys, allow_nan=False)
