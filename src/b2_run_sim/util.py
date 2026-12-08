from __future__ import annotations

from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Any


def product_combine(d: dict[Any, list | tuple]) -> list[dict]:
    return [dict(zip(d.keys(), row)) for row in product(*d.values())]


def file_sha256(path: Path | str) -> str:
    path = Path(path)
    digest = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def linspace(start: float, stop: float, num_points: int) -> list[float]:
    if num_points < 1:
        raise ValueError(f"Need at least one point; got {num_points}")
    if num_points == 1:
        if start != stop:
            raise ValueError(
                "If creating only one point, start must equal stop."
            )
        return [start]
    step = (stop - start) / (num_points - 1)
    return [start + i * step for i in range(num_points)]
