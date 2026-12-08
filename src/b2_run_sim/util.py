from typing import Any
from itertools import product
from dataclasses import dataclass, is_dataclass
from pathlib import Path
from json import load, dump
from hashlib import sha256


def product_combine(d: dict[Any, list | tuple]):
    prod = product(*d.values())
    out = [dict(zip(d.keys(), i)) for i in prod]
    return out


def safer_convert_to_int(
    x: float,
) -> int:
    assert x.is_integer()
    return int(x)


def load_json(
    path: Path | str,
) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f:
        out = load(f)
    return out


def dump_json(
    obj: dict,
    path: Path | str,
    *,
    overwrite: bool = False,
) -> None:
    path = Path(path)
    mode = "w" if overwrite else "x"
    with open(path, mode, encoding="utf-8") as f:
        dump(obj, f, indent=4)
        f.write("\n")


def dataclass_to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: dataclass_to_dict(getattr(obj, f.name))
                for f in obj.__dataclass_fields__.values()}
    if isinstance(obj, dict):
        return {k: dataclass_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [dataclass_to_dict(v) for v in obj]
    return obj


def save_dataclass_to_json_file(
    obj,
    path: Path | str,
    *,
    overwrite: bool = False,
) -> None:
    dump_json(dataclass_to_dict(obj), path, overwrite=overwrite)


def file_sha256(path: Path | str) -> str:
    path = Path(path)
    digest = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def linspace(
    start: float,
    stop: float,
    num_points: int,
    eps: float = 1e-5,
) -> list[float]:
    if num_points < 1:
        raise ValueError(
            "Need at least one point." f" Got: {num_points} points"
        )
    if num_points == 1:
        if start != stop:
            raise ValueError(
                "If creating only one point, start must equal stop."
            )
        return [start]
    num_spaces = num_points - 1
    spacing = (stop - start) / num_spaces
    out = [start + i * spacing for i in range(num_points)]
    assert len(out) == num_points
    assert (out[-1] >= stop - eps) and (out[-1] <= stop + eps)
    return out


@dataclass
class Interval:
    left: float
    right: float

    def as_tuple(self):
        return (self.left, self.right)

    def __iter__(self):
        return iter(self.as_tuple())

    @classmethod
    def from_value(cls, value) -> "Interval":
        if isinstance(value, Interval):
            return value
        if isinstance(value, dict):
            return cls(float(value["left"]), float(value["right"]))
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return cls(float(value[0]), float(value[1]))
        raise TypeError(f"Cannot build Interval from {value!r}")
