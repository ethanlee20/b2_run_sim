"""Strict typed parameter schemas for read-only steering profiles.

Allows AI agents (and humans) to pass pure, schema-validated data values
(``sim_params`` / ``recon_params``) to human-audited steering templates via
``B2_RUN_SIM_PARAMS_JSON``, eliminating arbitrary code uploads while keeping
steering scripts immutable on the compute server.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    model_validator,
)

PARAM_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
SAFE_STR_FORBIDDEN_RE = re.compile(r"(\.\.|[/\\$`;&|\n\r\x00'\"<>])")

ParamType = Literal[
    "bool",
    "int",
    "float",
    "enum",
    "str",
    "intervals",
    "str_list",
]


def _check_safe_string(val: str, *, label: str, max_length: int) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{label}: expected str, got {type(val).__name__}")
    if len(val) > max_length:
        raise ValueError(
            f"{label}: length {len(val)} exceeds max_length={max_length}"
        )
    if SAFE_STR_FORBIDDEN_RE.search(val):
        raise ValueError(
            f"{label}: contains forbidden path/shell/quote characters: {val!r}"
        )
    return val


class ParamSpec(BaseModel):
    """Schema specification for one typed steering parameter."""

    model_config = ConfigDict(extra="forbid")

    type: ParamType
    default: Any = None
    required: bool = False
    nullable: bool = False
    min: FiniteFloat | None = None
    max: FiniteFloat | None = None
    choices: list[str] | None = None
    pattern: str | None = None
    max_length: PositiveInt = 64
    max_items: PositiveInt = 32
    description: str = ""

    @model_validator(mode="after")
    def _validate_spec(self) -> ParamSpec:
        if (
            self.min is not None
            and self.max is not None
            and self.min > self.max
        ):
            raise ValueError(
                f"min ({self.min}) must be <= max ({self.max})"
            )
        numeric_types = ("int", "float", "intervals")
        if (
            self.min is not None or self.max is not None
        ) and self.type not in numeric_types:
            raise ValueError(
                f"min/max only allowed for {numeric_types}, not {self.type!r}"
            )
        if self.type == "enum":
            if not self.choices:
                raise ValueError("enum parameter requires non-empty choices")
            for c in self.choices:
                _check_safe_string(
                    c, label="enum choice", max_length=self.max_length
                )
        if self.type == "str":
            if not self.pattern:
                raise ValueError(
                    "str parameter requires an explicit regex pattern"
                )
        if self.type == "str_list":
            if not self.choices and not self.pattern:
                raise ValueError(
                    "str_list parameter requires choices or regex pattern"
                )
            if self.choices:
                for c in self.choices:
                    _check_safe_string(
                        c, label="str_list choice", max_length=self.max_length
                    )
        if self.pattern is not None:
            try:
                re.compile(self.pattern)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern: {exc}") from exc

        if self.required:
            if self.default is not None:
                raise ValueError("required parameter must not set a default")
        else:
            if self.default is None and not self.nullable:
                raise ValueError(
                    "non-nullable parameter without default must set"
                    " required: true"
                )
            self.default = self.validate_value(self.default, label="default")
        return self

    def validate_value(self, value: Any, *, label: str) -> Any:
        if value is None:
            if self.nullable:
                return None
            raise ValueError(f"{label}: null is not allowed")

        if self.type == "bool":
            if not isinstance(value, bool):
                raise ValueError(
                    f"{label}: expected bool, got {type(value).__name__}"
                )
            return value

        if self.type == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"{label}: expected int, got {type(value).__name__}"
                )
            if self.min is not None and value < self.min:
                raise ValueError(f"{label}: {value} < min ({self.min})")
            if self.max is not None and value > self.max:
                raise ValueError(f"{label}: {value} > max ({self.max})")
            return value

        if self.type == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"{label}: expected float, got {type(value).__name__}"
                )
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(f"{label}: value must be finite")
            if self.min is not None and fval < self.min:
                raise ValueError(f"{label}: {fval} < min ({self.min})")
            if self.max is not None and fval > self.max:
                raise ValueError(f"{label}: {fval} > max ({self.max})")
            return fval

        if self.type == "enum":
            sval = _check_safe_string(
                value, label=label, max_length=self.max_length
            )
            assert self.choices is not None
            if sval not in self.choices:
                raise ValueError(
                    f"{label}: {sval!r} not in allowed choices {self.choices}"
                )
            return sval

        if self.type == "str":
            sval = _check_safe_string(
                value, label=label, max_length=self.max_length
            )
            assert self.pattern is not None
            if re.fullmatch(self.pattern, sval) is None:
                raise ValueError(
                    f"{label}: {sval!r} does not match pattern"
                    f" {self.pattern!r}"
                )
            return sval

        if self.type == "intervals":
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{label}: expected list of [lo, hi] pairs")
            if len(value) > self.max_items:
                raise ValueError(
                    f"{label}: {len(value)} items exceeds"
                    f" max_items={self.max_items}"
                )
            out: list[list[float]] = []
            for idx, item in enumerate(value):
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError(
                        f"{label}[{idx}]: expected 2-element [lo, hi] pair"
                    )
                lo_raw, hi_raw = item
                if (
                    isinstance(lo_raw, bool)
                    or isinstance(hi_raw, bool)
                    or not isinstance(lo_raw, (int, float))
                    or not isinstance(hi_raw, (int, float))
                ):
                    raise ValueError(
                        f"{label}[{idx}]: bounds must be finite numbers"
                    )
                lo, hi = float(lo_raw), float(hi_raw)
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    raise ValueError(f"{label}[{idx}]: bounds must be finite")
                if lo > hi:
                    raise ValueError(
                        f"{label}[{idx}]: lo ({lo}) must be <= hi ({hi})"
                    )
                if self.min is not None and lo < self.min:
                    raise ValueError(
                        f"{label}[{idx}]: lo ({lo}) < min ({self.min})"
                    )
                if self.max is not None and hi > self.max:
                    raise ValueError(
                        f"{label}[{idx}]: hi ({hi}) > max ({self.max})"
                    )
                out.append([lo, hi])
            return out

        if self.type == "str_list":
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{label}: expected list of strings")
            if len(value) > self.max_items:
                raise ValueError(
                    f"{label}: {len(value)} items exceeds"
                    f" max_items={self.max_items}"
                )
            out_s: list[str] = []
            for idx, item in enumerate(value):
                sval = _check_safe_string(
                    item,
                    label=f"{label}[{idx}]",
                    max_length=self.max_length,
                )
                if self.choices is not None and sval not in self.choices:
                    raise ValueError(
                        f"{label}[{idx}]: {sval!r} not in allowed choices"
                    )
                if (
                    self.pattern is not None
                    and re.fullmatch(self.pattern, sval) is None
                ):
                    raise ValueError(
                        f"{label}[{idx}]: {sval!r} does not match pattern"
                        f" {self.pattern!r}"
                    )
                out_s.append(sval)
            return out_s

        raise ValueError(f"{label}: unsupported parameter type {self.type!r}")

    def to_public_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type}
        if self.required:
            out["required"] = True
        else:
            out["default"] = self.default
        if self.nullable:
            out["nullable"] = True
        if self.min is not None:
            out["min"] = self.min
        if self.max is not None:
            out["max"] = self.max
        if self.choices is not None:
            out["choices"] = list(self.choices)
        if self.pattern is not None:
            out["pattern"] = self.pattern
        if self.type in ("intervals", "str_list"):
            out["max_items"] = self.max_items
        if self.description:
            out["description"] = self.description
        return out


class ProfileParamsSchema(BaseModel):
    """Parameter schema declared on a read-only gate steering profile."""

    model_config = ConfigDict(extra="forbid")

    sim: dict[str, ParamSpec] = Field(default_factory=dict)
    recon: dict[str, ParamSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_keys(self) -> ProfileParamsSchema:
        for section_name, section in (
            ("sim", self.sim),
            ("recon", self.recon),
        ):
            for key in section:
                if not PARAM_KEY_RE.match(key):
                    raise ValueError(
                        f"Invalid {section_name} parameter name: {key!r}"
                    )
        return self

    def validate_section(
        self,
        section: Literal["sim", "recon"],
        raw: Any,
    ) -> dict[str, Any]:
        specs = self.sim if section == "sim" else self.recon
        if raw is None:
            data: dict[str, Any] = {}
        elif isinstance(raw, dict):
            data = raw
        else:
            raise ValueError(f"{section}_params must be a mapping")

        extra = sorted(set(data) - set(specs))
        if extra:
            raise ValueError(
                f"Disallowed {section}_params key(s): {extra};"
                f" allowed: {sorted(specs)}"
            )
        resolved: dict[str, Any] = {}
        for key in sorted(specs):
            spec = specs[key]
            if key in data:
                resolved[key] = spec.validate_value(
                    data[key], label=f"{section}_params.{key}"
                )
            elif spec.required:
                raise ValueError(f"Missing required {section}_params.{key}")
            else:
                resolved[key] = spec.validate_value(
                    spec.default, label=f"{section}_params.{key}"
                )
        return resolved

    def validate_params(
        self,
        sim_params: Any = None,
        recon_params: Any = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return (
            self.validate_section("sim", sim_params),
            self.validate_section("recon", recon_params),
        )

    def to_public_dict(self) -> dict[str, dict[str, dict[str, Any]]]:
        return {
            "sim": {k: v.to_public_dict() for k, v in sorted(self.sim.items())},
            "recon": {
                k: v.to_public_dict() for k, v in sorted(self.recon.items())
            },
        }

    @classmethod
    def load(cls, path: Path | str) -> ProfileParamsSchema:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("params_schema.yaml must contain a YAML mapping")
        return cls.model_validate(raw)


def serialize_steer_params(
    sim_params: dict[str, Any],
    recon_params: dict[str, Any],
) -> str:
    """Canonical deterministic JSON string written to ``steer_params.json``."""
    payload = {"sim": sim_params, "recon": recon_params}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
