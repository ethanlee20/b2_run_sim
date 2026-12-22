"""Strict, zero-regex typed parameter schemas built on Pydantic v2.

Allows AI agents (and humans) to pass pure, schema-validated data values
(``sim_params`` / ``recon_params``) to human-audited steering templates via
``B2_RUN_SIM_PARAMS_JSON``. Only booleans, bounded numbers/intervals, and
explicitly allowlisted string enums/lists are permitted.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    StrictBool,
    StrictInt,
    TypeAdapter,
    model_validator,
)

from .model import Interval

PARAM_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
SAFE_STR_FORBIDDEN_RE = re.compile(r"(\.\.|[/\\$`;&|\n\r\x00'\"<>])")


def _reject_bool(v: Any) -> Any:
    if isinstance(v, bool):
        raise ValueError("bool is not allowed for a numeric parameter")
    return v


def _safe_choice(v: str) -> str:
    if not isinstance(v, str) or not v or len(v) > 64:
        raise ValueError("choice must be a 1..64 char string")
    if SAFE_STR_FORBIDDEN_RE.search(v):
        raise ValueError(f"forbidden path/shell/quote characters: {v!r}")
    return v


_NumFloat = Annotated[FiniteFloat, BeforeValidator(_reject_bool)]
_SafeChoice = Annotated[str, BeforeValidator(_safe_choice)]


class _BaseParam(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default: Any = None
    nullable: bool = False
    description: str = ""

    def _adapter(self) -> TypeAdapter[Any]:
        raise NotImplementedError

    def validate_value(self, value: Any) -> Any:
        if value is None:
            if self.nullable:
                return None
            raise ValueError("null is not allowed")
        return self._adapter().validate_python(value)

    @model_validator(mode="after")
    def _check_default(self) -> _BaseParam:
        self.default = self.validate_value(self.default)
        return self

    def to_public_dict(self) -> dict[str, Any]:
        return {
            k: v
            for k, v in self.model_dump().items()
            if k in ("type", "default") or (v not in (None, False, ""))
        }


class BoolParam(_BaseParam):
    type: Literal["bool"] = "bool"

    def _adapter(self) -> TypeAdapter[Any]:
        return TypeAdapter(StrictBool)


class _BoundedParam(_BaseParam):
    min: FiniteFloat | None = None
    max: FiniteFloat | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> _BoundedParam:
        if (
            self.min is not None
            and self.max is not None
            and self.min > self.max
        ):
            raise ValueError(f"min ({self.min}) must be <= max ({self.max})")
        return self


class IntParam(_BoundedParam):
    type: Literal["int"] = "int"

    def _adapter(self) -> TypeAdapter[Any]:
        return TypeAdapter(
            Annotated[StrictInt, Field(ge=self.min, le=self.max)]
        )


class FloatParam(_BoundedParam):
    type: Literal["float"] = "float"

    def _adapter(self) -> TypeAdapter[Any]:
        return TypeAdapter(
            Annotated[_NumFloat, Field(ge=self.min, le=self.max)]
        )


class EnumParam(_BaseParam):
    type: Literal["enum"] = "enum"
    choices: list[_SafeChoice] = Field(min_length=1)

    def _adapter(self) -> TypeAdapter[Any]:
        return TypeAdapter(Literal[tuple(self.choices)])


class IntervalsParam(_BoundedParam):
    type: Literal["intervals"] = "intervals"
    max_items: PositiveInt = 32

    def _adapter(self) -> TypeAdapter[Any]:
        return TypeAdapter(
            Annotated[list[Interval], Field(max_length=self.max_items)]
        )

    def validate_value(self, value: Any) -> Any:
        if value is None:
            return super().validate_value(value)
        if not isinstance(value, (list, tuple)):
            raise ValueError("expected list of [lo, hi] pairs")
        for item in value:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("each interval must be a [lo, hi] pair")
            _reject_bool(item[0])
            _reject_bool(item[1])
        parsed: list[Interval] = self._adapter().validate_python(value)
        out: list[list[float]] = []
        for iv in parsed:
            if self.min is not None and iv.left < self.min:
                raise ValueError(f"interval lo ({iv.left}) < min ({self.min})")
            if self.max is not None and iv.right > self.max:
                raise ValueError(
                    f"interval hi ({iv.right}) > max ({self.max})"
                )
            out.append([iv.left, iv.right])
        return out


class StrListParam(_BaseParam):
    type: Literal["str_list"] = "str_list"
    choices: list[_SafeChoice] = Field(min_length=1)
    max_items: PositiveInt = 32

    def _adapter(self) -> TypeAdapter[Any]:
        lit = Literal[tuple(self.choices)]
        return TypeAdapter(
            Annotated[list[lit], Field(max_length=self.max_items)]
        )


ParamSpec = Annotated[
    BoolParam
    | IntParam
    | FloatParam
    | EnumParam
    | IntervalsParam
    | StrListParam,
    Field(discriminator="type"),
]


class ProfileParamsSchema(BaseModel):
    """Parameter schema declared on a read-only gate steering profile."""

    model_config = ConfigDict(extra="forbid")

    sim: dict[str, ParamSpec] = Field(default_factory=dict)
    recon: dict[str, ParamSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_keys(self) -> ProfileParamsSchema:
        for sec_name, sec in (("sim", self.sim), ("recon", self.recon)):
            for key in sec:
                if not PARAM_KEY_RE.match(key):
                    raise ValueError(
                        f"Invalid {sec_name} parameter name: {key!r}"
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
            try:
                resolved[key] = specs[key].validate_value(
                    data.get(key, specs[key].default)
                )
            except Exception as exc:
                raise ValueError(f"{section}_params.{key}: {exc}") from exc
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
    return (
        json.dumps(
            {"sim": sim_params, "recon": recon_params},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
