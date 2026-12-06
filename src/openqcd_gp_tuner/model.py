"""Represent parsed openQCD runs and proposed tuning candidates."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Scalar = int | float | str
ParameterValue = Scalar | list[Scalar]


@dataclass(frozen=True)
class Observation:
    """One completed openQCD run parsed from an output log."""

    source_file: str
    parameters: dict[str, ParameterValue]
    metrics: dict[str, Any]
    context: dict[str, Any] = field(default_factory=dict)
    run_id: str | None = None

    @property
    def has_timing(self) -> bool:
        """Return whether either supported solver timing metric is present."""
        return (
            self.metrics.get("solve_time_sec") is not None
            or self.metrics.get("average_time_sec") is not None
        )

    @property
    def has_valid_timing(self) -> bool:
        """Return whether the selected solver timing is finite and positive."""
        try:
            timing = self.solve_time_sec
        except (TypeError, ValueError, OverflowError):
            return False
        return math.isfinite(timing) and timing > 0.0

    @property
    def solve_time_sec(self) -> float:
        """Return the primary or average solver time, or raise if neither exists."""
        value = self.metrics.get("solve_time_sec")
        if value is None:
            value = self.metrics.get("average_time_sec")
        if value is None:
            raise ValueError(f"observation {self.source_file!r} has no solver timing")
        return float(value)

    @property
    def is_successful(self) -> bool:
        """Return whether timing and parsed solver/runtime status are acceptable."""
        if not self.has_valid_timing:
            return False
        if self.metrics.get("oom_error") or self.metrics.get("runtime_error"):
            return False
        solver_failed = self.metrics.get("solver_failed")
        if solver_failed not in (None, 0):
            return False
        for value in self.metrics.get("ifail_values", []):
            if value != 0:
                return False
        return True

    def objective(self, invalid_penalty: float = 10.0) -> float:
        """Return timing, scaling a timed but unsuccessful run by invalid_penalty."""
        if not self.has_valid_timing:
            return math.nan
        base = self.solve_time_sec
        if self.is_successful:
            return base
        return base * invalid_penalty

    def to_record(self) -> dict[str, Any]:
        """Return the JSON-serializable observation record."""
        return {
            "run_id": self.run_id,
            "source_file": self.source_file,
            "parameters": self.parameters,
            "metrics": self.metrics,
            "context": self.context,
        }

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Observation":
        """Construct an observation from a stored JSON record."""
        return cls(
            run_id=record.get("run_id"),
            source_file=str(record.get("source_file", "")),
            parameters=dict(record.get("parameters", {})),
            metrics=dict(record.get("metrics", {})),
            context=dict(record.get("context", {})),
        )


@dataclass(frozen=True)
class Candidate:
    """A proposed next parameter point."""

    parameters: dict[str, ParameterValue]
    acquisition: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        """Return the JSON-serializable candidate record."""
        return {"parameters": self.parameters, "acquisition": self.acquisition}

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Candidate":
        """Construct a candidate from a record containing parameters."""
        if "parameters" not in record:
            raise ValueError("candidate JSON must contain a 'parameters' object")
        return cls(
            parameters=dict(record["parameters"]),
            acquisition=dict(record.get("acquisition", {})),
        )


def default_run_id(path: Path) -> str:
    """Return the filename stem used as the default run identifier."""
    return path.stem
