"""Define the fixed geometry, tunable parameters, and guards of a GP campaign."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, cast

from .global_h import fixed_context_from_global_h
from .model import ParameterValue, Scalar

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class DerivedFeatureSpec:
    """A deterministic feature added to the GP encoding but not rendered to openQCD."""

    name: str
    kind: str
    source: str
    bounds: tuple[float, float]
    log_scale: bool = False

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "DerivedFeatureSpec":
        """Construct a derived-feature specification from the search-space record."""
        bounds = record.get("bounds")
        if bounds is None:
            raise ValueError(f"{record['name']}: derived feature requires bounds")
        kind = record["kind"]
        return cls(
            name=record["name"],
            kind=kind,
            source=record["source"],
            bounds=cast(tuple[float, float], tuple(float(value) for value in bounds)),
            log_scale=kind.endswith("_log") or bool(record.get("log_scale")),
        )

    def encode(self, candidate: dict[str, ParameterValue]) -> list[float]:
        """Return the normalized derived feature for one complete candidate."""
        value = self.value(candidate)
        if value is None:
            raise ValueError(
                f"{self.name}: could not derive feature from {self.source}"
            )
        low, high = self.bounds
        return [_scale(value, low, high, self.log_scale)]

    def value(self, candidate: dict[str, ParameterValue]) -> float | None:
        """Return the configured tuple-derived value, or None when unavailable."""
        source_value = candidate.get(self.source)
        if not isinstance(source_value, list):
            return None
        numeric = [float(value) for value in source_value]
        if self.kind in {"tuple_product", "tuple_product_log"}:
            return float(math.prod(numeric))
        if self.kind == "tuple_max":
            return float(max(numeric))
        if self.kind == "tuple_mean":
            return float(sum(numeric) / len(numeric))
        raise ValueError(
            f"unsupported derived feature kind {self.kind!r} for {self.name}"
        )


@dataclass(frozen=True)
class ParameterSpec:
    """One tunable input-file parameter and its sampling/encoding rules."""

    name: str
    kind: str
    bounds: tuple[float, float] | None = None
    choices: tuple[Any, ...] | None = None
    step: int | float | None = None
    length: int | None = None
    baseline: ParameterValue | None = None
    log_scale: bool = False
    require_divides: tuple[int, ...] | None = None

    @classmethod
    def from_record(
        cls, record: dict[str, Any], local_lattice: Iterable[int] | None
    ) -> "ParameterSpec":
        """Construct a parameter specification and apply local-lattice divisibility."""
        kind = record["kind"]
        choices = record.get("choices")
        require_divides = None
        if record.get("require_divides_local_lattice"):
            if local_lattice is None:
                raise ValueError(
                    f"{record['name']} requires local_lattice in fixed_context"
                )
            require_divides = tuple(int(v) for v in local_lattice)
        bounds = record.get("bounds")
        return cls(
            name=record["name"],
            kind=kind,
            bounds=cast(tuple[float, float], tuple(float(v) for v in bounds))
            if bounds is not None
            else None,
            choices=tuple(_normalize_choice(v) for v in choices)
            if choices is not None
            else None,
            step=record.get("step"),
            length=record.get("length"),
            baseline=record.get("baseline"),
            log_scale=(kind == "log_float") or bool(record.get("log_scale")),
            require_divides=require_divides,
        )

    @property
    def dimension(self) -> int:
        """Return the number of encoded dimensions contributed by this parameter."""
        if self.kind == "int_tuple":
            if self.length is None:
                raise ValueError(f"{self.name}: int_tuple requires length")
            return self.length
        return 1

    def sample(self, rng: np.random.Generator) -> ParameterValue:
        """Sample one value under this parameter's bounds, choices, and divisibility."""
        np = _numpy()

        if self.choices is not None:
            return _copy_choice(self.choices[int(rng.integers(0, len(self.choices)))])

        if self.kind == "int":
            low, high = self._int_bounds()
            values = np.arange(low, high + 1, int(self.step or 1), dtype=int)
            return int(values[int(rng.integers(0, len(values)))])

        if self.kind in {"float", "log_float"}:
            float_low, float_high = self._float_bounds()
            if self.log_scale:
                return float(
                    math.exp(rng.uniform(math.log(float_low), math.log(float_high)))
                )
            return float(rng.uniform(float_low, float_high))

        if self.kind == "categorical":
            if self.choices is None:
                raise ValueError(f"{self.name}: categorical requires choices")

        if self.kind == "int_tuple":
            values = []
            if self.length is None:
                raise ValueError(f"{self.name}: int_tuple requires length")
            for index in range(self.length):
                low, high = self._tuple_int_bounds(index)
                step = int(self.step or 1)
                options = [value for value in range(low, high + 1, step)]
                if self.require_divides is not None:
                    dimension = self.require_divides[index]
                    options = [value for value in options if dimension % value == 0]
                if not options:
                    raise ValueError(
                        f"{self.name}: no valid tuple options for dimension {index}"
                    )
                values.append(int(options[int(rng.integers(0, len(options)))]))
            return values

        raise ValueError(f"unsupported parameter kind {self.kind!r} for {self.name}")

    def encode(self, value: ParameterValue) -> list[float]:
        """Normalize one valid parameter value for the GP feature vector."""
        if self.choices is not None and self.kind != "int_tuple":
            normalized_choices = [_choice_key(choice) for choice in self.choices]
            key = _choice_key(value)
            if key not in normalized_choices:
                raise ValueError(f"{self.name}: value {value!r} is not in choices")
            if len(normalized_choices) == 1:
                return [0.0]
            return [normalized_choices.index(key) / (len(normalized_choices) - 1)]

        if self.kind == "int_tuple":
            if not isinstance(value, list):
                raise ValueError(
                    f"{self.name}: expected list tuple value, got {value!r}"
                )
            encoded = []
            for index, item in enumerate(value):
                low, high = self._tuple_int_bounds(index)
                encoded.append(_scale(float(item), float(low), float(high), False))
            return encoded

        if self.kind in {"int", "float", "log_float"}:
            scalar_low, scalar_high = self._float_bounds()
            return [
                _scale(
                    float(cast(Scalar, value)), scalar_low, scalar_high, self.log_scale
                )
            ]

        if self.kind == "categorical":
            raise ValueError(f"{self.name}: categorical requires choices")

        raise ValueError(f"unsupported parameter kind {self.kind!r} for {self.name}")

    def _float_bounds(self) -> tuple[float, float]:
        """Return numeric bounds, requiring positivity for logarithmic scaling."""
        if self.bounds is None:
            raise ValueError(f"{self.name}: bounds are required")
        low, high = self.bounds
        if self.log_scale and low <= 0:
            raise ValueError(f"{self.name}: log-scaled bounds must be positive")
        return low, high

    def _int_bounds(self) -> tuple[int, int]:
        """Return this parameter's scalar bounds as integers."""
        low, high = self._float_bounds()
        return int(low), int(high)

    def _tuple_int_bounds(self, index: int) -> tuple[int, int]:
        """Return the scalar or indexed bounds for one integer-tuple component."""
        if self.bounds is None:
            raise ValueError(f"{self.name}: bounds are required")
        low, high = self.bounds
        if isinstance(low, (list, tuple)):
            return int(low[index]), int(high[index])
        return int(low), int(high)


@dataclass(frozen=True)
class SearchSpace:
    """Complete optimization contract for one fixed openQCD geometry.

    ``fixed_context`` contains quantities that must not change inside one GP
    campaign, such as local lattice dimensions and MPI process grid. The
    optional ``global.h`` override lets the same JSON search-space template be
    reused for a different compiled geometry while preserving the same tunable
    parameter definitions.
    """

    fixed_context: dict[str, Any]
    fixed_parameters: dict[str, ParameterValue]
    parameters: tuple[ParameterSpec, ...]
    derived_features: tuple[DerivedFeatureSpec, ...]
    constraints: tuple[dict[str, Any], ...]
    acquisition_prior: dict[str, Any]
    objective: dict[str, Any]

    @classmethod
    def from_file(
        cls, path: str | Path, global_h_path: str | Path | None = None
    ) -> "SearchSpace":
        """Load a search-space record and optionally infer fixed context from global.h."""
        fixed_context_override = None
        if global_h_path is not None:
            fixed_context_override = fixed_context_from_global_h(global_h_path)
        return cls.from_record(
            json.loads(Path(path).read_text(encoding="utf-8")),
            fixed_context_override=fixed_context_override,
        )

    @classmethod
    def from_record(
        cls,
        record: dict[str, Any],
        fixed_context_override: dict[str, Any] | None = None,
    ) -> "SearchSpace":
        """Construct a search space from a decoded record and fixed-context override."""
        fixed_context = dict(record.get("fixed_context", {}))
        if fixed_context_override:
            fixed_context.update(fixed_context_override)
        local_lattice = fixed_context.get("local_lattice")
        return cls(
            fixed_context=fixed_context,
            fixed_parameters=dict(record.get("fixed_parameters", {})),
            parameters=tuple(
                ParameterSpec.from_record(item, local_lattice)
                for item in record["parameters"]
            ),
            derived_features=tuple(
                DerivedFeatureSpec.from_record(item)
                for item in record.get("derived_features", [])
            ),
            constraints=tuple(record.get("constraints", [])),
            acquisition_prior=dict(record.get("acquisition_prior", {})),
            objective=dict(record.get("objective", {})),
        )

    @property
    def tunable_names(self) -> list[str]:
        """Return parameter names rendered and optimized for this campaign."""
        return [spec.name for spec in self.parameters]

    @property
    def derived_feature_names(self) -> list[str]:
        """Return GP-only derived feature names in encoding order."""
        return [spec.name for spec in self.derived_features]

    def baseline(self) -> dict[str, ParameterValue]:
        """Return the complete configured baseline, or raise if it is incomplete."""
        values = {}
        for spec in self.parameters:
            if spec.baseline is not None:
                values[spec.name] = spec.baseline
        if len(values) != len(self.parameters):
            missing = sorted(set(self.tunable_names) - set(values))
            raise ValueError(f"missing baseline values for {missing}")
        return values

    def sample(
        self, rng: np.random.Generator, max_attempts: int = 10000
    ) -> dict[str, ParameterValue]:
        """Sample one candidate satisfying all hard search-space constraints."""
        for _ in range(max_attempts):
            candidate = {spec.name: spec.sample(rng) for spec in self.parameters}
            if self.is_valid(candidate):
                return candidate
        raise RuntimeError(
            "could not sample a valid candidate from the configured search space"
        )

    def sample_many(
        self, rng: np.random.Generator, count: int
    ) -> list[dict[str, ParameterValue]]:
        """Return up to count distinct valid random candidates."""
        seen: set[str] = set()
        candidates: list[dict[str, ParameterValue]] = []
        attempts = 0
        while len(candidates) < count and attempts < count * 100:
            attempts += 1
            candidate = self.sample(rng)
            key = canonical_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(candidate)
        return candidates

    def encode(self, candidate: dict[str, ParameterValue]) -> np.ndarray:
        """Return tunable and derived features as the ordered GP input vector."""
        np = _numpy()
        values: list[float] = []
        for spec in self.parameters:
            if spec.name not in candidate:
                raise ValueError(f"candidate is missing {spec.name}")
            values.extend(spec.encode(candidate[spec.name]))
        for derived_spec in self.derived_features:
            values.extend(derived_spec.encode(candidate))
        return np.asarray(values, dtype=float)

    def is_valid(self, candidate: dict[str, ParameterValue]) -> bool:
        """Return whether candidate satisfies every configured hard constraint."""
        for constraint in self.constraints:
            if not _check_constraint(constraint, candidate, self.fixed_context):
                return False
        return True

    def diagnostics(self, candidate: dict[str, ParameterValue]) -> dict[str, Any]:
        """Return constraint and memory diagnostics for display and guards."""

        diagnostics: dict[str, Any] = {
            "valid": False,
            "prior_penalty": self.acquisition_penalty(candidate),
        }
        errors = []
        try:
            diagnostics["valid"] = self.is_valid(candidate)
        except ValueError as err:
            errors.append(str(err))

        for constraint in self.constraints:
            kind = constraint.get("kind")
            try:
                if kind == "openqcd_dflsapgcr_gpu_memory_gib_le":
                    estimate = _estimate_openqcd_dflsapgcr_gpu_memory_gib(
                        constraint, candidate, self.fixed_context
                    )
                    limit = float(constraint["max_gib"])
                    diagnostics["full_lattice_gpu_memory_gib_estimate"] = estimate
                    diagnostics["full_lattice_gpu_memory_limit_gib"] = limit
                    diagnostics["full_lattice_gpu_memory_fraction"] = (
                        estimate / limit if limit > 0 else None
                    )
                elif kind == "openqcd_little_operator_entries_le":
                    diagnostics.update(
                        _openqcd_little_operator_diagnostics(
                            constraint, candidate, self.fixed_context
                        )
                    )
            except ValueError as err:
                errors.append(str(err))

        full_memory = diagnostics.get("full_lattice_gpu_memory_gib_estimate")
        little_memory = diagnostics.get("little_operator_gpu_memory_gib_estimate")
        if isinstance(full_memory, (int, float)) and isinstance(
            little_memory, (int, float)
        ):
            diagnostics["tracked_gpu_memory_gib_estimate"] = full_memory + little_memory
            full_limit = diagnostics.get("full_lattice_gpu_memory_limit_gib")
            little_limit = diagnostics.get("little_operator_gpu_memory_limit_gib")
            if isinstance(full_limit, (int, float)) and isinstance(
                little_limit, (int, float)
            ):
                tracked_limit = full_limit + little_limit
                diagnostics["tracked_gpu_memory_limit_gib"] = tracked_limit
                diagnostics["tracked_gpu_memory_fraction"] = (
                    diagnostics["tracked_gpu_memory_gib_estimate"] / tracked_limit
                    if tracked_limit > 0
                    else None
                )

        if errors:
            diagnostics["errors"] = errors
        return diagnostics

    def acquisition_penalty(self, candidate: dict[str, ParameterValue]) -> float:
        """Softly discourage choices that are expected to be progressively costly."""

        penalty = 0.0
        for rule in self.acquisition_prior.get("block_volume_penalties", []):
            parameter = rule["parameter"]
            value = candidate.get(parameter)
            if not isinstance(value, list):
                continue
            volume = float(math.prod(float(item) for item in value))
            reference = float(rule["reference_volume"])
            maximum = float(rule["max_volume"])
            if volume <= reference:
                continue
            denominator = max(math.log(maximum / reference), 1e-12)
            normalized = max(0.0, math.log(volume / reference) / denominator)
            weight = float(rule.get("weight", 0.0))
            power = float(rule.get("power", 1.0))
            penalty += weight * normalized**power
        return penalty


def canonical_key(candidate: dict[str, ParameterValue]) -> str:
    """Return a stable JSON key for candidate de-duplication."""
    return json.dumps(candidate, sort_keys=True, separators=(",", ":"))


def _check_constraint(
    constraint: dict[str, Any],
    candidate: dict[str, ParameterValue],
    fixed_context: dict[str, Any] | None = None,
) -> bool:
    """Evaluate one scalar, tuple, or openQCD resource constraint."""
    kind = constraint.get("kind")
    if kind == "le":
        left = candidate.get(constraint["left"])
        right = candidate.get(constraint["right"])
        if left is None or right is None:
            return True
        if isinstance(left, list) or isinstance(right, list):
            raise ValueError(f"le constraint only supports scalar values: {constraint}")
        return float(left) <= float(right)
    if kind == "lt":
        left = candidate.get(constraint["left"])
        right = candidate.get(constraint["right"])
        if left is None or right is None:
            return True
        if isinstance(left, list) or isinstance(right, list):
            raise ValueError(f"lt constraint only supports scalar values: {constraint}")
        return float(left) < float(right)
    if kind == "tuple_product_le":
        value = candidate.get(constraint["parameter"])
        if value is None:
            return True
        if not isinstance(value, list):
            raise ValueError(
                f"tuple_product_le constraint requires a tuple parameter: {constraint}"
            )
        return math.prod(float(item) for item in value) <= float(constraint["max"])
    if kind == "scalar_tuple_product_le":
        scalar = candidate.get(constraint["scalar"])
        tuple_value = candidate.get(constraint["tuple"])
        if scalar is None or tuple_value is None:
            return True
        if isinstance(scalar, list) or not isinstance(tuple_value, list):
            raise ValueError(
                f"scalar_tuple_product_le constraint requires scalar and tuple parameters: {constraint}"
            )
        tuple_product = math.prod(float(item) for item in tuple_value)
        return float(scalar) * tuple_product <= float(constraint["max"])
    if kind == "openqcd_dflsapgcr_gpu_memory_gib_le":
        return _check_openqcd_dflsapgcr_gpu_memory_constraint(
            constraint, candidate, fixed_context or {}
        )
    if kind == "openqcd_little_operator_entries_le":
        return _check_openqcd_little_operator_entries_constraint(
            constraint, candidate, fixed_context or {}
        )
    raise ValueError(f"unsupported constraint kind {kind!r}")


def _check_openqcd_dflsapgcr_gpu_memory_constraint(
    constraint: dict[str, Any],
    candidate: dict[str, ParameterValue],
    fixed_context: dict[str, Any],
) -> bool:
    """Return whether the estimated GPU field/workspace memory fits max_gib."""
    max_gib = float(constraint["max_gib"])
    return (
        _estimate_openqcd_dflsapgcr_gpu_memory_gib(constraint, candidate, fixed_context)
        <= max_gib
    )


def _estimate_openqcd_dflsapgcr_gpu_memory_gib(
    constraint: dict[str, Any],
    candidate: dict[str, ParameterValue],
    fixed_context: dict[str, Any],
) -> float:
    """Estimate dflsapgcr GPU field and workspace storage in GiB."""
    local_lattice = constraint.get("local_lattice", fixed_context.get("local_lattice"))
    if local_lattice is None:
        raise ValueError(
            "openqcd_dflsapgcr_gpu_memory_gib_le requires local_lattice in fixed_context or constraint"
        )
    volume = math.prod(int(value) for value in local_lattice)
    single_spinor_bytes = volume * float(
        constraint.get("single_spinor_bytes_per_site", 96.0)
    )

    ns = _scalar(candidate, "deflation_subspace.Ns")
    gcr_nkv = _scalar(candidate, "gcr.nkv")
    sap_bs = _tuple(candidate, "sap.bs")
    sap_isolv = int(_scalar(candidate, "sap.isolv"))

    sap_volume = math.prod(sap_bs)
    sap_tmp = 1
    if sap_volume > 256 and (sap_isolv == 0 or sap_volume > 512):
        sap_tmp = 2

    margin = float(constraint.get("workspace_margin_fields", 1.0))
    if bool(constraint.get("wsd_uses_ws_gpu", False)):
        persistent_wsd = 2.0 * float(constraint.get("persistent_wsd_fields", 3.0))
        if bool(constraint.get("double_aw", fixed_context.get("double_aw", False))):
            awblk_tmp = 4.0
        else:
            awblk_tmp = 2.0
        peak_modes = persistent_wsd + ns + max(3.0 + sap_tmp, awblk_tmp)
        peak_solver = persistent_wsd + 2.0 + 2.0 + (2.0 * gcr_nkv + 1.0) + 3.0 + sap_tmp
        workspace_fields = max(peak_modes, peak_solver) + margin
    else:
        workspace_fields = (
            ns
            + max(2.0 * gcr_nkv, ns)
            + float(constraint.get("separate_pool_margin_fields", 5.0))
        )

    major_fields = workspace_fields
    if bool(constraint.get("include_dfl_mode_spinors", True)):
        major_fields += ns
    if bool(constraint.get("include_ftensor", True)):
        major_fields += 4.5

    extra_gib = float(constraint.get("extra_gib", 0.0))
    return major_fields * single_spinor_bytes / (1024.0**3) + extra_gib


def _check_openqcd_little_operator_entries_constraint(
    constraint: dict[str, Any],
    candidate: dict[str, ParameterValue],
    fixed_context: dict[str, Any],
) -> bool:
    """Return whether the estimated little-operator entry count fits its limit."""
    return _openqcd_little_operator_diagnostics(constraint, candidate, fixed_context)[
        "little_operator_entries"
    ] <= float(constraint["max"])


def _openqcd_little_operator_diagnostics(
    constraint: dict[str, Any],
    candidate: dict[str, ParameterValue],
    fixed_context: dict[str, Any],
) -> dict[str, Any]:
    """Return little-operator size and storage diagnostics for a candidate."""
    local_lattice = constraint.get("local_lattice", fixed_context.get("local_lattice"))
    if local_lattice is None:
        raise ValueError(
            "openqcd_little_operator_entries_le requires local_lattice in fixed_context or constraint"
        )
    volume = math.prod(int(value) for value in local_lattice)
    ns = _scalar(candidate, constraint.get("scalar", "deflation_subspace.Ns"))
    dfl_bs = _tuple(candidate, constraint.get("tuple", "deflation_subspace.bs"))
    dfl_block_volume = math.prod(dfl_bs)
    dfl_volume = volume / dfl_block_volume
    entries = dfl_volume * ns * ns
    limit = float(constraint["max"])
    bytes_per_entry = float(constraint.get("estimated_bytes_per_entry", 512.0))
    return {
        "dfl_block_volume": dfl_block_volume,
        "dfl_volume": dfl_volume,
        "little_operator_entries": entries,
        "little_operator_entries_limit": limit,
        "little_operator_entries_fraction": entries / limit if limit > 0 else None,
        "little_operator_estimated_bytes_per_entry": bytes_per_entry,
        "little_operator_gpu_memory_gib_estimate": entries
        * bytes_per_entry
        / (1024.0**3),
        "little_operator_gpu_memory_limit_gib": limit * bytes_per_entry / (1024.0**3),
    }


def _scalar(candidate: dict[str, ParameterValue], name: str) -> float:
    """Return a required scalar candidate value as float."""
    value = candidate.get(name)
    if value is None:
        raise ValueError(f"memory constraint requires {name}")
    if isinstance(value, list):
        raise ValueError(f"memory constraint expected scalar {name}, got tuple")
    return float(value)


def _tuple(candidate: dict[str, ParameterValue], name: str) -> list[float]:
    """Return a required tuple candidate value as floats."""
    value = candidate.get(name)
    if value is None:
        raise ValueError(f"memory constraint requires {name}")
    if not isinstance(value, list):
        raise ValueError(f"memory constraint expected tuple {name}, got scalar")
    return [float(item) for item in value]


def _scale(value: float, low: float, high: float, log_scale: bool) -> float:
    """Normalize value to its linear or logarithmic interval."""
    if log_scale:
        value = math.log(value)
        low = math.log(low)
        high = math.log(high)
    if high == low:
        return 0.0
    return (value - low) / (high - low)


def _numpy():
    """Import NumPy lazily to keep lightweight commands dependency-light."""
    import numpy as np

    return np


def _normalize_choice(value: Any) -> Any:
    """Normalize tuple choices to their JSON-compatible list representation."""
    if isinstance(value, tuple):
        return list(value)
    return value


def _copy_choice(value: Any) -> Any:
    """Copy a list choice before returning it to a sampled candidate."""
    if isinstance(value, list):
        return list(value)
    return value


def _choice_key(value: Any) -> str:
    """Return a stable JSON key for categorical-choice comparison."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
