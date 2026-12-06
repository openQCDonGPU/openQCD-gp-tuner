"""Render tunable openQCD input sections and global.h from a candidate."""

from __future__ import annotations

import re
from typing import Any

from .global_h import fixed_context_from_global_h_text
from .space import SearchSpace

SECTION_ORDER = [
    (
        "SAP",
        [
            ("sap.bs", "bs"),
            ("sap.isolv", "isolv"),
            ("sap.nmr", "nmr"),
            ("sap.ncy", "ncy"),
        ],
    ),
    (
        "Deflation subspace",
        [
            ("deflation_subspace.bs", "bs"),
            ("deflation_subspace.Ns", "Ns"),
        ],
    ),
    (
        "Deflation subspace generation",
        [
            ("deflation_subspace_generation.kappa", "kappa"),
            ("deflation_subspace_generation.mu", "mu"),
            ("deflation_subspace_generation.ninv", "ninv"),
            ("deflation_subspace_generation.nmr", "nmr"),
            ("deflation_subspace_generation.ncy", "ncy"),
        ],
    ),
    (
        "Deflation projection",
        [
            ("deflation_projection.nkv", "nkv"),
            ("deflation_projection.nmx", "nmx"),
            ("deflation_projection.res", "res"),
            ("deflation_projection.nmx_gcr", "nmx_gcr"),
            ("deflation_projection.res_gcr", "res_gcr"),
        ],
    ),
    (
        "GCR",
        [
            ("gcr.mu", "mu"),
            ("gcr.eoflg", "eoflg"),
            ("gcr.nkv", "nkv"),
            ("gcr.nmx", "nmx"),
            ("gcr.istop", "istop"),
            ("gcr.res", "res"),
        ],
    ),
]


SECTION_KEY_MAP = {
    section: {label: parameter for parameter, label in entries}
    for section, entries in SECTION_ORDER
}


def render_input_sections(
    space: SearchSpace, candidate_parameters: dict[str, Any]
) -> str:
    """Render the tunable input-file sections for one candidate."""
    values = dict(space.fixed_parameters)
    values.update(candidate_parameters)
    lines: list[str] = []
    for section, entries in SECTION_ORDER:
        rendered_entries = [(key, label) for key, label in entries if key in values]
        if not rendered_entries:
            continue
        lines.append(f"[{section}]")
        for key, label in rendered_entries:
            lines.append(f"{label:<12} {_format_value(values[key])}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_full_input(
    template_text: str, space: SearchSpace, candidate_parameters: dict[str, Any]
) -> str:
    """Render a complete openQCD input file by replacing known tunable fields."""

    values = dict(space.fixed_parameters)
    values.update(candidate_parameters)
    current_section: str | None = None
    rendered_lines: list[str] = []
    applied: set[str] = set()

    for line in template_text.splitlines():
        section = _parse_section_header(line)
        if section is not None:
            current_section = section
            rendered_lines.append(line)
            continue

        key = _parse_key(line)
        if current_section and key:
            parameter_name = SECTION_KEY_MAP.get(current_section, {}).get(key)
            if parameter_name in values:
                rendered_lines.append(_format_assignment(key, values[parameter_name]))
                applied.add(parameter_name)
                continue

        rendered_lines.append(line)

    missing = [
        parameter_name
        for parameter_name in values
        if parameter_name in _renderable_parameter_names()
        and parameter_name not in applied
    ]
    if missing:
        rendered_lines.extend(["", "# Added by openqcd-gp-tuner"])
        rendered_lines.extend(
            render_input_sections(space, {name: values[name] for name in missing})
            .rstrip()
            .splitlines()
        )

    return "\n".join(rendered_lines).rstrip() + "\n"


def render_global_h(
    template_text: str, space: SearchSpace, candidate_parameters: dict[str, Any]
) -> str:
    """Render ``global.h`` while preserving fixed geometry from the template.

    The process grid and lattice dimensions are fixed for a campaign and can
    be inferred from the supplied template. Candidate-dependent macros
    (``SAPBS*``, ``DFLBS*``, and ``Ns_GPU``) still come from the proposed
    parameter point.
    """

    replacements = _global_h_replacements(space, candidate_parameters, template_text)
    rendered_lines = []
    applied: set[str] = set()
    for line in template_text.splitlines():
        name = _parse_define_name(line)
        if name in replacements:
            rendered_lines.append(_format_define(line, name, replacements[name]))
            applied.add(name)
        else:
            rendered_lines.append(line)

    missing = sorted(set(replacements) - applied)
    if missing:
        raise ValueError(
            f"global.h template is missing required #define entries: {', '.join(missing)}"
        )
    return "\n".join(rendered_lines).rstrip() + "\n"


def _renderable_parameter_names() -> set[str]:
    """Return parameter names that map to rendered input-file keys."""
    return {
        parameter
        for entries in SECTION_KEY_MAP.values()
        for parameter in entries.values()
    }


def _parse_section_header(line: str) -> str | None:
    """Return the section name from one bracketed input-file header."""
    match = re.fullmatch(r"\s*\[([^\]]+)\]\s*", line)
    if not match:
        return None
    return match.group(1)


def _parse_key(line: str) -> str | None:
    """Return the first key token of a non-comment input-file line."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    return stripped.split(maxsplit=1)[0]


def _parse_define_name(line: str) -> str | None:
    """Return the macro name from one #define line."""
    match = re.match(r"\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\b", line)
    if not match:
        return None
    return match.group(1)


def _format_assignment(key: str, value: Any) -> str:
    """Format one aligned openQCD input-file assignment."""
    return f"{key:<12} {_format_value(value)}"


def _format_define(line: str, name: str, value: Any) -> str:
    """Replace a #define value while retaining the original prefix spacing."""
    match = re.match(r"^(\s*#\s*define\s+)([A-Za-z_][A-Za-z0-9_]*)(\s+).*$", line)
    if not match:
        return f"#define {name} {_format_define_value(value)}"
    return f"{match.group(1)}{name}{match.group(3)}{_format_define_value(value)}"


def _format_value(value: Any) -> str:
    """Format a scalar or list for an openQCD input-file value."""
    if isinstance(value, list):
        return " ".join(_format_scalar(item) for item in value)
    return _format_scalar(value)


def _format_define_value(value: Any) -> str:
    """Format a macro value, avoiding a trailing .0 for integral floats."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return _format_scalar(value)


def _format_scalar(value: Any) -> str:
    """Format one scalar with the tuner's compact floating-point precision."""
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


def _global_h_replacements(
    space: SearchSpace,
    candidate_parameters: dict[str, Any],
    template_text: str,
) -> dict[str, Any]:
    """Build global.h macro replacements from fixed context and candidate values."""
    context = dict(space.fixed_context)
    try:
        context.update(fixed_context_from_global_h_text(template_text))
    except ValueError:
        pass
    values = dict(space.fixed_parameters)
    values.update(candidate_parameters)
    replacements: dict[str, Any] = {}
    _add_tuple_replacements(
        replacements, "NPROC", _context_tuple(context, "mpi_process_grid")
    )
    _add_tuple_replacements(
        replacements,
        "NPROC",
        _context_tuple(context, "process_block_size"),
        suffix="_BLK",
    )
    _add_tuple_replacements(replacements, "L", _context_tuple(context, "local_lattice"))
    _add_tuple_replacements(
        replacements,
        "L",
        _context_tuple(context, "thread_local_lattice"),
        suffix="_TRD",
    )
    _add_tuple_replacements(replacements, "SAPBS", _parameter_tuple(values, "sap.bs"))
    _add_tuple_replacements(
        replacements, "DFLBS", _parameter_tuple(values, "deflation_subspace.bs")
    )
    replacements["Ns_GPU"] = _parameter_int(values, "deflation_subspace.Ns")
    return replacements


def _add_tuple_replacements(
    replacements: dict[str, Any],
    prefix: str,
    values: list[int],
    suffix: str = "",
) -> None:
    """Add four indexed macro replacements for values sharing a prefix."""
    for index, value in enumerate(values):
        replacements[f"{prefix}{index}{suffix}"] = value


def _context_tuple(context: dict[str, Any], name: str) -> list[int]:
    """Return one validated four-component fixed-context value."""
    value = context.get(name)
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(
            f"fixed_context.{name} must be a four-component list to render global.h"
        )
    return [_as_int(item, f"fixed_context.{name}") for item in value]


def _parameter_tuple(values: dict[str, Any], name: str) -> list[int]:
    """Return one validated four-component candidate parameter value."""
    value = values.get(name)
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{name} must be a four-component list to render global.h")
    return [_as_int(item, name) for item in value]


def _parameter_int(values: dict[str, Any], name: str) -> int:
    """Return one required candidate parameter as an integer."""
    if name not in values:
        raise ValueError(f"{name} is required to render global.h")
    return _as_int(values[name], name)


def _as_int(value: Any, name: str) -> int:
    """Convert an integral numeric value, rejecting booleans and fractions."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError(f"{name} must contain integer values, got {value!r}")
