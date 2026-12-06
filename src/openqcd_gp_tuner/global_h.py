"""Extract fixed lattice and process geometry from openQCD global.h files."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

_DEFINE_RE = re.compile(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*?))?\s*$")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.floordiv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitAnd: operator.and_,
    ast.BitXor: operator.xor,
}

_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[int], int]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
}


def fixed_context_from_global_h(path: str | Path) -> dict[str, Any]:
    """Infer the tuner fixed-size context from an openQCD ``global.h`` file."""

    return fixed_context_from_global_h_text(
        Path(path).read_text(encoding="utf-8", errors="replace")
    )


def fixed_context_from_global_h_text(text: str) -> dict[str, Any]:
    """Infer lattice and process geometry from integer ``#define`` macros.

    The tuner only needs the fixed geometry: process grid, process block size,
    local lattice, thread-local lattice, global lattice, and OpenMP thread
    count. Candidate-dependent macros such as ``SAPBS*``, ``DFLBS*``, and
    ``Ns_GPU`` are deliberately left as tunable parameters.
    """

    defines = parse_global_h_defines(text)
    process_grid = _macro_tuple(defines, "NPROC")
    process_block_size = _macro_tuple(
        defines, "NPROC", suffix="_BLK", default=[1, 1, 1, 1]
    )
    local_lattice = _macro_tuple(defines, "L")
    thread_local_lattice = _macro_tuple(
        defines, "L", suffix="_TRD", default=local_lattice
    )
    global_lattice = [
        local * nproc for local, nproc in zip(local_lattice, process_grid, strict=True)
    ]

    openmp_threads = _optional_macro_int(defines, "NTHREAD")
    if openmp_threads is None:
        local_volume = math.prod(local_lattice)
        thread_volume = math.prod(thread_local_lattice)
        openmp_threads = local_volume // thread_volume if thread_volume else None

    context: dict[str, Any] = {
        "global_lattice": global_lattice,
        "local_lattice": local_lattice,
        "thread_local_lattice": thread_local_lattice,
        "mpi_process_grid": process_grid,
        "process_block_size": process_block_size,
    }
    if openmp_threads is not None:
        context["openmp_threads"] = int(openmp_threads)
    return context


def parse_global_h_defines(text: str) -> dict[str, int]:
    """Return integer-valued object-like ``#define`` macros from ``global.h``."""

    raw_defines = _raw_defines(text)
    resolved: dict[str, int] = {}
    for name in raw_defines:
        try:
            resolved[name] = _evaluate_define(name, raw_defines, resolved, [])
        except ValueError:
            continue
    return resolved


def _raw_defines(text: str) -> dict[str, str]:
    """Return object-like macro expressions after removing comments."""
    stripped = _BLOCK_COMMENT_RE.sub("", text)
    defines: dict[str, str] = {}
    for raw_line in stripped.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        match = _DEFINE_RE.match(line)
        if not match:
            continue
        name, value = match.groups()
        if value is None or value.startswith("(") and name in value:
            continue
        defines[name] = value.strip()
    return defines


def _macro_tuple(
    defines: dict[str, int],
    prefix: str,
    suffix: str = "",
    default: list[int] | None = None,
) -> list[int]:
    """Return four integer macros sharing prefix and suffix, or the default."""
    values = []
    for index in range(4):
        name = f"{prefix}{index}{suffix}"
        value = defines.get(name)
        if value is None:
            if default is not None:
                return list(default)
            raise ValueError(f"global.h is missing integer macro {name}")
        values.append(int(value))
    return values


def _optional_macro_int(defines: dict[str, int], name: str) -> int | None:
    """Return one resolved macro as an integer when it is defined."""
    value = defines.get(name)
    return int(value) if value is not None else None


def _evaluate_define(
    name: str,
    raw_defines: dict[str, str],
    resolved: dict[str, int],
    stack: list[str],
) -> int:
    """Resolve one named macro expression while detecting dependency cycles."""
    if name in resolved:
        return resolved[name]
    if name in stack:
        cycle = " -> ".join([*stack, name])
        raise ValueError(f"cyclic global.h macro definition: {cycle}")
    expression = raw_defines.get(name)
    if not expression:
        raise ValueError(f"global.h macro {name} has no integer expression")
    value = _evaluate_expression(expression, raw_defines, resolved, [*stack, name])
    resolved[name] = value
    return value


def _evaluate_expression(
    expression: str,
    raw_defines: dict[str, str],
    resolved: dict[str, int],
    stack: list[str],
) -> int:
    """Parse and evaluate one restricted integer macro expression."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as err:
        raise ValueError(
            f"unsupported global.h macro expression {expression!r}"
        ) from err
    return _evaluate_node(tree.body, raw_defines, resolved, stack)


def _evaluate_node(
    node: ast.AST,
    raw_defines: dict[str, str],
    resolved: dict[str, int],
    stack: list[str],
) -> int:
    """Evaluate an allowed integer-expression AST node recursively."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if isinstance(node, ast.Name):
        return _evaluate_define(node.id, raw_defines, resolved, stack)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return int(
            _UNARY_OPERATORS[type(node.op)](
                _evaluate_node(node.operand, raw_defines, resolved, stack)
            )
        )
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left, raw_defines, resolved, stack)
        right = _evaluate_node(node.right, raw_defines, resolved, stack)
        if isinstance(node.op, (ast.Div, ast.FloorDiv)) and right == 0:
            raise ValueError("division by zero in global.h macro expression")
        return int(_BINARY_OPERATORS[type(node.op)](left, right))
    raise ValueError(f"unsupported global.h macro expression node {ast.dump(node)}")
