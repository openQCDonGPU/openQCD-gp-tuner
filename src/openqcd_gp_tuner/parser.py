"""Parse openQCD solver logs into observations used by the GP tuner."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .model import Observation, default_run_id

SECTION_PREFIXES = {
    "SAP parameters": "sap",
    "Deflation subspace": "deflation_subspace",
    "Deflation projection": "deflation_projection",
    "Deflation subspace generation": "deflation_subspace_generation",
    "GCR parameters": "gcr",
}

SECTION_HEADERS = tuple(SECTION_PREFIXES)

INPUT_SECTION_PREFIXES = {
    "SAP": "sap",
    "Deflation subspace": "deflation_subspace",
    "Deflation projection": "deflation_projection",
    "Deflation subspace generation": "deflation_subspace_generation",
    "GCR": "gcr",
}


def parse_openqcd_log(
    path: str | Path, mpi_err_path: str | Path | None = None
) -> Observation:
    """Read one solver log and optional MPI-error log into an observation."""
    log_path = Path(path)
    mpi_err_text = None
    if mpi_err_path is not None:
        mpi_err_text = Path(mpi_err_path).read_text(encoding="utf-8", errors="replace")
    return parse_openqcd_text(
        log_path.read_text(encoding="utf-8", errors="replace"),
        log_path,
        mpi_err_text=mpi_err_text,
        mpi_err_source=mpi_err_path,
    )


def parse_openqcd_text(
    text: str,
    source: str | Path = "<memory>",
    mpi_err_text: str | None = None,
    mpi_err_source: str | Path | None = None,
) -> Observation:
    """Parse solver text, parameters, context, metrics, and MPI errors."""
    parameters: dict[str, Any] = {}
    metrics: dict[str, Any] = {"ifail_values": []}
    context: dict[str, Any] = {}

    current_section: str | None = None
    current_input_section: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            current_section = None
            current_input_section = None
            continue

        _parse_context_line(line, context)
        _parse_metric_line(line, metrics)

        input_section_name = _input_section_name(line)
        if input_section_name is not None:
            current_input_section = input_section_name
            current_section = INPUT_SECTION_PREFIXES.get(input_section_name)
            continue

        section_name = _section_name(line)
        if section_name is not None:
            current_section = SECTION_PREFIXES[section_name]
            current_input_section = None
            continue

        if current_input_section == "Lattice parameters":
            _parse_input_context_line(line, context)

        if current_section and (assignment := _parse_assignment(line)) is not None:
            key, value = assignment
            parameters[f"{current_section}.{key}"] = _parse_value(value)

    if "solve_time_sec" not in metrics and "average_time_sec" in metrics:
        metrics["solve_time_sec"] = metrics["average_time_sec"]

    if mpi_err_text is not None:
        _parse_mpi_error_text(mpi_err_text, metrics, mpi_err_source)

    path = Path(source)
    return Observation(
        source_file=str(source),
        run_id=default_run_id(path) if str(source) != "<memory>" else None,
        parameters=parameters,
        metrics=metrics,
        context=context,
    )


def _section_name(line: str) -> str | None:
    """Return a recognized solver-output parameter section name."""
    without_colon = line.rstrip(":")
    if without_colon in SECTION_HEADERS:
        return without_colon
    return None


def _input_section_name(line: str) -> str | None:
    """Return the name of a bracketed input-file section."""
    match = re.fullmatch(r"\[([^\]]+)\]", line)
    if not match:
        return None
    return match.group(1).strip()


def _parse_context_line(line: str, context: dict[str, Any]) -> None:
    """Extract build, lattice, MPI, device, and fixed-parameter context."""
    if match := re.search(r"build git commit\s*:\s*(\S+)", line):
        context["build_git_commit"] = match.group(1)
    if match := re.search(r"build git describe\s*:\s*(\S+)", line):
        context["build_git_describe"] = match.group(1)

    if match := re.search(
        r"^(\d+x\d+x\d+x\d+) lattice, "
        r"(\d+x\d+x\d+x\d+) local lattice, "
        r"(\d+x\d+x\d+x\d+) thread-local lattice$",
        line,
    ):
        context["global_lattice"] = _parse_lattice(match.group(1))
        context["local_lattice"] = _parse_lattice(match.group(2))
        context["thread_local_lattice"] = _parse_lattice(match.group(3))

    if match := re.search(
        r"^(\d+x\d+x\d+x\d+) MPI process grid, (\d+x\d+x\d+x\d+) process block size$",
        line,
    ):
        context["mpi_process_grid"] = _parse_lattice(match.group(1))
        context["process_block_size"] = _parse_lattice(match.group(2))

    if match := re.search(r"^(\d+) OpenMP thread", line):
        context["openmp_threads"] = int(match.group(1))

    if match := re.search(r"kappa\[0\]\s*=\s*([0-9.eE+-]+)", line):
        context["kappa0"] = float(match.group(1))
    if match := re.search(r"isw\s*=\s*(\d+),\s*csw\s*=\s*([0-9.eE+-]+)", line):
        context["isw"] = int(match.group(1))
        context["csw"] = float(match.group(2))

    if "CUDA-aware support" in line:
        context["cuda_aware_mpi"] = "has CUDA-aware support" in line
    if line.startswith("Using NONBLOCKINGCOMMS"):
        context["nonblocking_comms"] = True
    if line.startswith("Device:"):
        context["device"] = line.removeprefix("Device:").strip()


def _parse_input_context_line(line: str, context: dict[str, Any]) -> None:
    """Extract selected lattice values from a rendered input-file section."""
    assignment = _parse_assignment(line)
    if assignment is None:
        return
    key, value_text = assignment
    value = _parse_value(value_text)
    if key == "kappa" and isinstance(value, (int, float)):
        context["kappa0"] = float(value)
    elif key == "isw" and isinstance(value, int):
        context["isw"] = value
    elif key == "csw" and isinstance(value, (int, float)):
        context["csw"] = float(value)


def _parse_metric_line(line: str, metrics: dict[str, Any]) -> None:
    """Extract solver, timing, residual, CUDA, and Slurm metrics from one line."""
    lower_line = line.lower()
    if "cudacheck:" in lower_line or "program aborted" in lower_line:
        metrics.setdefault("runtime_error", line)
        metrics["solver_failed"] = 1
        if "out of memory" in lower_line:
            metrics["oom_error"] = True

    if match := re.search(r"cudaCheck:\s*(.*?)\s+(\S+\.cu)\s+(\d+)", line):
        metrics["cuda_error_message"] = match.group(1).strip()
        metrics["cuda_error_file"] = match.group(2)
        metrics["cuda_error_line"] = int(match.group(3))
        metrics["cuda_error_count"] = int(metrics.get("cuda_error_count", 0)) + 1
        metrics["memory_failure_family"] = _classify_cuda_error_file(match.group(2))

    if line.startswith("srun: error:"):
        metrics.setdefault("srun_error_lines", []).append(line)
        metrics["solver_failed"] = 1
        metrics.setdefault("runtime_error", line)
        if match := re.search(r"Exited with exit code\s+(\d+)", line):
            metrics["srun_exit_code"] = int(match.group(1))

    if match := re.search(r"ifail\s*=\s*(-?\d+)", line):
        metrics.setdefault("ifail_values", []).append(int(match.group(1)))

    if match := re.search(
        r"Subspace generation: ifail\s*=\s*(-?\d+),\s*status\s*=\s*([0-9, -]+)", line
    ):
        metrics["subspace_generation_ifail"] = int(match.group(1))
        metrics["subspace_generation_status"] = _parse_int_tuple(
            match.group(2).replace(",", " ")
        )

    if match := re.search(r"^ifail\s*=\s*(-?\d+),\s*status\s*=\s*([0-9, -]+)", line):
        metrics["solver_ifail"] = int(match.group(1))
        metrics["solver_status"] = _parse_int_tuple(match.group(2).replace(",", " "))

    if match := re.search(r"rho\s*=\s*([0-9.eE+-]+),\s*res\s*=\s*([0-9.eE+-]+)", line):
        metrics["rho"] = float(match.group(1))
        metrics["target_residual"] = float(match.group(2))

    if match := re.search(
        r"check\s*=\s*([0-9.eE+-]+),\s*check\s*=\s*([0-9.eE+-]+)", line
    ):
        metrics["check_primary"] = float(match.group(1))
        metrics["check_secondary"] = float(match.group(2))

    if match := re.search(r"^time\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", line):
        metrics["time_line_first"] = float(match.group(1))
        metrics["solve_time_sec"] = float(match.group(2))

    if match := re.search(r"Processed\s+(\d+)\s+configuration", line):
        metrics["processed_configurations"] = int(match.group(1))

    if match := re.search(r"Solver failed in\s+(\d+)\s+case", line):
        metrics["solver_failed"] = int(match.group(1))

    if match := re.search(r"Maximal relative residue\s*=\s*([0-9.eE+-]+)", line):
        metrics["max_relative_residue"] = float(match.group(1))

    if match := re.search(r"Average status\s*=\s*([0-9, -]+)", line):
        metrics["average_status"] = _parse_int_tuple(match.group(1).replace(",", " "))

    if match := re.search(r"Average time\s*=\s*([0-9.eE+-]+)\s+sec", line):
        metrics["average_time_sec"] = float(match.group(1))

    if match := re.search(
        r"=\s*([0-9.eE+-]+)\s+usec \(per point, thread and GCR iteration\)", line
    ):
        metrics["usec_per_point_thread_gcr_iteration"] = float(match.group(1))


def _parse_mpi_error_text(
    text: str, metrics: dict[str, Any], source: str | Path | None
) -> None:
    """Classify MPI-error lines and merge actionable failures into metrics."""
    if source is not None:
        metrics["mpi_err_file"] = str(source)

    ignored_mpich_lines = 0
    unclassified_lines = 0
    actionable_lines = []
    seen_actionable = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _is_ignorable_mpi_line(line):
            ignored_mpich_lines += 1
            continue
        if _is_actionable_mpi_error_line(line):
            _parse_metric_line(line, metrics)
            if line not in seen_actionable:
                seen_actionable.add(line)
                actionable_lines.append(line)
        else:
            unclassified_lines += 1

    metrics["mpi_err_ignored_mpich_lines"] = ignored_mpich_lines
    if unclassified_lines:
        metrics["mpi_err_unclassified_line_count"] = unclassified_lines
    if actionable_lines:
        metrics["mpi_err_actionable_lines"] = actionable_lines
        metrics["mpi_err_actionable_line_count"] = sum(
            1
            for line in text.splitlines()
            if _is_actionable_mpi_error_line(line.strip())
        )


def _is_ignorable_mpi_line(line: str) -> bool:
    """Return whether line is the known non-actionable MPICH cleanup message."""
    return bool(
        re.fullmatch(
            r"MPICH: freeing inactive persistent request \S+ on communicator \S+\.",
            line,
        )
    )


def _is_actionable_mpi_error_line(line: str) -> bool:
    """Return whether line signals a runtime failure relevant to an observation."""
    lower_line = line.lower()
    return (
        "cudacheck:" in lower_line
        or "out of memory" in lower_line
        or "program aborted" in lower_line
        or line.startswith("srun: error:")
        or "segmentation fault" in lower_line
        or "killed" in lower_line
    )


def _classify_cuda_error_file(path: str) -> str:
    """Map a CUDA error path to the affected tuner memory-failure family."""
    if "/little_gpu/" in path or path.startswith("../modules/little_gpu/"):
        return "little_operator"
    if "ftensor_gpu.cu" in path:
        return "field_tensor"
    if "wspace" in path:
        return "workspace"
    return "cuda"


def _parse_lattice(value: str) -> list[int]:
    """Convert a four-dimensional x-separated lattice string to integers."""
    return [int(part) for part in value.split("x")]


def _parse_value(value: str) -> Any:
    """Convert an input value to an integer, float, list, or retained string."""
    normalized = value.strip()
    parts = normalized.split()
    if len(parts) > 1:
        if all(_looks_int(part) for part in parts):
            return [int(part) for part in parts]
        return [float(part) for part in parts]
    if _looks_int(normalized):
        return int(normalized)
    try:
        return float(normalized)
    except ValueError:
        return normalized


def _parse_int_tuple(value: str) -> list[int]:
    """Return the whitespace-separated integers in a status field."""
    return [int(part) for part in value.split() if part.strip()]


def _looks_int(value: str) -> bool:
    """Return whether value is a signed decimal integer literal."""
    return bool(re.fullmatch(r"[+-]?\d+", value.strip()))


def _parse_assignment(line: str) -> tuple[str, str] | None:
    """Return one accepted key/value assignment, or None for unrelated text."""
    if "=" in line:
        key, value = [part.strip() for part in line.split("=", 1)]
        return key, value
    parts = line.split(maxsplit=1)
    if len(parts) != 2:
        return None
    key, value = parts
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", key):
        return None
    return key, value.strip()
