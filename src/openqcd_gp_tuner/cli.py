"""Provide command-line entry points for the openQCD GP tuning workflow."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from .model import Candidate, Observation
from .parser import parse_openqcd_log
from .render import render_full_input, render_global_h, render_input_sections
from .space import SearchSpace
from .store import (
    append_observations,
    load_observations,
    replace_observations,
    write_observations,
)


def main(argv: list[str] | None = None) -> None:
    """Parse and dispatch the parse, suggest, render, summary, and dashboard commands."""
    parser = argparse.ArgumentParser(
        prog="openqcd-gp-tuner",
        description="Parse openQCD GPU solver logs and propose GP-based hyperparameter candidates.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse_log = subparsers.add_parser(
        "parse-log", help="parse output logs into an observations JSONL database"
    )
    parse_log.add_argument("logs", nargs="+", type=Path)
    parse_log.add_argument(
        "--space", type=Path, required=True, help="search-space JSON"
    )
    parse_log.add_argument(
        "--global-h",
        type=Path,
        help="global.h file used to infer fixed lattice/process geometry",
    )
    parse_log.add_argument(
        "--db", type=Path, required=True, help="observations JSONL path"
    )
    parse_log.add_argument(
        "--mpi-err",
        type=Path,
        action="append",
        default=[],
        help="associated mpi-err file; repeat once per log",
    )
    parse_log.add_argument(
        "--auto-mpi-err",
        action="store_true",
        help="attach a single mpi-err.* file from each log directory when present",
    )
    parse_log.add_argument(
        "--run-id-prefix", default="", help="optional prefix added to generated run IDs"
    )
    parse_log.add_argument(
        "--replace-existing",
        action="store_true",
        help="replace existing records with the same run ID and source file",
    )
    parse_log.set_defaults(func=_cmd_parse_log)

    suggest = subparsers.add_parser("suggest", help="suggest the next parameter point")
    suggest.add_argument("--space", type=Path, required=True, help="search-space JSON")
    suggest.add_argument(
        "--global-h",
        type=Path,
        help="global.h file used to infer fixed lattice/process geometry",
    )
    suggest.add_argument(
        "--db", type=Path, required=True, help="observations JSONL path"
    )
    suggest.add_argument("--out", type=Path, help="candidate JSON output path")
    suggest.add_argument("--seed", type=int, default=1)
    suggest.add_argument("--n-candidates", type=int, default=2000)
    suggest.add_argument("--random-until", type=int, default=5)
    suggest.add_argument(
        "--xi", type=float, default=0.01, help="expected-improvement exploration offset"
    )
    suggest.add_argument("--invalid-penalty", type=float, default=10.0)
    suggest.add_argument(
        "--template", type=Path, help="full openQCD input template to update"
    )
    suggest.add_argument(
        "--input-out", type=Path, help="optional rendered full input output path"
    )
    suggest.add_argument(
        "--global-template", type=Path, help="global.h template to update"
    )
    suggest.add_argument(
        "--global-out", type=Path, help="optional rendered global.h output path"
    )
    suggest.set_defaults(func=_cmd_suggest)

    render = subparsers.add_parser(
        "render", help="render a full input file or parameter sections for a candidate"
    )
    render.add_argument(
        "candidate", type=Path, help="candidate JSON produced by suggest"
    )
    render.add_argument("--space", type=Path, required=True, help="search-space JSON")
    render.add_argument(
        "--global-h",
        type=Path,
        help="global.h file used to infer fixed lattice/process geometry",
    )
    render.add_argument(
        "--template", type=Path, help="full openQCD input template to update"
    )
    render.add_argument("--out", type=Path, help="rendered output path")
    render.add_argument(
        "--global-template", type=Path, help="global.h template to update"
    )
    render.add_argument("--global-out", type=Path, help="rendered global.h output path")
    render.set_defaults(func=_cmd_render)

    summarize = subparsers.add_parser(
        "summarize", help="summarize observations and current best run"
    )
    summarize.add_argument(
        "--db", type=Path, required=True, help="observations JSONL path"
    )
    summarize.add_argument("--invalid-penalty", type=float, default=10.0)
    summarize.set_defaults(func=_cmd_summarize)

    prune = subparsers.add_parser(
        "prune-compile-failures",
        help="remove compile infrastructure failures from an observations JSONL database",
    )
    prune.add_argument("--db", type=Path, required=True, help="observations JSONL path")
    prune.add_argument(
        "--dry-run",
        action="store_true",
        help="report matching records without rewriting the database",
    )
    prune.add_argument(
        "--no-backup",
        action="store_true",
        help="rewrite without creating a timestamped backup",
    )
    prune.set_defaults(func=_cmd_prune_compile_failures)

    dashboard = subparsers.add_parser(
        "dashboard", help="write a standalone HTML dashboard"
    )
    dashboard.add_argument(
        "--space", type=Path, required=True, help="search-space JSON"
    )
    dashboard.add_argument(
        "--global-h",
        type=Path,
        help="global.h file used to infer fixed lattice/process geometry",
    )
    dashboard.add_argument(
        "--db", type=Path, required=True, help="observations JSONL path"
    )
    dashboard.add_argument(
        "--candidate",
        type=Path,
        action="append",
        default=[],
        help="candidate JSON from suggest",
    )
    dashboard.add_argument(
        "--out", type=Path, required=True, help="dashboard HTML output path"
    )
    dashboard.add_argument("--invalid-penalty", type=float, default=10.0)
    dashboard.set_defaults(func=_cmd_dashboard)

    args = parser.parse_args(argv)
    args.func(args)


def _cmd_parse_log(args: argparse.Namespace) -> None:
    """Parse logs, verify fixed context, and append or replace observations."""
    space = _load_space(args)
    observations = []
    mpi_err_paths = _mpi_err_paths(args.logs, args.mpi_err, args.auto_mpi_err)
    for log, mpi_err in zip(args.logs, mpi_err_paths):
        observation = parse_openqcd_log(log, mpi_err)
        _check_fixed_context(space, observation.context, log)
        if args.run_id_prefix:
            observation = _replace_run_id(
                observation, f"{args.run_id_prefix}{observation.run_id}"
            )
        observations.append(observation)
    if args.replace_existing:
        replace_observations(args.db, observations)
    else:
        append_observations(args.db, observations)
    for observation in observations:
        status = "valid" if observation.is_successful else "invalid"
        timing = (
            f"{observation.solve_time_sec:.6g} sec"
            if observation.has_valid_timing
            else "no timing"
        )
        mpi_err = observation.metrics.get("mpi_err_file")
        error = observation.metrics.get("runtime_error")
        suffix = f", mpi-err={mpi_err}" if mpi_err else ""
        if error:
            suffix += f", error={error}"
        print(f"parsed {observation.source_file}: {timing} ({status}){suffix}")
    action = "replaced" if args.replace_existing else "appended"
    print(f"{action} {len(observations)} observation(s) in {args.db}")


def _cmd_suggest(args: argparse.Namespace) -> None:
    """Suggest a candidate and optionally render its input and global.h files."""
    from .optimizer import OptimizerSettings, suggest_next

    space = _load_space(args, fallback_global_h=getattr(args, "global_template", None))
    observations = load_observations(args.db)
    candidate = suggest_next(
        space,
        observations,
        OptimizerSettings(
            seed=args.seed,
            n_candidates=args.n_candidates,
            random_until=args.random_until,
            xi=args.xi,
            invalid_penalty=args.invalid_penalty,
        ),
    )
    record = candidate.to_record()
    payload = json.dumps(record, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
        print(f"wrote candidate to {args.out}")
    print(payload)
    print()
    rendered = _render_candidate(space, candidate, args.template)
    if args.input_out:
        args.input_out.parent.mkdir(parents=True, exist_ok=True)
        args.input_out.write_text(rendered, encoding="utf-8")
        print(f"wrote input file to {args.input_out}")
    _write_global_h_if_requested(args, space, candidate)
    print(rendered, end="")


def _cmd_render(args: argparse.Namespace) -> None:
    """Render a stored candidate as input sections or a complete input file."""
    space = _load_space(args, fallback_global_h=getattr(args, "global_template", None))
    candidate = Candidate.from_record(
        json.loads(args.candidate.read_text(encoding="utf-8"))
    )
    rendered = _render_candidate(space, candidate, args.template)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        label = "input file" if args.template else "input sections"
        print(f"wrote {label} to {args.out}")
    _write_global_h_if_requested(args, space, candidate)
    print(rendered, end="")


def _cmd_summarize(args: argparse.Namespace) -> None:
    """Print observation counts and the best timed objective in the database."""
    observations = load_observations(args.db)
    if not observations:
        print("no observations")
        return
    timed_observations = [
        observation for observation in observations if observation.has_valid_timing
    ]
    print(f"observations: {len(observations)}")
    print(f"successful: {sum(obs.is_successful for obs in observations)}")
    print(f"timed: {len(timed_observations)}")
    if not timed_observations:
        print("no timed observations")
        return
    ranked = sorted(
        timed_observations, key=lambda obs: obs.objective(args.invalid_penalty)
    )
    best = ranked[0]
    print(f"best run: {best.run_id or best.source_file}")
    print(f"best solve time: {best.solve_time_sec:.6g} sec")
    print(f"best objective: {best.objective(args.invalid_penalty):.6g} sec")
    print(json.dumps(best.parameters, indent=2, sort_keys=True))


def _cmd_prune_compile_failures(args: argparse.Namespace) -> None:
    """Optionally back up and remove compilation-infrastructure records."""
    observations = load_observations(args.db)
    kept: list[Observation] = []
    removed: list[tuple[Observation, str]] = []
    for observation in observations:
        reason = _compile_failure_reason(observation)
        if reason is None:
            kept.append(observation)
        else:
            removed.append((observation, reason))

    print(f"observations: {len(observations)}")
    print(f"compile-failure records: {len(removed)}")
    print(f"kept records: {len(kept)}")
    for observation, reason in removed[:10]:
        label = observation.run_id or observation.source_file
        print(f"remove: {label} ({reason})")
    if len(removed) > 10:
        print(f"... {len(removed) - 10} more")

    if args.dry_run:
        print("dry run: database not changed")
        return
    if not removed:
        print("no changes made")
        return

    if not args.no_backup:
        backup_path = _backup_path(args.db)
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_text(args.db.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"backup: {backup_path}")

    write_observations(args.db, kept)
    print(f"rewrote {args.db}")


def _cmd_dashboard(args: argparse.Namespace) -> None:
    """Write an HTML tuning dashboard from observations and candidate files."""
    from .dashboard import write_dashboard

    space = _load_space(args)
    observations = load_observations(args.db)
    candidates = [
        Candidate.from_record(json.loads(path.read_text(encoding="utf-8")))
        for path in args.candidate
    ]
    write_dashboard(args.out, space, observations, candidates, args.invalid_penalty)
    print(f"wrote dashboard to {args.out}")


def _render_candidate(
    space: SearchSpace, candidate: Candidate, template: Path | None
) -> str:
    """Render candidate parameters using an optional complete input template."""
    if template is None:
        return render_input_sections(space, candidate.parameters)
    return render_full_input(
        template.read_text(encoding="utf-8"), space, candidate.parameters
    )


def _load_space(
    args: argparse.Namespace, fallback_global_h: Path | None = None
) -> SearchSpace:
    """Load search space using the requested or fallback global.h context."""
    global_h = getattr(args, "global_h", None) or fallback_global_h
    return SearchSpace.from_file(args.space, global_h_path=global_h)


def _write_global_h_if_requested(
    args: argparse.Namespace, space: SearchSpace, candidate: Candidate
) -> None:
    """Render global.h only when both its template and output were requested."""
    global_template = getattr(args, "global_template", None)
    global_out = getattr(args, "global_out", None)
    if global_template is None and global_out is None:
        return
    if global_template is None or global_out is None:
        raise ValueError("--global-template and --global-out must be provided together")
    rendered = render_global_h(
        global_template.read_text(encoding="utf-8"), space, candidate.parameters
    )
    global_out.parent.mkdir(parents=True, exist_ok=True)
    global_out.write_text(rendered, encoding="utf-8")
    print(f"wrote global.h to {global_out}")


def _mpi_err_paths(
    logs: list[Path], explicit_paths: list[Path], auto: bool
) -> Sequence[Path | None]:
    """Resolve explicit or unambiguous per-log MPI-error file paths."""
    if explicit_paths:
        if len(explicit_paths) != len(logs):
            raise ValueError(
                "--mpi-err must be provided once per log when parsing multiple logs"
            )
        return explicit_paths
    if not auto:
        return [None for _ in logs]
    paths: list[Path | None] = []
    for log in logs:
        candidates = sorted(log.parent.glob("mpi-err.*"))
        paths.append(candidates[0] if len(candidates) == 1 else None)
    return paths


def _check_fixed_context(
    space: SearchSpace, context: dict[str, object], source: Path
) -> None:
    """Reject parsed runs whose observed fixed context differs from the campaign."""
    for key, expected in space.fixed_context.items():
        observed = context.get(key)
        if observed is None:
            continue
        if observed != expected:
            raise ValueError(
                f"{source}: fixed context mismatch for {key}: observed {observed!r}, expected {expected!r}"
            )


def _replace_run_id(observation, run_id: str):
    """Return observation with only its run identifier replaced."""
    return type(observation)(
        source_file=observation.source_file,
        run_id=run_id,
        parameters=observation.parameters,
        metrics=observation.metrics,
        context=observation.context,
    )


def _compile_failure_reason(observation: Observation) -> str | None:
    """Classify records caused by compilation infrastructure rather than a run."""
    metrics = observation.metrics or {}
    source_file = str(observation.source_file or "")
    mpi_err_file = str(metrics.get("mpi_err_file", "") or "")

    if Path(source_file).name == "compile.log":
        return "source file is compile.log"
    if Path(mpi_err_file).name == "compile.log":
        return "associated mpi-err file is compile.log"

    record_text = json.dumps(observation.to_record(), sort_keys=True).lower()
    if "compile command failed" in record_text:
        return "compile command failed"
    if "no rule to make target" in record_text:
        return "make target missing"
    if "make:" in record_text and "stop." in record_text:
        return "make stopped"
    return None


def _backup_path(path: Path) -> Path:
    """Return a non-colliding timestamped backup name beside path."""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = path.with_name(f"{path.name}.bak-{timestamp}")
    index = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.bak-{timestamp}.{index}")
        index += 1
    return candidate
