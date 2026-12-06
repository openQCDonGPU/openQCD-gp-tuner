"""Generate and optionally submit a sequential Slurm openQCD tuning campaign."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_JOB_ID_RE = re.compile(r"Submitted batch job\s+(\d+)")
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class CampaignJob:
    step: int
    step_label: str
    script_path: Path


def main(argv: list[str] | None = None) -> None:
    """Parse campaign options, generate step scripts, and optionally submit them."""
    parser = argparse.ArgumentParser(
        prog="openqcd-gp-tuner-slurm",
        description="Generate and optionally submit a sequential Slurm chain for openQCD GP tuning.",
    )
    parser.add_argument("config", type=Path, help="Slurm campaign JSON configuration")
    parser.add_argument(
        "--steps", type=int, help="number of one-step Slurm jobs to generate"
    )
    parser.add_argument(
        "--start-step", type=int, default=1, help="first step index; default: 1"
    )
    parser.add_argument(
        "--dependency-mode",
        choices=("afterany", "afterok", "afternotok", "none"),
        help="Slurm dependency mode between generated jobs; default comes from config or afterok",
    )
    parser.add_argument(
        "--dependency-job-id",
        help="optional existing job id that step 1 should depend on",
    )
    parser.add_argument(
        "--sbatch-arg",
        action="append",
        default=[],
        help="extra raw sbatch argument; repeat as needed",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="actually call sbatch; otherwise only write scripts",
    )
    args = parser.parse_args(argv)

    jobs = write_campaign_scripts(
        args.config, steps=args.steps, start_step=args.start_step
    )
    dependency_mode = args.dependency_mode or _load_config(args.config).get(
        "dependency", "afterok"
    )
    submit_campaign(
        jobs,
        submit=args.submit,
        dependency_mode=str(dependency_mode),
        initial_dependency=args.dependency_job_id,
        extra_sbatch_args=args.sbatch_arg,
    )


def write_campaign_scripts(
    config_path: str | Path, steps: int | None = None, start_step: int = 1
) -> list[CampaignJob]:
    """Render executable one-step campaign scripts and return their descriptors."""
    config_file = Path(config_path)
    config = _load_config(config_file)
    n_steps = int(steps if steps is not None else config.get("steps", 1))
    if n_steps < 1:
        raise ValueError("steps must be at least 1")
    if start_step < 1:
        raise ValueError("start-step must be at least 1")

    jobs: list[CampaignJob] = []
    for step in range(start_step, start_step + n_steps):
        script_path, script_text = render_step_script(config, config_file, step)
        script_path.parent.mkdir(parents=True, exist_ok=True)
        script_path.write_text(script_text, encoding="utf-8")
        script_path.chmod(0o755)
        jobs.append(
            CampaignJob(step=step, step_label=f"{step:04d}", script_path=script_path)
        )
        print(f"wrote step {step:04d} script: {script_path}")
    return jobs


def submit_campaign(
    jobs: list[CampaignJob],
    *,
    submit: bool,
    dependency_mode: str,
    initial_dependency: str | None = None,
    extra_sbatch_args: list[str] | None = None,
) -> list[str]:
    """Dry-run or submit a dependency-linked Slurm chain and return job IDs."""
    if dependency_mode not in {"afterany", "afterok", "afternotok", "none"}:
        raise ValueError(f"unsupported dependency mode: {dependency_mode}")

    submitted_job_ids: list[str] = []
    previous_job_id = initial_dependency
    extra_args = list(extra_sbatch_args or [])

    for job in jobs:
        command = ["sbatch", *extra_args]
        if previous_job_id and dependency_mode != "none":
            command.append(f"--dependency={dependency_mode}:{previous_job_id}")
        command.append(str(job.script_path))

        if not submit:
            if previous_job_id and dependency_mode != "none":
                print(
                    f"dry-run step {job.step_label} depends on {dependency_mode}:{previous_job_id}"
                )
            print(f"dry-run: {shlex.join(command)}")
            previous_job_id = f"<job-id-step-{job.step_label}>"
            continue

        result = subprocess.run(command, check=True, text=True, capture_output=True)
        stdout = result.stdout.strip()
        if stdout:
            print(stdout)
        if result.stderr.strip():
            print(result.stderr.strip())
        job_id = parse_sbatch_job_id(result.stdout)
        submitted_job_ids.append(job_id)
        dependency_suffix = (
            f" after {dependency_mode}:{previous_job_id}"
            if previous_job_id and dependency_mode != "none"
            else ""
        )
        print(
            f"submitted step {job.step_label} as Slurm job {job_id}{dependency_suffix}"
        )
        previous_job_id = job_id

    return submitted_job_ids


def parse_sbatch_job_id(output: str) -> str:
    """Extract one numeric Slurm job ID from sbatch standard output."""
    match = _JOB_ID_RE.search(output)
    if not match:
        raise ValueError(f"could not parse Slurm job id from sbatch output: {output!r}")
    return match.group(1)


def render_step_script(
    config: dict[str, Any], config_path: str | Path, step: int
) -> tuple[Path, str]:
    """Return the path and shell source for one configured campaign step."""
    resolved = _resolve_config(config, Path(config_path), step)
    step_label = resolved["step_label"]
    slurm = resolved["slurm"]
    tuner = resolved["tuner"]
    openqcd = resolved["openqcd"]
    environment = resolved["environment"]

    lines: list[str] = [str(slurm["job_shell"])]
    lines.extend(str(line) for line in slurm["directives"])
    lines.extend(
        [
            "",
            "set -u",
            "set -o pipefail 2>/dev/null || true",
            "",
            f"STEP={step}",
            f"STEP_LABEL={_q(step_label)}",
            f"CAMPAIGN_DIR={_q(resolved['campaign_dir'])}",
            'STEP_DIR="$CAMPAIGN_DIR/step_$STEP_LABEL"',
            'mkdir -p "$STEP_DIR"',
            "",
            f"TUNER_DIR={_q(tuner['project_dir'])}",
            f"TUNER_PYTHONPATH={_q(tuner['pythonpath'])}",
            f"SPACE_JSON={_q(tuner['space'])}",
            f"OBS_DB={_q(tuner['db'])}",
            f"INPUT_TEMPLATE={_q(tuner['input_template'])}",
            f"GLOBAL_TEMPLATE={_q(tuner['global_template'])}",
            f"DASHBOARD_OUT={_q(tuner['dashboard'])}",
            f"BASE_SEED={int(tuner['seed'])}",
            f"N_CANDIDATES={int(tuner['n_candidates'])}",
            f"RANDOM_UNTIL={int(tuner['random_until'])}",
            f"XI={_q(tuner['xi'])}",
            f"INVALID_PENALTY={_q(tuner['invalid_penalty'])}",
            f"RUN_ID_PREFIX={_q(tuner['run_id_prefix'])}",
            "",
            f"OPENQCD_DIR={_q(openqcd['work_dir'])}",
            f"EXECUTABLE={_q(openqcd['executable'])}",
            f"INPUT_TARGET={_q(openqcd['input_target'])}",
            f"GLOBAL_H_TARGET={_q(openqcd['global_h_target'])}",
            f"OPENQCD_LOG_FILE={_q(openqcd['openqcd_log'])}",
            "",
            'CANDIDATE_JSON="$STEP_DIR/candidate.json"',
            'INPUT_FILE="$STEP_DIR/$EXECUTABLE.in"',
            'GLOBAL_H_FILE="$STEP_DIR/global.h"',
            'SUGGEST_STDOUT="$STEP_DIR/suggest.stdout"',
            'SUGGEST_STDERR="$STEP_DIR/suggest.stderr"',
            'SETUP_LOG="$STEP_DIR/setup.log"',
            'COMPILE_LOG="$STEP_DIR/compile.log"',
            'WORKDIR_LISTING="$STEP_DIR/openqcd_workdir_listing.txt"',
            'RUN_STDOUT="$STEP_DIR/mpi-out.${SLURM_JOB_ID:-local}"',
            'RUN_STDERR="$STEP_DIR/mpi-err.${SLURM_JOB_ID:-local}"',
            'OPENQCD_LOG="$STEP_DIR/$EXECUTABLE.log"',
            'FALLBACK_LOG="$STEP_DIR/input_plus_error.log"',
            "",
        ]
    )

    for name, value in environment["variables"].items():
        lines.append(f"export {name}={_q(value)}")
    if environment["variables"]:
        lines.append("")

    lines.extend(_function_block("run_tuner", _run_tuner_body(tuner)))
    lines.extend(_function_block("resolve_openqcd_path", _resolve_openqcd_path_body()))
    lines.extend(
        _function_block("check_openqcd_work_dir", _check_openqcd_work_dir_body())
    )
    lines.extend(_function_block("install_file", _install_file_body()))
    lines.extend(_function_block("make_fallback_log", _fallback_log_body()))
    lines.extend(_function_block("run_setup_command", _run_setup_command_body()))
    lines.extend(_function_block("parse_observation", _parse_observation_body()))
    lines.extend(_function_block("refresh_dashboard", _refresh_dashboard_body()))

    lines.extend(
        [
            'echo "openQCD GP tuning step $STEP_LABEL started on ${SLURM_JOB_ID:-local}"',
            "SEED=$((BASE_SEED + STEP - 1))",
            "",
            "if ! run_tuner suggest \\",
            '  --space "$SPACE_JSON" \\',
            '  --db "$OBS_DB" \\',
            '  --out "$CANDIDATE_JSON" \\',
            '  --seed "$SEED" \\',
            '  --n-candidates "$N_CANDIDATES" \\',
            '  --random-until "$RANDOM_UNTIL" \\',
            '  --xi "$XI" \\',
            '  --invalid-penalty "$INVALID_PENALTY" \\',
            '  --template "$INPUT_TEMPLATE" \\',
            '  --input-out "$INPUT_FILE" \\',
        ]
    )
    if tuner["global_template"]:
        lines.extend(
            [
                '  --global-template "$GLOBAL_TEMPLATE" \\',
                '  --global-out "$GLOBAL_H_FILE" \\',
            ]
        )
    lines.extend(
        [
            '  > "$SUGGEST_STDOUT" 2> "$SUGGEST_STDERR"; then',
            '  echo "suggest failed; see $SUGGEST_STDERR" >&2',
            "  exit 2",
            "fi",
            "",
            'if ! check_openqcd_work_dir > "$COMPILE_LOG" 2>&1; then',
            '  echo "openQCD work_dir preflight failed; see $COMPILE_LOG" >&2',
            "  refresh_dashboard || true",
            "  exit 3",
            "fi",
            "",
            'cd "$OPENQCD_DIR" || exit 3',
        ]
    )
    lines.append('printf "environment setup: begin\\n" > "$SETUP_LOG"')
    for command in environment["setup_commands"]:
        lines.append(f"run_setup_command {_q(command)}")
    if environment["setup_commands"]:
        lines.append('printf "environment setup: end\\n" >> "$SETUP_LOG"')
    lines.append("")
    lines.extend(
        [
            'install_file "$INPUT_FILE" "$INPUT_TARGET"',
            'if [ -n "$GLOBAL_H_TARGET" ]; then',
            '  install_file "$GLOBAL_H_FILE" "$GLOBAL_H_TARGET"',
            '  GLOBAL_H_INSTALLED="$(resolve_openqcd_path "$GLOBAL_H_TARGET")"',
            '  printf "\\n== installed global.h ==\\n%s\\n" "$GLOBAL_H_INSTALLED" >> "$COMPILE_LOG"',
            '  grep -E "^#define (NPROC[0-3]($| )|NPROC[0-3]_BLK($| )|L[0-3]($| )|SAPBS[0-3]($| )|DFLBS[0-3]($| )|Ns_GPU($| ))" "$GLOBAL_H_INSTALLED" >> "$COMPILE_LOG" || true',
            "fi",
            "",
        ]
    )

    compile_flags_command = openqcd["compile_flags_command"]
    if compile_flags_command:
        lines.extend(
            [
                'echo "Recording compile flags"',
                f'( cd "$OPENQCD_DIR" && {compile_flags_command} ) > "$STEP_DIR/compileflags.txt" 2>&1 || true',
                "",
            ]
        )

    for command in openqcd["pre_compile_commands"]:
        lines.extend(
            [
                f"printf '\\n== pre-compile command ==\\n%s\\n' {_q(command)} >> \"$COMPILE_LOG\"",
                f'( cd "$OPENQCD_DIR" && {command} ) >> "$COMPILE_LOG" 2>&1',
                "PRE_COMPILE_STATUS=$?",
                'printf "pre-compile exit code: %s\\n" "$PRE_COMPILE_STATUS" >> "$COMPILE_LOG"',
                'if [ "$PRE_COMPILE_STATUS" -ne 0 ]; then',
                '  echo "pre-compile command failed with exit code $PRE_COMPILE_STATUS; see $COMPILE_LOG" >&2',
                '  make_fallback_log "pre-compile command failed with exit code $PRE_COMPILE_STATUS"',
            ]
        )
        if openqcd["record_compile_failures"]:
            lines.append('  parse_observation "$FALLBACK_LOG" "$COMPILE_LOG" || true')
        lines.append("  refresh_dashboard || true")
        if openqcd["fail_on_compile_error"]:
            lines.append('  exit "$PRE_COMPILE_STATUS"')
        else:
            lines.append("  exit 0")
        lines.extend(["fi", ""])

    compile_command = openqcd["compile_command"]
    if compile_command:
        lines.extend(
            [
                'echo "Compiling $EXECUTABLE"',
                f"printf '\\n== compile command ==\\n%s\\n' {_q(compile_command)} >> \"$COMPILE_LOG\"",
                f'( cd "$OPENQCD_DIR" && {compile_command} ) >> "$COMPILE_LOG" 2>&1',
                "COMPILE_STATUS=$?",
                'printf "compile exit code: %s\\n" "$COMPILE_STATUS" >> "$COMPILE_LOG"',
                'if [ "$COMPILE_STATUS" -ne 0 ]; then',
                '  echo "compile failed with exit code $COMPILE_STATUS; see $COMPILE_LOG" >&2',
                '  make_fallback_log "compile command failed with exit code $COMPILE_STATUS"',
            ]
        )
        if openqcd["record_compile_failures"]:
            lines.append('  parse_observation "$FALLBACK_LOG" "$COMPILE_LOG" || true')
        lines.extend(
            [
                "  refresh_dashboard || true",
            ]
        )
        if openqcd["fail_on_compile_error"]:
            lines.append('  exit "$COMPILE_STATUS"')
        else:
            lines.append("  exit 0")
        lines.extend(["fi", ""])

    run_command = openqcd["run_command"]
    lines.extend(
        [
            'OPENQCD_LOG_SOURCE="$(resolve_openqcd_path "$OPENQCD_LOG_FILE")"',
            'rm -f "$OPENQCD_LOG_SOURCE"',
            'echo "Running $EXECUTABLE"',
            f'( cd "$OPENQCD_DIR" && {run_command} ) > "$RUN_STDOUT" 2> "$RUN_STDERR"',
            "RUN_STATUS=$?",
            'if [ -f "$OPENQCD_LOG_SOURCE" ]; then',
            '  mv "$OPENQCD_LOG_SOURCE" "$OPENQCD_LOG"',
            "else",
            '  make_fallback_log "run command exited with code $RUN_STATUS before writing $OPENQCD_LOG_FILE"',
            '  OPENQCD_LOG="$FALLBACK_LOG"',
            "fi",
            "",
            'parse_observation "$OPENQCD_LOG" "$RUN_STDERR"',
            "PARSE_STATUS=$?",
            "refresh_dashboard || true",
            'if [ "$PARSE_STATUS" -ne 0 ]; then',
            '  echo "parse-log failed for $OPENQCD_LOG" >&2',
            "  exit 5",
            "fi",
            'if [ "$RUN_STATUS" -ne 0 ]; then',
            '  echo "run exited with code $RUN_STATUS; stderr is $RUN_STDERR" >&2',
        ]
    )
    if openqcd["fail_on_run_error"]:
        lines.append('  exit "$RUN_STATUS"')
    else:
        lines.append("  exit 0")
    lines.extend(
        [
            "fi",
            'echo "openQCD GP tuning step $STEP_LABEL completed"',
            "",
        ]
    )

    return resolved["script_path"], "\n".join(lines)


def _resolve_config(
    config: dict[str, Any], config_path: Path, step: int
) -> dict[str, Any]:
    """Resolve paths, defaults, tokens, and validated campaign configuration."""
    config_dir = config_path.expanduser().resolve().parent
    tuner_cfg = dict(config.get("tuner") or {})
    project_dir = _resolve_path(tuner_cfg.get("project_dir", "."), config_dir)
    campaign_dir = _resolve_path(
        config.get("campaign_dir", "work/slurm_campaign"), project_dir
    )
    step_label = f"{step:04d}"
    step_dir = campaign_dir / f"step_{step_label}"

    slurm_cfg = dict(config.get("slurm") or {})
    directives = _string_list(slurm_cfg.get("directives", []), "slurm.directives")
    if not directives:
        directives = ["#SBATCH --nodes=1"]
    for directive in directives:
        if not directive.startswith("#SBATCH"):
            raise ValueError(
                f"Slurm directive must start with '#SBATCH': {directive!r}"
            )

    executable = str((config.get("openqcd") or {}).get("executable", "check_dflsapgcr"))
    tokens = {
        "step": str(step),
        "step_label": step_label,
        "step_pad": step_label,
        "executable": executable,
    }

    openqcd_cfg = dict(config.get("openqcd") or {})
    work_dir_value = openqcd_cfg.get("work_dir")
    if not work_dir_value:
        raise ValueError("openqcd.work_dir is required")
    work_dir = _resolve_path(_expand_tokens(str(work_dir_value), tokens), project_dir)

    global_template_value = tuner_cfg.get(
        "global_template", "examples/global.h.template"
    )
    global_h_target = _expand_tokens(
        str(openqcd_cfg.get("global_h_target", "global.h")), tokens
    )
    if global_h_target and not global_template_value:
        raise ValueError(
            "tuner.global_template is required when openqcd.global_h_target is set"
        )

    return {
        "campaign_dir": campaign_dir,
        "step_label": step_label,
        "script_path": step_dir / "job.sh",
        "slurm": {
            "job_shell": str(slurm_cfg.get("job_shell", "#!/bin/bash")),
            "directives": [_expand_tokens(line, tokens) for line in directives],
        },
        "tuner": {
            "project_dir": project_dir,
            "python": str(tuner_cfg.get("python", "python")),
            "pythonpath": str(tuner_cfg.get("pythonpath", "src")),
            "setup_commands": _string_list(
                tuner_cfg.get("setup_commands", []), "tuner.setup_commands"
            ),
            "space": _resolve_path(
                tuner_cfg.get("space", "examples/search_space.json"), project_dir
            ),
            "db": _resolve_path(
                tuner_cfg.get("db", "work/observations.jsonl"), project_dir
            ),
            "input_template": _resolve_path(
                tuner_cfg.get("input_template", "examples/input_template.in"),
                project_dir,
            ),
            "global_template": (
                _resolve_path(global_template_value, project_dir)
                if global_template_value
                else ""
            ),
            "dashboard": (
                _resolve_path(
                    tuner_cfg.get("dashboard", "work/dashboard.html"), project_dir
                )
                if tuner_cfg.get("dashboard", "work/dashboard.html")
                else ""
            ),
            "seed": int(tuner_cfg.get("seed", 1)),
            "n_candidates": int(tuner_cfg.get("n_candidates", 2000)),
            "random_until": int(tuner_cfg.get("random_until", 5)),
            "xi": str(tuner_cfg.get("xi", 0.01)),
            "invalid_penalty": str(tuner_cfg.get("invalid_penalty", 10.0)),
            "run_id_prefix": _expand_tokens(
                str(tuner_cfg.get("run_id_prefix", "slurm_step_{step_pad}_")), tokens
            ),
        },
        "openqcd": {
            "work_dir": work_dir,
            "executable": executable,
            "input_target": _expand_tokens(
                str(openqcd_cfg.get("input_target", "{executable}.in")), tokens
            ),
            "global_h_target": global_h_target,
            "openqcd_log": _expand_tokens(
                str(openqcd_cfg.get("openqcd_log", "{executable}.log")), tokens
            ),
            "compile_command": _expand_tokens(
                str(openqcd_cfg.get("compile_command", "make")), tokens
            ),
            "run_command": _expand_tokens(
                str(
                    openqcd_cfg.get(
                        "run_command", "$MPIRUNTEST ./{executable} -i ./{executable}.in"
                    )
                ),
                tokens,
            ),
            "compile_flags_command": _expand_tokens(
                str(openqcd_cfg.get("compile_flags_command", "")), tokens
            ),
            "pre_compile_commands": [
                _expand_tokens(command, tokens)
                for command in _string_list(
                    openqcd_cfg.get("pre_compile_commands", []),
                    "openqcd.pre_compile_commands",
                )
            ],
            "record_compile_failures": bool(
                openqcd_cfg.get("record_compile_failures", False)
            ),
            "fail_on_compile_error": bool(
                openqcd_cfg.get("fail_on_compile_error", True)
            ),
            "fail_on_run_error": bool(openqcd_cfg.get("fail_on_run_error", False)),
        },
        "environment": {
            "setup_commands": _string_list(
                (config.get("environment") or {}).get("setup_commands", []),
                "environment.setup_commands",
            ),
            "variables": _environment_variables(
                (config.get("environment") or {}).get("variables", {})
            ),
        },
    }


def _run_tuner_body(tuner: dict[str, Any]) -> list[str]:
    """Return shell lines that run the tuner with its project Python path."""
    body = [
        "(",
        '  cd "$TUNER_DIR" || exit 1',
    ]
    body.extend(f"  {command}" for command in tuner["setup_commands"])
    body.extend(
        [
            '  if [ -n "${PYTHONPATH:-}" ]; then',
            '    export PYTHONPATH="$TUNER_PYTHONPATH:$PYTHONPATH"',
            "  else",
            '    export PYTHONPATH="$TUNER_PYTHONPATH"',
            "  fi",
            f'  {tuner["python"]} -m openqcd_gp_tuner "$@"',
        ]
    )
    body.append(")")
    return body


def _resolve_openqcd_path_body() -> list[str]:
    """Return shell lines resolving relative paths below OPENQCD_DIR."""
    return [
        'path="$1"',
        'case "$path" in',
        '  /*) printf "%s\\n" "$path" ;;',
        '  *) printf "%s/%s\\n" "$OPENQCD_DIR" "$path" ;;',
        "esac",
    ]


def _check_openqcd_work_dir_body() -> list[str]:
    """Return shell preflight lines validating the configured openQCD work directory."""
    return [
        "(",
        '  echo "preflight: begin"',
        '  echo "OPENQCD_DIR=$OPENQCD_DIR"',
        '  if [ ! -d "$OPENQCD_DIR" ]; then',
        '    echo "openQCD work_dir does not exist: $OPENQCD_DIR" >&2',
        "    exit 1",
        "  fi",
        '  cd "$OPENQCD_DIR" || exit 1',
        '  echo "PWD=$(pwd -P)"',
        '  echo "full directory listing: $WORKDIR_LISTING"',
        '  ls -la . > "$WORKDIR_LISTING" 2>&1',
        '  echo "makefile candidates:"',
        "  ls -l Makefile makefile GNUmakefile 2>/dev/null || true",
        "  if [ ! -f Makefile ] && [ ! -f makefile ] && [ ! -f GNUmakefile ]; then",
        '    echo "no Makefile, makefile, or GNUmakefile found in OPENQCD_DIR=$OPENQCD_DIR" >&2',
        "    exit 1",
        "  fi",
        '  echo "preflight: end"',
        ")",
    ]


def _install_file_body() -> list[str]:
    """Return shell lines copying a rendered file to an openQCD-relative target."""
    return [
        'src="$1"',
        'dst="$2"',
        '[ -n "$dst" ] || return 0',
        'target="$(resolve_openqcd_path "$dst")"',
        'mkdir -p "$(dirname "$target")"',
        'cp "$src" "$target"',
    ]


def _fallback_log_body() -> list[str]:
    """Return shell lines creating a parseable abort log from the input file."""
    return [
        'reason="$1"',
        'cp "$INPUT_FILE" "$FALLBACK_LOG"',
        'printf "\\nProgram aborted\\n" >> "$FALLBACK_LOG"',
        'printf "openqcd-gp-tuner: %s\\n" "$reason" >> "$FALLBACK_LOG"',
    ]


def _run_setup_command_body() -> list[str]:
    """Return shell lines recording and enforcing one environment setup command."""
    return [
        'command_text="$1"',
        'printf "\\n== setup command ==\\n%s\\n" "$command_text" >> "$SETUP_LOG"',
        'eval "$command_text" >> "$SETUP_LOG" 2>&1',
        "setup_status=$?",
        'printf "setup exit code: %s\\n" "$setup_status" >> "$SETUP_LOG"',
        'if [ "$setup_status" -ne 0 ]; then',
        '  echo "environment setup command failed with exit code $setup_status; see $SETUP_LOG" >&2',
        '  make_fallback_log "environment setup command failed with exit code $setup_status"',
        "  refresh_dashboard || true",
        '  exit "$setup_status"',
        "fi",
    ]


def _parse_observation_body() -> list[str]:
    """Return shell lines parsing the run log and optional MPI-error log."""
    return [
        'log_file="$1"',
        'mpi_err_file="$2"',
        'if [ ! -s "$log_file" ]; then',
        '  echo "no parseable log at $log_file" >&2',
        "  return 1",
        "fi",
        'if [ -s "$mpi_err_file" ]; then',
        '  if [ -n "$GLOBAL_TEMPLATE" ]; then',
        '    run_tuner parse-log "$log_file" \\',
        '      --mpi-err "$mpi_err_file" \\',
        '      --space "$SPACE_JSON" \\',
        '      --global-h "$GLOBAL_TEMPLATE" \\',
        '      --db "$OBS_DB" \\',
        '      --run-id-prefix "$RUN_ID_PREFIX" \\',
        "      --replace-existing",
        "  else",
        '    run_tuner parse-log "$log_file" \\',
        '      --mpi-err "$mpi_err_file" \\',
        '      --space "$SPACE_JSON" \\',
        '      --db "$OBS_DB" \\',
        '      --run-id-prefix "$RUN_ID_PREFIX" \\',
        "      --replace-existing",
        "  fi",
        "else",
        '  if [ -n "$GLOBAL_TEMPLATE" ]; then',
        '    run_tuner parse-log "$log_file" \\',
        '      --space "$SPACE_JSON" \\',
        '      --global-h "$GLOBAL_TEMPLATE" \\',
        '      --db "$OBS_DB" \\',
        '      --run-id-prefix "$RUN_ID_PREFIX" \\',
        "      --replace-existing",
        "  else",
        '    run_tuner parse-log "$log_file" \\',
        '      --space "$SPACE_JSON" \\',
        '      --db "$OBS_DB" \\',
        '      --run-id-prefix "$RUN_ID_PREFIX" \\',
        "      --replace-existing",
        "  fi",
        "fi",
    ]


def _refresh_dashboard_body() -> list[str]:
    """Return shell lines refreshing the optional HTML campaign dashboard."""
    return [
        'if [ -z "$DASHBOARD_OUT" ]; then',
        "  return 0",
        "fi",
        'if [ -n "$GLOBAL_TEMPLATE" ]; then',
        "  run_tuner dashboard \\",
        '    --space "$SPACE_JSON" \\',
        '    --global-h "$GLOBAL_TEMPLATE" \\',
        '    --db "$OBS_DB" \\',
        '    --candidate "$CANDIDATE_JSON" \\',
        '    --out "$DASHBOARD_OUT" \\',
        '    --invalid-penalty "$INVALID_PENALTY"',
        "else",
        "  run_tuner dashboard \\",
        '    --space "$SPACE_JSON" \\',
        '    --db "$OBS_DB" \\',
        '    --candidate "$CANDIDATE_JSON" \\',
        '    --out "$DASHBOARD_OUT" \\',
        '    --invalid-penalty "$INVALID_PENALTY"',
        "fi",
    ]


def _function_block(name: str, body: list[str]) -> list[str]:
    """Wrap shell body lines in a named POSIX-style function definition."""
    return [f"{name}() {{", *body, "}", ""]


def _load_config(path: str | Path) -> dict[str, Any]:
    """Load and decode the campaign JSON configuration."""
    config_path = Path(path)
    return json.loads(config_path.read_text(encoding="utf-8"))


def _resolve_path(value: str | Path, base: Path) -> Path:
    """Expand value and resolve relative paths from base."""
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


def _string_list(value: Any, name: str) -> list[str]:
    """Return a validated list of strings from a configuration field."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be a list of strings")
    return list(value)


def _environment_variables(value: Any) -> dict[str, str]:
    """Return validated environment variable names and string values."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("environment.variables must be an object")
    variables: dict[str, str] = {}
    for name, raw_value in value.items():
        if not isinstance(name, str) or not _ENV_NAME_RE.fullmatch(name):
            raise ValueError(f"invalid environment variable name: {name!r}")
        variables[name] = str(raw_value)
    return variables


def _expand_tokens(text: str, tokens: dict[str, str]) -> str:
    """Substitute supported brace-delimited campaign tokens in text."""
    expanded = text
    for name, value in tokens.items():
        expanded = expanded.replace("{" + name + "}", value)
    return expanded


def _q(value: object) -> str:
    """Shell-quote one generated command argument."""
    return shlex.quote(str(value))


if __name__ == "__main__":
    main()
