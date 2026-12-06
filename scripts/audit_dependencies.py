#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Dependency audit procedure for the tuner release and GitHub-hosted CI checks.
Uses a copied setuptools source layout and isolated POSIX Python environments.
Runtime and Python test/CI inventories are audited separately against PyPI.
No GPU/MPI routines or scheduler commands are used. No source is published,
application requirements edited, or automatic vulnerability fix performed.

def checked_run(command, stage):
    Run a setup/inventory command with captured diagnostics and a timeout.
    Announce only the fixed stage label. Remove Python environment overrides,
    disable pip configuration/bytecode writes, and require exit zero. Return
    stdout for private processing; errors identify the stage without raw output.

def installed_packages(python):
    Read installed distribution names/versions using the supplied interpreter
    in isolated mode. Normalize names, reject invalid/duplicate metadata, and
    return a name-to-version dictionary. Package application code is not imported.

def assess_report(report, packages, returncode):
    Check a parsed audit report against the exact resolved package inventory.
    Reject skipped, missing, duplicate, unexpected or version-mismatched entries
    and inconsistent tool status. Return package versions and vulnerability
    identifiers/available fix versions without advisory descriptions or paths.

def audit_group(python, packages, directory):
    Write fully pinned requirements into a temporary group directory, invoke
    pip-audit in strict mode without dependency resolution/fixes/ignored IDs,
    and assess the resulting JSON. The cache is confined to the group directory.
    Errors invalidate coverage; a finding is a failing required release check.

def copy_package_inputs(project, destination):
    Copy pyproject.toml, README.md and src for the inspected setuptools layout.
    Reject symlinks and extra setup.py/setup.cfg inputs requiring policy review.
    Omit Git metadata, Python caches and OS artifacts from the copied src tree.
    The original checkout and private release records are not modified/copied.

def main():
    Parse candidate and external receipt paths, and optional isolated tools
    interpreter. Verify project/build layout and direct tool pins; preserve the
    virtualenv interpreter invocation path when reusing tools. Create a fresh
    runtime environment from the source copy using recorded build-tool versions
    and runtime constraints. Validate build requirements, exclude only the local
    unpublished project distribution from runtime advisory queries, and audit
    both inventories. Write a mode-0600 JSON receipt outside the candidate and
    print its sanitized data. Return zero for both passes, one for findings, two
    for incomplete/error coverage. Temporary environments are removed on exit.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import NotRequired, TypedDict

    class _AuditReceipt(TypedDict):
        recorded_at_utc: str
        python: str
        platform: str
        architecture: str
        service: str
        status: str
        local_project_excluded: NotRequired[str]
        source_version: NotRequired[str]
        direct_tool_pins: NotRequired[dict[str, str]]
        runtime: NotRequired[dict[str, object]]
        test_CI: NotRequired[dict[str, object]]
        error_kind: NotRequired[str]
        message: NotRequired[str]


PROJECT_NAME = "openqcd-gp-tuner"


def checked_run(command, stage):
    print(stage, file=sys.stderr, flush=True)
    environment = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        environment.pop(key, None)
    environment["PIP_CONFIG_FILE"] = os.devnull
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        command,
        check=False,
        env=environment,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if result.returncode:
        raise RuntimeError(
            f"{stage} failed (exit {result.returncode}); inspect privately."
        )
    return result.stdout


def installed_packages(python):
    code = "import importlib.metadata as m,json; print(json.dumps([{'name':d.metadata['Name'],'version':d.version} for d in m.distributions()]))"
    packages = json.loads(
        checked_run([str(python), "-I", "-B", "-c", code], "inventory")
    )
    normalized = {}
    for package in packages:
        name, version = package["name"], package["version"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise RuntimeError("Invalid installed-package name.")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.!+_-]*", version):
            raise RuntimeError("Invalid installed-package version.")
        name = re.sub(r"[-_.]+", "-", name).lower()
        if name in normalized:
            raise RuntimeError("Duplicate installed-package metadata.")
        normalized[name] = version
    return normalized


def assess_report(report, packages, returncode):
    dependencies = report.get("dependencies")
    if returncode not in (0, 1) or not isinstance(dependencies, list):
        raise RuntimeError("Audit did not return a completed dependency report.")
    covered = {}
    findings = []
    for dependency in dependencies:
        if dependency.get("skip_reason"):
            raise RuntimeError("A dependency was skipped by the audit service.")
        name = re.sub(r"[-_.]+", "-", dependency["name"]).lower()
        if name in covered:
            raise RuntimeError("Duplicate dependency in audit report.")
        covered[name] = dependency["version"]
        vulnerabilities = dependency["vulns"]
        if not isinstance(vulnerabilities, list):
            raise RuntimeError("Invalid vulnerability report.")
        for vulnerability in vulnerabilities:
            findings.append(
                {
                    "package": name,
                    "version": dependency["version"],
                    "id": vulnerability["id"],
                    "fix_versions": vulnerability.get("fix_versions", []),
                    "aliases": vulnerability.get("aliases", []),
                }
            )
    if not packages or covered != packages:
        raise RuntimeError("Audit coverage does not match the resolved environment.")
    if bool(findings) != (returncode == 1):
        raise RuntimeError("Audit findings and exit status are inconsistent.")
    return {
        "status": "findings" if findings else "pass",
        "packages": packages,
        "package_count": len(packages),
        "finding_count": len(findings),
        "findings": findings,
    }


def audit_group(python, packages, directory):
    directory.mkdir()
    requirements = directory / "resolved.txt"
    requirements.write_text(
        "".join(f"{name}=={version}\n" for name, version in sorted(packages.items()))
    )
    output = directory / "audit.json"
    command = [
        str(python),
        "-I",
        "-B",
        "-m",
        "pip_audit",
        "--strict",
        "--disable-pip",
        "--no-deps",
        "--vulnerability-service=pypi",
        "--format=json",
        "--desc=off",
        "--aliases=on",
        "--progress-spinner=off",
        "--timeout=30",
        "--cache-dir",
        str(directory / "cache"),
        "-r",
        str(requirements),
        "--output",
        str(output),
    ]
    result = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=900
    )
    if not output.is_file():
        raise RuntimeError("Audit service/tool failure: no report was produced.")
    return assess_report(json.loads(output.read_text()), packages, result.returncode)


def copy_package_inputs(project, destination):
    if any((project / name).exists() for name in ("setup.py", "setup.cfg")):
        raise RuntimeError("Additional package build inputs need policy review.")
    destination.mkdir()
    for name in ("pyproject.toml", "README.md", "src"):
        source = project / name
        if source.is_symlink():
            raise RuntimeError("Package input is a symlink; review required.")
        if source.is_dir():
            if any(path.is_symlink() for path in source.rglob("*")):
                raise RuntimeError(
                    "Package source contains a symlink; review required."
                )
            shutil.copytree(
                source,
                destination / name,
                ignore=shutil.ignore_patterns(
                    ".git", "__pycache__", "*.pyc", ".DS_Store"
                ),
            )
        else:
            shutil.copyfile(source, destination / name)


def main():
    parser = argparse.ArgumentParser(
        description="Audit tuner runtime and Python test/CI dependencies."
    )
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tools-python",
        type=Path,
        help="Reuse an isolated tool environment after checking its direct pins.",
    )
    arguments = parser.parse_args()
    if arguments.output.resolve().is_relative_to(arguments.project.resolve()):
        parser.error("Store the audit receipt outside the candidate source directory.")
    if arguments.output.is_symlink():
        parser.error("The audit receipt destination must not be a symlink.")
    receipt: _AuditReceipt = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": sys.platform,
        "architecture": platform.machine(),
        "service": "PyPI",
        "status": "incomplete",
    }
    try:
        project = arguments.project.resolve(strict=True)
        metadata = tomllib.loads((project / "pyproject.toml").read_text())
        if metadata["project"]["name"] != PROJECT_NAME:
            raise RuntimeError("The candidate is not the expected local tuner project.")
        if (
            metadata["project"]["readme"] != "README.md"
            or metadata["build-system"]["build-backend"] != "setuptools.build_meta"
            or metadata["build-system"].get("backend-path")
        ):
            raise RuntimeError("The candidate build layout needs policy review.")
        policy = Path(__file__).resolve().parents[1] / ".github"
        tools_file = policy / "dependency-audit-tools.txt"
        constraints = policy / "dependency-audit-runtime-constraints.txt"
        direct_pins = {}
        for line in tools_file.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            name, version = line.split("==")
            direct_pins[re.sub(r"[-_.]+", "-", name).lower()] = version
        with tempfile.TemporaryDirectory(
            prefix="openqcd-dependency-audit-"
        ) as temporary:
            work = Path(temporary)
            if arguments.tools_python:
                tools_python = arguments.tools_python.absolute()
                if not tools_python.is_file():
                    raise RuntimeError(
                        "The requested isolated tool interpreter is unavailable."
                    )
            else:
                checked_run(
                    [sys.executable, "-I", "-B", "-m", "venv", str(work / "tools")],
                    "create_tools_environment",
                )
                tools_python = work / "tools/bin/python"
                checked_run(
                    [
                        str(tools_python),
                        "-I",
                        "-B",
                        "-m",
                        "pip",
                        "--isolated",
                        "install",
                        "--index-url=https://pypi.org/simple",
                        "--no-input",
                        "--cache-dir",
                        str(work / "cache"),
                        "--only-binary=:all:",
                        "--retries=2",
                        "--timeout=30",
                        "-r",
                        str(tools_file),
                    ],
                    "install_test_CI_tools",
                )
            tools_packages = installed_packages(tools_python)
            tool_version = checked_run(
                [
                    str(tools_python),
                    "-I",
                    "-B",
                    "-c",
                    "import platform; print(platform.python_version())",
                ],
                "tool_interpreter_version",
            ).strip()
            if tool_version != platform.python_version():
                raise RuntimeError("Runtime and tool interpreter versions must match.")
            if any(
                tools_packages.get(name) != version
                for name, version in direct_pins.items()
            ):
                raise RuntimeError(
                    "The tool environment does not match the reviewed direct pins."
                )
            copy_package_inputs(project, work / "source")
            checked_run(
                [sys.executable, "-I", "-B", "-m", "venv", str(work / "runtime")],
                "create_runtime_environment",
            )
            runtime_python = work / "runtime/bin/python"
            checked_run(
                [
                    str(runtime_python),
                    "-I",
                    "-B",
                    "-m",
                    "pip",
                    "--isolated",
                    "install",
                    "--index-url=https://pypi.org/simple",
                    "--no-input",
                    "--cache-dir",
                    str(work / "cache"),
                    "--only-binary=:all:",
                    "--retries=2",
                    "--timeout=30",
                    f"pip=={direct_pins['pip']}",
                    f"setuptools=={direct_pins['setuptools']}",
                ],
                "install_packaging_tools",
            )
            bootstrap_packages = installed_packages(runtime_python)
            validation = """import json,sys
from packaging.requirements import Requirement
requirements=json.loads(sys.argv[1]); packages=json.loads(sys.argv[2])
for text in requirements:
    requirement=Requirement(text)
    if requirement.marker and not requirement.marker.evaluate({'extra':''}):
        continue
    if requirement.url or requirement.extras or requirement.name.lower() not in packages or packages[requirement.name.lower()] not in requirement.specifier:
        sys.exit(1)
"""
            checked_run(
                [
                    str(tools_python),
                    "-I",
                    "-B",
                    "-c",
                    validation,
                    json.dumps(metadata["build-system"]["requires"]),
                    json.dumps(bootstrap_packages),
                ],
                "validate_recorded_build_requirements",
            )
            checked_run(
                [
                    str(runtime_python),
                    "-I",
                    "-B",
                    "-m",
                    "pip",
                    "--isolated",
                    "install",
                    "--index-url=https://pypi.org/simple",
                    "--no-input",
                    "--cache-dir",
                    str(work / "cache"),
                    "--only-binary=:all:",
                    "--no-build-isolation",
                    "--retries=2",
                    "--timeout=30",
                    "-c",
                    str(constraints),
                    str(work / "source"),
                ],
                "install_tuner_source_copy",
            )
            runtime_packages = installed_packages(runtime_python)
            if (
                runtime_packages.pop(PROJECT_NAME, None)
                != metadata["project"]["version"]
            ):
                raise RuntimeError(
                    "Installed local project identity does not match the candidate."
                )
            receipt["local_project_excluded"] = PROJECT_NAME
            receipt["source_version"] = metadata["project"]["version"]
            receipt["direct_tool_pins"] = direct_pins
            receipt["runtime"] = audit_group(
                tools_python, runtime_packages, work / "runtime-audit"
            )
            receipt["test_CI"] = audit_group(
                tools_python, tools_packages, work / "tools-audit"
            )
            receipt["status"] = (
                "pass"
                if receipt["runtime"]["status"]
                == receipt["test_CI"]["status"]
                == "pass"
                else "findings"
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        receipt["error_kind"] = type(error).__name__
        receipt["message"] = (
            str(error)
            if isinstance(error, RuntimeError)
            else "Audit incomplete; inspect the input/tool environment privately."
        )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        arguments.output, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600
    )
    os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, "w") as output:
        json.dump(receipt, output, indent=2, sort_keys=True)
        output.write("\n")
    print(json.dumps(receipt, sort_keys=True))
    return {"pass": 0, "findings": 1}.get(receipt["status"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
