#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Current-file secret checks for openQCD and the tuner release process.
This helper selects host filesystem files and invokes Gitleaks directory mode.
It does not read Git history, execute scanned source, or use GPU/MPI routines.
Only file locations and detector rule names are returned, never matched text.

def select_files(root, repository):
    Return sorted relative paths for current regular files under resolved root.
    Repository mode uses the Git index file list plus nonignored untracked files;
    file bytes come from the working tree, including unstaged changes. Missing
    tracked files are omitted. Snapshot mode inventories the supplied directory
    and rejects Git metadata. Both modes reject nonregular/outside-root files
    and empty input. No Git objects or commits are inspected or modified.

def scan_files(root, files, binary, config):
    Require the pinned executable version, copy selected current files into a
    private temporary directory, and run Gitleaks with the explicit policy.
    Ignore environment policy overrides, inline allow comments and local ignore
    fingerprints. Capture raw tool output internally; return a JSON-compatible
    summary containing counts and file/line/rule locations. Temporary inputs
    and redacted raw reports are deleted on exit. Errors invalidate the scan.

def main():
    Parse mutually exclusive repository/snapshot input and optional executable
    path from command-line arguments; use the policy next to this helper tree.
    Print a sanitized JSON summary. Return zero for a clean completed scan, one
    for findings, or two for incomplete coverage/tool errors. Neither findings
    nor errors satisfy the required release check. No credentials are printed.
"""

import argparse
import json
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

VERSION = "8.30.1"


def select_files(root, repository):
    if repository:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            capture_output=True,
            check=True,
        )
        names = {os.fsdecode(x) for x in result.stdout.split(b"\0") if x}
    else:
        names = set()
        for current, dirs, files in os.walk(root, followlinks=False):
            if ".git" in dirs or ".git" in files:
                raise RuntimeError("Git metadata is present in the curated snapshot.")
            if any((Path(current) / d).is_symlink() for d in dirs):
                raise RuntimeError("A symlink needs an explicit source-content review.")
            names.update(str((Path(current) / f).relative_to(root)) for f in files)
    selected = []
    for name in sorted(names):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or ".git" in relative.parts:
            raise RuntimeError("Unexpected path in the current-file inventory.")
        path = root / relative
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            raise RuntimeError(
                "A non-regular file needs an explicit source-content review."
            )
        path.resolve().relative_to(root)
        selected.append(relative)
    if not selected:
        raise RuntimeError(
            "No current files selected; the scan cannot establish coverage."
        )
    return selected


def scan_files(root, files, binary, config):
    version = subprocess.run([binary, "version"], capture_output=True, check=True)
    if version.stdout.decode("utf-8").strip() != VERSION:
        raise RuntimeError("The scanner version does not match the reviewed pin.")
    with tempfile.TemporaryDirectory(prefix="openqcd-secret-scan-") as temporary:
        work = Path(temporary)
        source = work / "input"
        source.mkdir()
        for relative in files:
            target = source / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, target)
        ignore = work / "empty.ignore"
        ignore.write_text("", encoding="ascii")
        report = work / "findings.json"
        environment = os.environ.copy()
        for key in ("GITLEAKS_CONFIG", "GITLEAKS_CONFIG_TOML"):
            environment.pop(key, None)
        result = subprocess.run(
            [
                binary,
                "dir",
                str(source),
                "--config",
                str(config),
                "--gitleaks-ignore-path",
                str(ignore),
                "--ignore-gitleaks-allow",
                "--redact=100",
                "--no-banner",
                "--no-color",
                "--exit-code=10",
                "--report-format=json",
                "--report-path",
                str(report),
            ],
            cwd=work,
            env=environment,
            capture_output=True,
            timeout=600,
        )
        if result.returncode not in (0, 10) or not report.is_file():
            raise RuntimeError("Gitleaks did not produce a completed scan report.")
        raw = json.loads(report.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or bool(raw) != (result.returncode == 10):
            raise RuntimeError("The scan report and exit status are inconsistent.")
        findings = []
        for item in raw:
            filename = Path(item["File"])
            if filename.is_absolute():
                filename = filename.relative_to(source)
            if filename not in files:
                raise RuntimeError(
                    "The report references a file outside the selected input."
                )
            findings.append(
                {
                    "file": str(filename),
                    "line": item["StartLine"],
                    "rule": item["RuleID"],
                }
            )
        return {
            "status": "findings" if findings else "pass",
            "version": VERSION,
            "file_count": len(files),
            "finding_count": len(findings),
            "findings": findings,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Scan current files, without Git history."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--repository", type=Path)
    mode.add_argument("--snapshot", type=Path)
    parser.add_argument("--gitleaks", default="gitleaks")
    arguments = parser.parse_args()
    try:
        root = (arguments.repository or arguments.snapshot).resolve(strict=True)
        if not root.is_dir():
            raise RuntimeError("The scan input must be a directory.")
        config = Path(__file__).resolve().parents[1] / ".github" / "gitleaks.toml"
        binary = shutil.which(arguments.gitleaks)
        if binary is None:
            raise RuntimeError("The pinned Gitleaks executable is unavailable.")
        binary = str(Path(binary).resolve())
        files = select_files(root, arguments.repository is not None)
        summary = scan_files(root, files, binary, config)
        print(json.dumps(summary, sort_keys=True))
        return 1 if summary["finding_count"] else 0
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError):
        print(
            json.dumps(
                {
                    "status": "error",
                    "message": "Scan incomplete; review the input, tool pin and configuration privately.",
                }
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
