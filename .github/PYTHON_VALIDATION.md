<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Python validation

Run the checks below from the repository root before submitting changes.
The complete release check uses Python 3.12 for the tools and standalone helpers;
the application requires Python 3.10 or later.

## Set up the check environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r .github/dependency-audit-tools.txt
python -m pip install --no-build-isolation \
  -c .github/dependency-audit-runtime-constraints.txt '.[dev]'
```

Tool versions and scientific-dependency constraints are recorded in those files.
They define the check environment rather than the only supported installation.

## Run local checks

```bash
ruff check .
ruff format --check .
TUNER_TYPE_ENV_PYTHON="$(command -v python)"
mypy --config-file mypy.ini --python-executable "$TUNER_TYPE_ENV_PYTHON" --cache-dir /dev/null
mypy --config-file mypy-helpers.ini --python-executable "$TUNER_TYPE_ENV_PYTHON" --cache-dir /dev/null
python -m pytest -q
bash -n run_acquisition_all.sh
```

Run both mypy commands and check each exit status. See
[Ruff](RUFF_CHECKS.md) and [type checks](TYPE_CHECKS.md) for scope and settings.

After installing the package, check both entry points from outside the checkout:

```bash
validation_dir="$(mktemp -d)"
(cd "$validation_dir" && openqcd-gp-tuner --help && openqcd-gp-tuner-slurm --help)
```

For campaign changes, generate scripts using a local configuration as described
in the [campaign guide](../README.md#sequential-slurm-campaigns), inspect them,
and run `bash -n` on the generated job scripts without submitting jobs.
ShellCheck is advisory; review its findings separately.

## Release checks

Ruff, both mypy passes, pytest, source build/install, installed CLI checks and
maintained/generated Bash syntax checks must pass. Also run the
[secret scan](SECRET_CHECKS.md) and [dependency audits](DEPENDENCY_AUDIT.md) on
the selected source. Incomplete or skipped checks are not passing results.

The tests cover parsing, timing validity, input/global-header rendering and local
campaign-script handling. Real scheduler execution and solver correctness need
their respective execution environments and checks.

## GitHub Actions

The Python-validation workflow runs on pushes and pull requests. Open the
repository's **Actions** tab, choose a run and expand a failed step to inspect
its output. ShellCheck runs as an advisory step. Repository branch rules control
whether check results are required before merging.
