<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Type checks

Use mypy **2.4.0**, pinned in
[dependency-audit-tools.txt](dependency-audit-tools.txt). Activate an environment
containing the application dependencies and check tools, then run from the
repository root:

```sh
TUNER_TYPE_ENV_PYTHON="$(command -v python)"
mypy --config-file mypy.ini --python-executable "$TUNER_TYPE_ENV_PYTHON" --cache-dir /dev/null
mypy --config-file mypy-helpers.ini --python-executable "$TUNER_TYPE_ENV_PYTHON" --cache-dir /dev/null
```

Both commands must pass. The POSIX examples discard caches; use a disposable
cache directory if `/dev/null` is unsuitable for your platform.

## Scope

`mypy.ini` checks the package, tests and Slurm CLI wrapper against Python 3.10
syntax. `mypy-helpers.ini` checks the secret-scan and dependency-audit helpers
against Python 3.12. Use the Python 3.12 tools environment for the complete
procedure; the package's Python requirement remains 3.10 or later.

The configurations check inside unannotated functions and report unused ignores,
redundant casts and error codes. Existing unannotated values and `Any` limit the
available type information; these are not strict-mode configurations.

The four untyped imports `sklearn.exceptions`, `sklearn.gaussian_process`,
`sklearn.gaussian_process.kernels` and `sklearn.preprocessing` are skipped.
Their APIs contribute untyped values. Project code remains checked; typed
dependencies such as NumPy remain available to the checker.

Type checks do not replace runtime tests. See
[Python validation](PYTHON_VALIDATION.md) for the full procedure and the
[mypy configuration reference](https://mypy.readthedocs.io/en/stable/config_file.html)
for checker settings.
