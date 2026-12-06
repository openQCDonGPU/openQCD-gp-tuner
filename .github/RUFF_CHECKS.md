<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Python formatting and lint

Use Ruff **0.17.0**, pinned in
[dependency-audit-tools.txt](dependency-audit-tools.txt). From the repository root:

```sh
ruff check --no-cache --no-fix --config ruff.toml .
ruff format --no-cache --check --config ruff.toml .
```

Both commands must pass before release. To inspect formatting changes without
editing files:

```sh
ruff format --no-cache --diff --config ruff.toml .
```

## Scope and configuration

`ruff.toml` selects Python files under `src/`, `tests/` and `scripts/`. It honors
Git ignore rules and excludes `work/` and `release/`. List the selected files with:

```sh
ruff check --no-cache --config ruff.toml --show-files .
```

The target syntax is Python 3.10. Formatting uses 88 columns, four-space indents
and double quotes. The lint rules cover `E4`, `E7`, `E9`, `F` and `I`, including
import placement, selected statement checks, undefined/unused names and import
sorting. Line length is a formatting preference rather than a separate E501 rule.

Review fixes before applying them, then run the relevant tests. Formatting and
lint checks do not verify numerical behavior.

See the [Ruff configuration reference](https://docs.astral.sh/ruff/configuration/)
for configuration details.
