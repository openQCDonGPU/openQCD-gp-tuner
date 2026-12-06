<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Dependency audits

Audit runtime dependencies and Python test/check tools separately before release.
Both audits must complete without reported vulnerabilities. Investigate findings
and incomplete coverage rather than treating skipped packages or tool errors as
a clean result.

## Run an audit

Use Python 3.12 and run from the repository root:

```bash
python3.12 -I -B scripts/audit_dependencies.py \
  --project /path/to/source \
  --output /path/to/audit-results/dependency-audit.json
```

Keep the output outside the source directory. The helper creates temporary
source copies and isolated environments; it does not install into the active
checkout. It downloads tools and dependencies and queries the PyPI advisory
service. No automatic dependency fixes or ignored vulnerability IDs are applied.

## Audit inputs

[dependency-audit-tools.txt](dependency-audit-tools.txt) pins the direct check
tools. [dependency-audit-runtime-constraints.txt](dependency-audit-runtime-constraints.txt)
constrains scientific dependencies for the audit. Application minimum versions
remain in `pyproject.toml`.

The helper supports the setuptools layout containing `pyproject.toml`,
`README.md` and `src/`. It audits resolved third-party packages and the packaging
tools in both environments. The local project distribution is excluded from PyPI
advisory lookup. Resolved package versions must match the audit reports; skipped
or missing packages invalidate coverage.

## Results

| Exit status | Meaning |
| --- | --- |
| 0 | Both audits completed without reported vulnerabilities |
| 1 | Vulnerabilities reported |
| 2 | Setup, tool or coverage error |

The JSON result records the check time, environment, resolved package versions,
vulnerability IDs and available fix versions. It omits raw installer output and
absolute source paths. A clean audit is a dated check against known advisories;
it does not replace source tests or guarantee absence of vulnerabilities.

## GitHub Actions

The dependency-audit workflow runs on pushes and pull requests. Pull requests use
the base branch's audit helper and recipe files against the proposed source.
Inspect the audit output in the job log and review policy changes with the code.
