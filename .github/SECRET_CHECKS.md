<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Secret checks

Use Gitleaks **8.30.1** to scan current source files before submitting changes or
preparing a release. Obtain the executable for your platform from the
[Gitleaks release page](https://github.com/gitleaks/gitleaks/releases/tag/v8.30.1)
and verify its checksum. The helper requires this version.

## Scan a checkout

Run from the repository root:

```bash
python3 scripts/check_secrets.py --repository . --gitleaks /path/to/gitleaks
```

The scan includes tracked files and nonignored untracked files, using their
current working-tree contents. It includes unstaged edits and omits deleted
files. It does not inspect Git history or change the source or index.

## Scan release contents

To scan an extracted source directory:

```bash
python3 scripts/check_secrets.py --snapshot /path/to/source --gitleaks /path/to/gitleaks
```

Snapshot mode includes all regular files, including files ignored in a checkout.
Remove Git metadata and resolve symlinks or other nonregular files before
scanning. Scan extracted contents: nested archives and encoded payloads are not
recursively unpacked or decoded.

## Interpret the result

| Exit status | Meaning |
| --- | --- |
| 0 | Completed scan without findings |
| 1 | Potential secrets found |
| 2 | Invalid input, missing tools or incomplete scan |

The JSON summary contains file counts and finding locations without matched
secret values. A clean scan does not establish that all sensitive data formats
are detectable. Review the selected files as well as the scanner result.

Investigate findings privately. Remove exposed credentials, revoke or rotate
them where needed, and contact the maintainers without posting secret values in
an issue. False-positive exceptions belong in the reviewed detector configuration;
inline allow comments and local ignore fingerprints do not bypass the check.

## GitHub Actions

The secret-check workflow scans current source on pushes and pull requests.
For a pull request it uses the base branch's helper and detector policy against
the proposed source. Scan summaries appear in the job log; raw matched values
are not printed or uploaded as artifacts.
