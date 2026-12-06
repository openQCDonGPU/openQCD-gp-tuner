# Contributing to openQCD GP Tuner

Report bugs and propose changes through the
[issues](https://github.com/openQCDonGPU/openQCD-gp-tuner/issues) and
[pull requests](https://github.com/openQCDonGPU/openQCD-gp-tuner/pulls) pages.
For a substantial change, open an issue first to discuss the scope and approach.

## Report a problem

Include the release tag or commit, relevant build and runtime settings, expected
and observed behavior, and a small reproducible example where possible. Attach
logs and input parameters that can be shared publicly. Omit credentials and
private datasets; contact the maintainers directly for sensitive reports.

## Propose a change

1. Fork the repository and create a branch for the change.
2. Keep the patch focused, update relevant documentation and add regression
   coverage when fixing a recurring bug.
3. Run the relevant checks and include their results in the pull request.
4. Describe the problem, resulting behavior and any compatibility implications.

Preserve copyright and licence notices. Identify the origin and licence of any
third-party material included in a contribution.

## Validation

Run the [Python checks](.github/PYTHON_VALIDATION.md) and tests relevant to the
change, including parsing, input/header rendering and generated-script checks.
Generate campaign scripts without submitting jobs during local testing.

Keep optimizer behavior separate from solver correctness: tuning uses solver
outputs and failure flags. Describe the input/log format used when changing the
interface to the GPU code.

## Review and releases

Maintainers review contributions publicly, integrate accepted changes into
private development and validate them there. Accepted changes appear in a later
source snapshot, with contributor attribution and a reference to the original
pull request. The pull request is closed with a link to the release containing
it; acceptance does not imply immediate publication.

Published snapshots are fixed. Corrections are delivered in a new version, with
fixes targeting the current stable release. See [CHANGELOG.md](CHANGELOG.md) for
release changes and [CREDITS.md](CREDITS.md) for contributor recognition.
