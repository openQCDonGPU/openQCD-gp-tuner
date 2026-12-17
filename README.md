# openQCD GP Tuner

A Gaussian-process optimizer for fixed-geometry openQCD GPU solver runs. It
suggests solver parameters from measured runtimes, renders input files and
presents the observations in a standalone dashboard.

[Citation](#citation-and-credits) ·
[Releases](https://github.com/openQCDonGPU/openQCD-gp-tuner/releases) ·
[Issues](https://github.com/openQCDonGPU/openQCD-gp-tuner/issues) ·
[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## Installation

Use Python 3.10 or later. Clone the repository, or extract a source snapshot and
run the installation commands from its root:

```bash
git clone https://github.com/openQCDonGPU/openQCD-gp-tuner.git
cd openQCD-gp-tuner
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
openqcd-gp-tuner --help
```

With dependencies installed, the module can also be run from the checkout:

```bash
PYTHONPATH=src python -m openqcd_gp_tuner --help
```

## Configure a search

Copy the files in `examples/` and adapt the geometry, physics parameters,
resource limits and build/run commands to your solver build. Use `--global-h`
to read its compiled geometry. Keep separate observation databases for
incompatible fixed contexts.

The optimizer uses finite positive timings and solver/runtime failure flags.
Residual values are diagnostic; convergence acceptance comes from the solver.

## Basic Workflow

Parse one or more completed openQCD output logs:

```bash
PYTHONPATH=src python -m openqcd_gp_tuner parse-log \
  /path/to/openqcd-output.log \
  --space examples/search_space.json \
  --global-h examples/global.h.template \
  --db work/observations.jsonl
```

If a run has an associated `mpi-err.*` file, pass it during acquisition. Repeat `--mpi-err` once per log when parsing several logs, or use `--auto-mpi-err` when each log directory contains exactly one matching file. Use `--replace-existing` when re-parsing a run to add stderr evidence to an existing observation:

```bash
PYTHONPATH=src python -m openqcd_gp_tuner parse-log \
  /path/to/solver.log \
  --mpi-err /path/to/solver.stderr \
  --space examples/search_space.json \
  --global-h examples/global.h.template \
  --db work/observations.jsonl \
  --replace-existing
```

Remove compilation-failure records before fitting the model. The command removes records whose attached error source is `compile.log` or whose stored metadata explicitly reports a make/compile failure. CUDA out-of-memory and other run-time failures are kept:

```bash
PYTHONPATH=src python -m openqcd_gp_tuner prune-compile-failures \
  --db work/observations.jsonl
```

Ask for the next candidate:

```bash
PYTHONPATH=src python -m openqcd_gp_tuner suggest \
  --space examples/search_space.json \
  --global-h examples/global.h.template \
  --db work/observations.jsonl \
  --out work/next_candidate.json \
  --seed 7
```

Render the parameter sections for the next input file:

```bash
PYTHONPATH=src python -m openqcd_gp_tuner render \
  work/next_candidate.json \
  --space examples/search_space.json \
  --template examples/input_template.in \
  --out work/next_input.in \
  --global-template examples/global.h.template \
  --global-out work/global.h
```

Write a standalone dashboard:

```bash
PYTHONPATH=src python -m openqcd_gp_tuner dashboard \
  --space examples/search_space.json \
  --global-h examples/global.h.template \
  --db work/observations.jsonl \
  --candidate work/next_candidate.json \
  --out work/dashboard.html
```

For the first few measurements, the tool intentionally explores the search space. After enough observations are present, it fits a Gaussian-process surrogate and maximizes expected improvement for the next suggestion.

The default search space adds two soft performance priors for the SAP block grid and the deflation-subspace block grid. The GP receives derived features for each block tuple, including log block volume and maximum block extent, and the acquisition score applies a smooth penalty when `prod(bs)` grows beyond the baseline volume. This is deliberately not a hard constraint: large block choices remain legal candidates unless they violate implementation constraints. Adjust `acquisition_prior.block_volume_penalties[*].weight` to make this prior weaker or stronger.

The example search space includes configurable block-volume, workspace-memory
and little-operator limits. These are example resource policies, not universal
mathematical bounds or guarantees that a candidate will fit on a device. Review
`constraints`, parameter ranges and acquisition priors for each target build and
available memory before starting a campaign. `--global-h` updates geometry; it
does not infer allocator behavior or choose a device-memory budget.

The optional `openqcd_dflsapgcr_gpu_memory_gib_le` model estimates full-lattice
allocations. Its pool-sharing, precision and field-count options must describe
the selected build. The `openqcd_little_operator_entries_le` model bounds
`DFLVOLUME * Ns^2`, with its storage coefficient and limit supplied in the JSON.
For a different allocation scheme, adapt these options or replace the optional
model constraint after defining an appropriate resource policy. The tuner does
not inspect a binary to establish those assumptions.

### Memory Model Formula

The dashboard value called tracked GPU memory is a deterministic diagnostic
defined by the search-space constraints. It estimates the configured spinor
workspaces, persistent modes, field tensor and little-operator storage. It is not
a complete allocation census or a measured peak-memory result. The formula below
documents this optional model; enable it only with assumptions appropriate to
the selected build.

For a candidate, define

```text
V              = L0 * L1 * L2 * L3
B_spinor       = V * single_spinor_bytes_per_site
Ns             = deflation_subspace.Ns
k              = gcr.nkv
SAPVOL         = sap.bs[0] * sap.bs[1] * sap.bs[2] * sap.bs[3]
DFLBVOL        = deflation_subspace.bs[0] * ... * deflation_subspace.bs[3]
DFLVOLUME      = V / DFLBVOL
```

`single_spinor_bytes_per_site` defaults to `96` when omitted. Supply the correct
storage coefficient for the modeled fields. Geometry and coefficients remain
configuration inputs; no particular local volume or memory capacity is required.

The SAP temporary field count is

```text
sap_tmp = 2  if SAPVOL > 256 and (sap.isolv == 0 or SAPVOL > 512)
sap_tmp = 1  otherwise
```

With `wsd_uses_ws_gpu = true`, the workspace field count is

```text
persistent_wsd = 2 * persistent_wsd_fields
awblk_tmp      = 4  if the double_aw model option is true
awblk_tmp      = 2  otherwise

peak_modes  = persistent_wsd + Ns + max(3 + sap_tmp, awblk_tmp)
peak_solver = persistent_wsd + 2 + 2 + (2 * k + 1) + 3 + sap_tmp

workspace_fields = max(peak_modes, peak_solver) + workspace_margin_fields
```

Without `wsd_uses_ws_gpu`, the fallback model is

```text
workspace_fields = Ns + max(2 * k, Ns) + separate_pool_margin_fields
```

The full-lattice estimate is then

```text
mode_fields    = Ns     if include_dfl_mode_spinors is true, else 0
ftensor_fields = 4.5    if include_ftensor is true, else 0
major_fields   = workspace_fields + mode_fields + ftensor_fields

full_lattice_gpu_memory_gib_estimate =
    major_fields * B_spinor / 1024^3 + extra_gib
```

The little-operator estimate is

```text
little_operator_entries =
    DFLVOLUME * Ns^2

little_operator_gpu_memory_gib_estimate =
    little_operator_entries * estimated_bytes_per_entry / 1024^3
```

`estimated_bytes_per_entry` and the entry limit are profile settings. Verify
them against the target build instead of treating the example values as a
hardware-independent allocation guarantee.

Finally,

```text
tracked_gpu_memory_gib_estimate =
    full_lattice_gpu_memory_gib_estimate
  + little_operator_gpu_memory_gib_estimate
```

Validity is checked with the component limits, not with the displayed tracked
sum: `full_lattice_gpu_memory_gib_estimate <= max_gib` and
`little_operator_entries <= max`. The empirical OOM guard can add stricter
frontiers learned from stderr-confirmed CUDA out-of-memory observations.

When parsed `mpi-err` files contain CUDA out-of-memory evidence, `suggest` adds an empirical memory guard on top of the static constraints. The guard is sourced from stderr-confirmed OOM observations and rejects candidates at or above the observed failed memory frontier using the recorded OOM evidence.

The default candidate pool for `suggest` is `2000`. Increase `--n-candidates` only when the command remains fast enough on the current search space.

The render command updates the complete template in `examples/input_template.in`, preserving run metadata, configuration I/O, lattice parameters, fixed GCR fields, and boundary conditions while replacing the tuned solver sections. When `--global-template` and `--global-out` are supplied, it also renders `global.h`: fixed geometry macros `NPROC*`, `NPROC*_BLK`, `L*`, and `L*_TRD` are inferred from the supplied `global.h` template, while candidate-dependent macros `SAPBS*`, `DFLBS*`, and `Ns_GPU` come from the candidate.

## Solver interface compatibility

See [supported input and log formats](FORMAT_COMPATIBILITY.md) before ingesting
logs or adapting a template. It describes recognized fields, repeated/missing
values, rendering precision and header-parser limits. Keep the problem and build
profile consistent within an observation database.

## Fixed Geometry from global.h

The search space is intended to be reusable across fixed-size campaigns. Pass `--global-h /path/to/global.h` to `parse-log`, `suggest`, `render`, and `dashboard` when the compiled geometry differs from the JSON example. The loader evaluates simple integer `#define` expressions and infers:

- `mpi_process_grid` from `NPROC0..NPROC3`
- `process_block_size` from `NPROC0_BLK..NPROC3_BLK`
- `local_lattice` from `L0..L3`
- `thread_local_lattice` from `L0_TRD..L3_TRD`
- `global_lattice` as `local_lattice * mpi_process_grid`
- `openmp_threads` from `NTHREAD`, or from `prod(local_lattice) / prod(thread_local_lattice)` when `NTHREAD` is not present

The inferred local lattice is used immediately when sampling block tuples with `require_divides_local_lattice`, and by the GPU-memory and little-operator diagnostics. The parser still rejects observations whose openQCD output reports a fixed context that disagrees with the active search space, when those fields are present. Missing context is not checked; keep separate
JSONL databases for different campaigns and verify the unreported context.

`isw` is part of the fixed context, not a tunable parameter. The default campaign expects `isw = 0`; parsed logs with a different `isw` are rejected so they are not mixed into the same optimization history.

## Sequential Slurm Campaigns

The Slurm helper writes one batch script per optimization step and, when requested, submits them as a dependency chain. Each job waits for the previous job, asks the tuner for exactly one candidate using the current observation database, renders the input file and `global.h`, installs them into the openQCD work tree, recompiles, runs, parses the produced openQCD log plus captured `mpi-err`, and refreshes the dashboard.

Start with a local copy of the generic configuration:

```bash
mkdir -p work
cp examples/slurm_campaign.json work/slurm_campaign.json
```

Configure these fields before submitting anything:

- `tuner.project_dir`: location of this tuner checkout, relative to the campaign
  JSON directory or absolute. The example uses `..`, so a copy under `work/`
  resolves to the checkout root.
- `tuner.python` and `tuner.setup_commands`: the interpreter and environment
  setup available inside a batch job. The example uses `python` and no setup
  commands; use an installed environment or provide your own activation command.
- `openqcd.work_dir`: the solver build/run directory. The example sibling path
  `../solver-workdir` is a placeholder to replace with the actual location.
- `openqcd.global_h_target`: the header consumed by that build. Resolve relative
  paths from `openqcd.work_dir`; do not assume that every build uses the same
  source-tree layout. Point it to the correct header before running a campaign.
- `openqcd.executable`, `input_target` and `openqcd_log`: the program and files
  used by the compatible solver input/log protocol.
- `openqcd.compile_command`, `pre_compile_commands` and `run_command`: commands
  appropriate to the target build and launcher. The example uses `make` and
  `srun`; replace them as needed. No compiler prefixes, module names, architecture
  target, GPU binding or MPI tuning are imposed by the example.
- `slurm.directives`: resource allocation, account/partition and wall time for
  the target scheduler. The illustrative task count matches the example process
  grid; update both together. Request accelerator resources using the local
  scheduler policy before submission.
- `environment.variables` and `environment.setup_commands`: optional user-owned
  environment settings; both are empty in the example.
- `tuner.space`, `input_template` and `global_template`: a consistent problem
  profile. Supply user-owned configuration data through the input template;
  do not treat bundled configuration paths as available datasets.

Environment setup and pre-compile commands are shell strings evaluated in the
job. Keep them in local configuration, review their quoting and avoid copying
private paths or credentials into shared examples. Pre-compile output is
recorded in the step's compile log. If no compilation is needed, set
`compile_command` to an empty string.

Generate and inspect scripts without submitting:

```bash
python scripts/slurm_tuning_campaign.py work/slurm_campaign.json --steps 2
```

After reviewing paths, geometry, resources and commands, explicitly submit:

```bash
python scripts/slurm_tuning_campaign.py work/slurm_campaign.json --steps 2 --submit
```

The default example dependency mode is `afterok`. The generated jobs exit successfully after parsed run-time failures when `fail_on_run_error` is `false`, so CUDA out-of-memory observations still allow the chain to continue. Infrastructure failures such as failed suggestion, failed parsing, or failed compilation stop the chain. Step artifacts are written under `campaign_dir/step_0001`, `step_0002`, and so on.

Generated jobs require Bash on the compute nodes. Set up the Python interpreter
and application environment in the campaign configuration.

If the executable aborts before writing its normal `check_dflsapgcr.log`, the job creates `input_plus_error.log` from the rendered input and the failure status. The parser understands these bracketed input sections, so early failures are retained as invalid observations instead of disappearing from the acquisition history.

## Dashboard

The dashboard is a self-contained HTML file. It shows measured solve time, best-so-far convergence, estimated tracked GPU memory, the current candidate, selected parameter trajectories, parameter-vs-objective scatter plots, and a run table with validity, memory diagnostics, input previews, and residual/check fields. Hover over section titles, axes, table headers, parameter names, summary values, or memory diagnostics to see short explanations of the displayed variables. Cartesian SVG plots support mouse-wheel axis zoom, drag pan, and double-click reset; axes and tick labels are redrawn from the active data domains.

The summary panel highlights the lowest-memory successful run among all runs whose solve time is within +5% of the best successful solve time. The convergence plot also highlights the fastest successful runtime and draws a ring around the low-memory near-best run. It includes a Search Sequence view with a play button and step slider over the acquisition history. The sequence view uses interpretable axes first: a runtime-vs-tracked-memory path with best and +5% timing lines, plus a parameter matrix showing how the concrete knobs and memory diagnostics changed run by run. PCA coordinates of the normalized encoded search space are still kept in the JSON payload as secondary debugging context, but they are not the main visual.

Once enough observations exist, the dashboard also adds a GP Model View. This includes predicted-vs-measured calibration, a local direction-importance table around the best observed minimum, posterior projections with two-sigma uncertainty bands, expected-improvement projections, and a memory-frontier plot with stderr-confirmed empirical OOM guard lines. The posterior projection plots are candidate-pool summaries over the high-dimensional search space, while the local direction table perturbs one tunable direction at a time around the current best successful run.

The dashboard reports measured timing evidence from parsed logs. Candidate predictions are shown only when the GP acquisition step has enough observations to fit a model.
Aborted CUDA logs without solver timing are kept as invalid observations; the optimizer assigns them a conservative high pseudo-objective, while the dashboard displays them as no-timing invalid runs.
Scikit-learn GP convergence warnings are captured as model diagnostics instead of being printed during normal `suggest` or `dashboard` runs. A large number of length-scale upper-bound warnings usually means the current data do not identify those encoded directions strongly.

## Objective and Validity

The default objective is the precise solver timing line:

```text
time <kappa-like-field> <solve_time_sec>
```

If that line is unavailable, the parser falls back to:

```text
Average time = <seconds> sec (w/o preparatory steps)
```

A run is considered successful when its selected timing is convertible to a
finite, strictly positive number, it has no recorded OOM/runtime/solver failure,
and all recorded `ifail` values are zero. The tuner relies on the solver's
convergence check and failure flags; it does not enforce another residual
threshold. Missing failure metadata is not independently reconstructed.

Invalid observations with usable parameters are retained as penalty data. A
failed run with a valid timing keeps the existing multiplicative penalty.
Missing, malformed, zero, negative or nonfinite timings use the optimizer's
fallback penalty and cannot rank as fast measurements. Raw records remain
available for review.

## Physics parameters

By default, `deflation_subspace_generation.kappa` is fixed in `examples/search_space.json`, because changing it can change the mathematical problem being solved. To tune it anyway, move it from `fixed_parameters` into `parameters` and give it a numerical range.

Keep the physical problem and solver acceptance criteria fixed when comparing
performance. Use the solver's validation checks for numerical correctness.

## Licence

See [LICENSING.md](LICENSING.md) for the project licence and its scope, and
[LICENSE.md](LICENSE.md) for the GPL text. Individual notices and dependency
licences remain applicable.

## Contributing and support

Use [issues](https://github.com/openQCDonGPU/openQCD-gp-tuner/issues) for bug
reports and questions. Include the tuner version, solver input/log format and a
small reproducible example. See [CONTRIBUTING.md](CONTRIBUTING.md) for pull
requests and [Python validation](.github/PYTHON_VALIDATION.md) for local checks.
Contact the maintainers directly for sensitive reports.

## Citation and credits

The accompanying port paper is

> Rago, A., & Schaefer, S. (2026). *Porting openQCD to GPU architectures.*
> arXiv:2612.26406. https://arxiv.org/abs/2612.26406
>
> Rago, A., & Schaefer, S. (2026). *openQCD GP Tuner (Version 1.0.0)*
> [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24935866

For scientific work, cite the paper above and the archived software
version. Record the release tag or commit in reproducibility information.

Software authors are Antonio Rago and Stefan Schaefer. See
[CREDITS.md](CREDITS.md) and [CHANGELOG.md](CHANGELOG.md) for attribution and
release changes.

## Releases

Source snapshots are distributed through the
[release page](https://github.com/openQCDonGPU/openQCD-gp-tuner/releases).
Accepted contributions are integrated and validated in development, then
included in a later snapshot. Published snapshots are fixed; corrections are
delivered in a new version.
