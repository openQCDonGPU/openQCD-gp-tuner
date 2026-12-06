<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Supported solver input and log formats

The 1.0.0 tuner supports the text interface illustrated by
[input_template.in](examples/input_template.in) and the solver-log examples in
[parser tests](tests/test_parser.py). Compatibility is determined by the fields
and formats below. A matching solver/tuner version number alone is insufficient.

## Parameters and rendering

The input renderer recognizes these section/key pairs:

| Input section | Keys |
| --- | --- |
| `[SAP]` | `bs`, `isolv`, `nmr`, `ncy` |
| `[Deflation subspace]` | `bs`, `Ns` |
| `[Deflation subspace generation]` | `kappa`, `mu`, `ninv`, `nmr`, `ncy` |
| `[Deflation projection]` | `nkv`, `nmx`, `res`, `nmx_gcr`, `res_gcr` |
| `[GCR]` | `mu`, `eoflg`, `nkv`, `nmx`, `istop`, `res` |

Use a complete template containing the sections/keys supplied by the search space.
Recognized assignments are replaced; other lines are retained. If renderable
values are absent from the template, the implementation appends generated
sections, which may duplicate an existing section. Inspect the resulting input
instead of relying on that fallback to repair an incomplete template. A replaced
assignment is formatted again; its previous inline comment is not retained.
Floating-point output uses eight significant digits. Review this precision for
the selected problem; the renderer is not a lossless text editor.

Optional header rendering replaces existing object-like geometry definitions
`NPROC*`, `NPROC*_BLK`, `L*`, `L*_TRD`, and candidate macros `SAPBS*`, `DFLBS*`,
`Ns_GPU`. It does not insert missing definitions. Geometry is read from the header
template when available, with search-space context as fallback. Header reading
evaluates a limited set of integer expressions; it is not a C preprocessor and
does not evaluate conditional branches or follow includes. Supply a header with
unambiguous effective definitions matching the compiled build.

## Solver logs

The parameter parser recognizes these printed section headings, optionally with
a trailing colon: `SAP parameters`, `Deflation subspace`, `Deflation subspace
generation`, `Deflation projection`, `GCR parameters`. Assignments may use `key =
value` or whitespace separation; block tuples are whitespace-separated integers.
Section and metric matching is case-sensitive. Blank lines end a parsed section.
Bracketed input sections are also recognized for early-failure observations.

The preferred timing is the second numeric field of a line beginning `time`:

```text
time 1.372067e-01 4.297889e+00
```

If no such timing is parsed, `Average time = <seconds> sec` is used. Recognized
numbers use decimal/exponential notation with `e` or `E`; Fortran `D` exponents,
localized decimal commas and arbitrary alternate labels are unsupported.
Repeated fields overwrite earlier values, so multiple timing lines produce the
last parsed timing rather than a computed average. Keep one observation per file
and split multi-run logs before ingestion. Explicit `ifail` values accumulate.

Observed fixed context includes printed geometry/process/thread information and
`kappa[0]`, `isw`, `csw`. The CLI rejects a value that is present in both the log
and active search-space context but differs. Missing context is skipped; absent
fields are not proof that two campaigns match. Verify physical parameters,
boundaries, build options and configuration identity yourself, and keep separate
observation databases for different problems/build profiles. Missing tunable
parameters also need review before fitting or suggesting candidates.

## Failures and stderr

Use the solver's convergence check and failure flags. Successful measurements
must have a finite positive timing, no recognized runtime/OOM/failure marker,
and zero recorded `ifail` values. Residual fields are diagnostic; the tuner adds
no independent residual threshold. Missing failure metadata is not reconstructed.

Supply associated stderr with `--mpi-err`, or use `--auto-mpi-err` only when each
log directory has exactly one matching file. Recognized `cudaCheck:`, program-aborted and `srun: error:` markers set failure
fields. Other matching stderr, including standalone killed/segmentation-fault
text, is retained as actionable evidence but does not itself necessarily set
the failure flags. Unknown stderr is counted; this is not a universal failure
detector. The known inactive persistent-request cleanup
notice is ignored. Retain original logs/stderr privately for diagnosis.

Early failures can be recorded from rendered bracketed input sections plus error
text when no normal solver log is produced. Keep run-time failures as penalty
observations. Compilation failures are a different category; review and remove
them with the documented `prune-compile-failures` command before model fitting.
Input/log compatibility does not replace solver validation or guarantee a memory
model for a particular allocation scheme. Configure build paths, resources,
launcher and model coefficients for the target installation.
