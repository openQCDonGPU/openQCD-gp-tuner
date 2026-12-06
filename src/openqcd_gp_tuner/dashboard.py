"""Build the self-contained dashboard for openQCD tuning observations."""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import Any, cast

import numpy as np

from .model import Candidate, Observation
from .optimizer import (
    _empirical_memory_guard,
    _expected_improvement_for_minimization,
    _passes_empirical_memory_guard,
    _project_parameters,
    fit_surrogate,
)
from .render import render_input_sections
from .space import SearchSpace, canonical_key

_GP_PROJECTION_FEATURES = (
    ("tracked_gpu_memory_gib_estimate", "tracked memory estimate (GiB)"),
    ("little_operator_entries", "little-operator entries"),
    ("deflation_subspace.Ns", "deflation Ns"),
    ("gcr.nkv", "GCR nkv"),
    ("deflation_projection.nkv", "deflation projection nkv"),
    ("sap.bs_volume", "SAP block volume"),
    ("deflation_subspace.bs_volume", "deflation block volume"),
)

_SEQUENCE_MATRIX_FEATURES = (
    ("solve_time_sec", "solve time", "metric", "solve_time_sec", False),
    (
        "tracked_gpu_memory_gib_estimate",
        "tracked memory",
        "diagnostic",
        "tracked_gpu_memory_gib_estimate",
        False,
    ),
    (
        "little_operator_entries",
        "little entries",
        "diagnostic",
        "little_operator_entries",
        True,
    ),
    ("sap.bs_volume", "SAP block volume", "derived", "sap.bs", True),
    (
        "deflation_subspace.bs_volume",
        "deflation block volume",
        "derived",
        "deflation_subspace.bs",
        True,
    ),
    ("deflation_subspace.Ns", "Ns", "parameter", "deflation_subspace.Ns", False),
    ("gcr.nkv", "GCR nkv", "parameter", "gcr.nkv", False),
    (
        "deflation_projection.nkv",
        "projection nkv",
        "parameter",
        "deflation_projection.nkv",
        False,
    ),
    (
        "deflation_subspace_generation.ninv",
        "ninv",
        "parameter",
        "deflation_subspace_generation.ninv",
        False,
    ),
    ("sap.nmr", "SAP nmr", "parameter", "sap.nmr", False),
    ("sap.ncy", "SAP ncy", "parameter", "sap.ncy", False),
    (
        "deflation_projection.res",
        "projection res",
        "parameter",
        "deflation_projection.res",
        True,
    ),
    (
        "deflation_projection.res_gcr",
        "projection res_gcr",
        "parameter",
        "deflation_projection.res_gcr",
        True,
    ),
)

_EXPLANATIONS: dict[str, str] = {
    "summary.n_observations": "Number of parsed observations in the JSONL database, including invalid and no-timing aborts.",
    "summary.n_successful": "Number of observations with timing, no runtime error, solver_failed equal to zero, and zero ifail values.",
    "summary.best_solve_time_sec": "Shortest measured solve_time_sec among successful observations.",
    "summary.latest_solve_time_sec": "Measured solve_time_sec from the latest parsed observation when available.",
    "summary.relative_improvement": "Relative improvement from the first successful timed run to the best successful timed run.",
    "summary.lowest_memory_near_best": "Among successful runs within +5% of the best solve time, the one with the smallest tracked memory estimate.",
    "context.global_lattice": "Full lattice dimensions inferred from openQCD output or global.h as local_lattice times MPI process grid.",
    "context.local_lattice": "Per-MPI-rank lattice dimensions L0..L3 from global.h.",
    "context.thread_local_lattice": "Thread-local lattice dimensions L0_TRD..L3_TRD from global.h.",
    "context.mpi_process_grid": "MPI process grid NPROC0..NPROC3 from global.h.",
    "context.process_block_size": "MPI process block size NPROC0_BLK..NPROC3_BLK from global.h.",
    "context.openmp_threads": "OpenMP thread count inferred from NTHREAD or from local_lattice/thread_local_lattice volume ratio.",
    "run index": "Sequential index of the parsed observation in the JSONL database.",
    "iteration": "Sequential index of the parsed observation in the JSONL database.",
    "run_id": "Run identifier, usually the parsed log stem plus any Slurm campaign prefix.",
    "state": "Valid means the run has timing and no parsed solver/runtime failure; invalid runs are retained for learning constraints.",
    "solve time (s)": "Measured solver wall time in seconds from the openQCD timing line.",
    "solve_time_sec": "Measured solver wall time in seconds from the openQCD timing line.",
    "objective (s)": "Objective used by the optimizer: solve time for valid runs, penalized solve time for invalid timed runs.",
    "objective_sec": "Objective used by the optimizer: solve time for valid runs, penalized solve time for invalid timed runs.",
    "best_so_far_sec": "Best successful measured solve time observed up to this run index.",
    "tracked memory (GiB)": "Tracked GPU memory estimate: predictable full-lattice allocations plus little-operator storage.",
    "estimated memory (GiB)": "Tracked GPU memory estimate in GiB for each run or candidate.",
    "runtime_memory_point": "Pair of tracked memory estimate and measured solve time used in the runtime-memory path.",
    "predicted_solve_time_sec": "Candidate solve-time prediction from the GP acquisition step when a surrogate model is available.",
    "diagnostics.valid": "Whether the candidate satisfies the configured hard constraints before any empirical OOM guard.",
    "memory.tracked_estimate": "Tracked GPU memory estimate: full-lattice workspace/mode/tensor estimate plus little-operator estimate.",
    "memory.full_lattice_estimate": "Estimated full-lattice GPU allocations, mainly spinor workspace, persistent deflation modes, and field tensor.",
    "memory.little_operator_estimate": "Estimated little-operator storage derived from DFLVOLUME times Ns squared and bytes per entry.",
    "memory.little_operator_entries": "Little-operator entry count DFLVOLUME * Ns^2.",
    "memory.DFLVOLUME": "Number of deflation blocks: local lattice volume divided by deflation block volume.",
    "memory.deflation_block_volume": "Product of the four deflation block-size components DFLBS0..DFLBS3.",
    "prior_penalty": "Soft acquisition penalty applied to progressively discourage larger SAP or deflation block volumes.",
    "input": "Rendered openQCD input sections for the run or candidate.",
    "runtime_error": "Parsed runtime error evidence from the output log or associated mpi-err file.",
    "solver_status": "Parsed solver status tuple reported by openQCD.",
    "check_secondary": "Secondary parsed check value from the openQCD output, when present.",
    "table.field": "Variable or diagnostic name.",
    "table.value": "Value for the selected run, candidate, or diagnostic.",
    "local.direction": "One tunable direction varied around the current best successful measured run.",
    "local.state": "Qualitative GP classification of local sensitivity for this direction.",
    "local.importance": "Largest absolute GP-predicted objective change among valid one-step neighboring values.",
    "local.best_neighbor": "Neighboring value with the lowest GP-predicted objective around the local reference point.",
    "local.worst_neighbor": "Neighboring value with the highest GP-predicted objective around the local reference point.",
    "local.length_scale": "GP kernel length scale associated with this encoded direction; larger values indicate weaker identified variation.",
    "measured objective (s)": "Observed objective used for GP training after invalid-run penalties.",
    "GP prediction (s)": "GP posterior mean prediction for the objective, converted back to seconds.",
    "expected improvement": "Expected-improvement acquisition value for minimization, in the GP-scaled objective space.",
    "little entries": "Little-operator entry count DFLVOLUME * Ns^2.",
    "tracked memory estimate (GiB)": "Tracked GPU memory estimate used as a GP projection feature.",
    "little-operator entries": "Little-operator entry count used as a GP projection feature.",
    "deflation Ns": "Number of deflation vectors/modes per block, rendered as Ns and Ns_GPU.",
    "GCR nkv": "Dimension of the outer GCR Krylov subspace.",
    "deflation projection nkv": "Dimension of the GCR space used inside deflation projection.",
    "SAP block volume": "Product of the four SAP block-size components.",
    "deflation block volume": "Product of the four deflation-subspace block-size components.",
    "acquisition.mode": "How the candidate was selected: baseline, space-filling, or GP expected improvement.",
    "acquisition.acquisition_score": "Optimizer score used to rank sampled candidate points.",
    "acquisition.expected_improvement_scaled": "Expected-improvement value in scaled GP objective units.",
    "acquisition.predicted_solve_time_sec": "GP-predicted solve time for the selected candidate.",
    "acquisition.predicted_sigma_log": "GP posterior standard deviation in log-objective space.",
    "acquisition.prior_penalty": "Soft block-volume penalty subtracted from the acquisition score.",
    "acquisition.seed": "Random seed used for candidate sampling and acquisition evaluation.",
    "acquisition.xi": "Expected-improvement exploration offset; larger values favor exploration more strongly.",
    "sap.bs": "Four SAP block dimensions in local-lattice units; each component should divide the local lattice.",
    "sap.isolv": "SAP solver selector passed to openQCD as isolv.",
    "sap.nmr": "Number of SAP minimal-residual iterations.",
    "sap.ncy": "Number of SAP cycles.",
    "deflation_subspace.bs": "Four deflation-subspace block dimensions in local-lattice units.",
    "deflation_subspace.Ns": "Number of deflation vectors/modes per block; also rendered to global.h as Ns_GPU.",
    "deflation_subspace_generation.kappa": "Kappa used during deflation-subspace generation; fixed by default to avoid changing the physics problem.",
    "deflation_subspace_generation.mu": "Twisted-mass regulator mu used during subspace generation; fixed in the default space.",
    "deflation_subspace_generation.ninv": "Number of inverse iterations used to generate the deflation subspace.",
    "deflation_subspace_generation.nmr": "Minimal-residual iteration count used during subspace generation.",
    "deflation_subspace_generation.ncy": "Cycle count used during subspace generation.",
    "deflation_projection.nkv": "Krylov vector count used in the deflation projection solve.",
    "deflation_projection.nmx": "Maximum iterations for the deflation projection solve.",
    "deflation_projection.res": "Residual target for the deflation projection solve.",
    "deflation_projection.nmx_gcr": "Maximum GCR iterations used by the deflation projection.",
    "deflation_projection.res_gcr": "GCR residual target used by the deflation projection.",
    "gcr.mu": "Twisted-mass regulator mu for the outer GCR solve; fixed in the default space.",
    "gcr.eoflg": "Even-odd flag for the outer GCR solve; fixed in the default space.",
    "gcr.nkv": "Krylov vector count for the outer GCR solve.",
    "gcr.nmx": "Maximum iterations for the outer GCR solve.",
    "gcr.istop": "openQCD stopping-rule selector for the outer GCR solve.",
    "gcr.res": "Residual target for the outer GCR solve; fixed in the default space.",
    "sap.bs_volume": "Derived SAP block volume, product of sap.bs components.",
    "sap.bs_max": "Derived maximum component of the SAP block tuple.",
    "deflation_subspace.bs_volume": "Derived deflation block volume, product of deflation_subspace.bs components.",
    "deflation_subspace.bs_max": "Derived maximum component of the deflation block tuple.",
}


def write_dashboard(
    path: str | Path,
    space: SearchSpace,
    observations: list[Observation],
    candidates: list[Candidate] | None = None,
    invalid_penalty: float = 10.0,
) -> None:
    """Write a standalone HTML dashboard for observations and candidates."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_dashboard_html(space, observations, candidates or [], invalid_penalty),
        encoding="utf-8",
    )


def render_dashboard_html(
    space: SearchSpace,
    observations: list[Observation],
    candidates: list[Candidate],
    invalid_penalty: float = 10.0,
) -> str:
    """Render dashboard data and client-side visualizations as HTML."""
    data = dashboard_data(space, observations, candidates, invalid_penalty)
    payload = json.dumps(data, sort_keys=True)
    title = html.escape("openQCD GP Tuner Dashboard")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: light-dark(#f7f8fb, #101214);
      --surface: light-dark(#ffffff, #171a1f);
      --surface-2: light-dark(#eef1f6, #20252c);
      --text: light-dark(#17202a, #edf0f4);
      --muted: light-dark(#5c6673, #a8b0ba);
      --border: light-dark(#d5dbe5, #333b46);
      --grid: light-dark(#e2e7ef, #2a3038);
      --series-a: #177e89;
      --series-b: #c24170;
      --series-c: #d98c00;
      --series-d: #5a58b8;
      --best-runtime: #168a4a;
      --low-memory-near-best: #5a58b8;
      --bad: #b42318;
      --good: #168a4a;
      --focus: #177e89;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-size: 14px;
      line-height: 1.4;
    }}
    .app {{
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto 1fr;
    }}
    header {{
      border-bottom: 1px solid var(--border);
      background: var(--surface);
      padding: 18px clamp(16px, 4vw, 40px);
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 16px;
      align-items: center;
    }}
    h1 {{
      margin: 0;
      font-size: clamp(22px, 3vw, 34px);
      font-weight: 760;
      letter-spacing: 0;
    }}
    .context {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px 18px;
      color: var(--muted);
      justify-content: flex-end;
      max-width: 720px;
    }}
    .context span {{
      white-space: nowrap;
    }}
    main {{
      width: min(1480px, 100%);
      margin: 0 auto;
      padding: 20px clamp(14px, 3vw, 32px) 36px;
      display: grid;
      gap: 22px;
    }}
    .summary {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 1px;
      border: 1px solid var(--border);
      background: var(--border);
    }}
    .metric {{
      background: var(--surface);
      padding: 14px 16px;
      min-width: 0;
    }}
    .metric.highlight {{
      box-shadow: inset 0 3px 0 var(--series-c);
    }}
    .metric label {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 4px;
    }}
    .metric strong {{
      display: block;
      font-size: 22px;
      line-height: 1.1;
      font-variant-numeric: tabular-nums;
      overflow-wrap: anywhere;
    }}
    .metric small {{
      display: block;
      color: var(--muted);
      margin-top: 6px;
      font-size: 12px;
      line-height: 1.3;
      overflow-wrap: anywhere;
    }}
    .grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.3fr) minmax(360px, 0.7fr);
      gap: 22px;
      align-items: start;
    }}
    section {{
      min-width: 0;
      display: grid;
      gap: 12px;
    }}
    .section-title {{
      margin: 0;
      font-size: 16px;
      font-weight: 720;
      letter-spacing: 0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    .panel-title {{
      margin: 0;
      color: var(--muted);
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0;
    }}
    .plot {{
      background: var(--surface);
      border: 1px solid var(--border);
      min-height: 340px;
      padding: 12px;
    }}
    .split {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 22px;
    }}
    .control-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px 14px;
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 10px 12px;
    }}
    button {{
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 7px 12px;
      font: inherit;
      cursor: pointer;
    }}
    button:disabled {{
      color: var(--muted);
      cursor: default;
    }}
    input[type="range"] {{
      flex: 1 1 260px;
      min-width: 180px;
      accent-color: var(--focus);
    }}
    .control-value {{
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      min-width: 220px;
      text-align: right;
    }}
    select {{
      width: min(100%, 360px);
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 8px 10px;
      font: inherit;
    }}
    svg {{
      display: block;
      width: 100%;
      height: auto;
      cursor: default;
      touch-action: auto;
    }}
    svg.axis-zoom {{
      cursor: grab;
      touch-action: none;
    }}
    svg.axis-zoom.dragging {{
      cursor: grabbing;
    }}
    .axis,
    .tick text {{
      fill: var(--muted);
      font-size: 12px;
    }}
    .axis-title {{
      fill: var(--text);
      font-size: 12px;
      font-weight: 650;
    }}
    .explain,
    th[title],
    td[title],
    label[title],
    select[title] {{
      cursor: help;
    }}
    .explain {{
      text-decoration: underline dotted color-mix(in srgb, var(--muted), transparent 25%);
      text-underline-offset: 3px;
    }}
    .grid-line {{
      stroke: var(--grid);
      stroke-width: 1;
    }}
    .frame {{
      fill: none;
      stroke: var(--border);
      stroke-width: 1;
    }}
    .zoom-capture {{
      fill: transparent;
      stroke: none;
      pointer-events: all;
    }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px 16px;
      color: var(--muted);
      font-size: 12px;
    }}
    .legend span {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      min-width: 0;
    }}
    .swatch {{
      width: 12px;
      height: 3px;
      background: currentColor;
      flex: 0 0 auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--surface);
      border: 1px solid var(--border);
      font-variant-numeric: tabular-nums;
    }}
    th,
    td {{
      padding: 9px 10px;
      text-align: left;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      font-size: 12px;
      font-weight: 680;
      background: var(--surface-2);
      position: sticky;
      top: 0;
    }}
    td {{
      overflow-wrap: anywhere;
    }}
    td small {{
      display: block;
      color: var(--muted);
      margin-top: 2px;
      line-height: 1.3;
    }}
    .table-wrap {{
      max-height: 460px;
      overflow: auto;
      border-bottom: 1px solid var(--border);
    }}
    details {{
      display: grid;
      gap: 8px;
    }}
    summary {{
      color: var(--focus);
      cursor: pointer;
      font-weight: 680;
    }}
    pre {{
      margin: 8px 0 0;
      padding: 10px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 4px;
      max-width: 620px;
      max-height: 260px;
      overflow: auto;
      font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      white-space: pre;
    }}
    .memory-cell {{
      min-width: 190px;
    }}
    .memory-cell span {{
      display: block;
      white-space: nowrap;
    }}
    .memory-cell small {{
      display: block;
      color: var(--muted);
      margin-top: 2px;
      white-space: nowrap;
    }}
    .ok {{ color: var(--good); font-weight: 680; }}
    .fail {{ color: var(--bad); font-weight: 680; }}
    .state-flat {{ color: var(--good); font-weight: 720; }}
    .state-weak {{ color: var(--series-c); font-weight: 720; }}
    .state-active,
    .state-important {{ color: var(--series-b); font-weight: 720; }}
    .state-dominant {{ color: var(--bad); font-weight: 720; }}
    .state-improvement {{ color: var(--series-c); font-weight: 720; }}
    .state-undersampled,
    .state-constrained {{ color: var(--muted); font-weight: 720; }}
    .empty {{
      color: var(--muted);
      min-height: 220px;
      display: grid;
      place-items: center;
      border: 1px dashed var(--border);
      background: var(--surface);
    }}
    @media (max-width: 980px) {{
      header {{
        grid-template-columns: 1fr;
      }}
      .context {{
        justify-content: flex-start;
      }}
      .summary {{
        grid-template-columns: repeat(2, minmax(150px, 1fr));
      }}
      .grid,
      .split {{
        grid-template-columns: 1fr;
      }}
      .control-value {{
        text-align: left;
        min-width: 0;
      }}
    }}
    @media (max-width: 560px) {{
      main {{
        padding-inline: 12px;
      }}
      .summary {{
        grid-template-columns: 1fr;
      }}
      .plot {{
        min-height: 300px;
        padding: 8px;
      }}
      th,
      td {{
        padding: 8px;
      }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div>
        <h1>openQCD GP Tuner</h1>
      </div>
      <div class="context" id="context"></div>
    </header>
    <main>
      <div class="summary" id="summary"></div>
      <div class="grid">
        <section>
          <h2 class="section-title" title="Measured solve times by run index, the best successful time so far, the current candidate prediction, and highlighted best tradeoff points.">Convergence</h2>
          <div class="plot" id="convergence"></div>
          <div class="legend" id="convergence-legend"></div>
        </section>
        <section>
          <h2 class="section-title" title="The next parameter point proposed by the acquisition function, with model diagnostics and memory estimates.">Current Candidate</h2>
          <div class="table-wrap"><table id="candidate-table"></table></div>
        </section>
      </div>
      <section>
        <h2 class="section-title" title="Estimated GPU memory footprint for observed runs and candidates from the configured openQCD memory model.">Memory Estimates</h2>
        <div class="plot" id="memory"></div>
        <div class="legend" id="memory-legend"></div>
      </section>
      <section>
        <h2 class="section-title" title="Step-controlled view of how the optimizer moved through measured runtime, memory estimates, and concrete parameters.">Search Sequence</h2>
        <div class="control-row">
          <button type="button" id="evolution-play" title="Animate the measured search sequence one run at a time.">Play</button>
          <input type="range" id="evolution-step" min="1" max="1" value="1" step="1" title="Select the run index shown in the search-sequence panels.">
          <span class="control-value" id="evolution-label"></span>
        </div>
        <div class="grid">
          <section>
            <h3 class="panel-title" title="Measured solve time against estimated tracked GPU memory as the campaign progresses.">Runtime-Memory Path</h3>
            <div class="plot" id="search-evolution"></div>
            <div class="legend" id="evolution-legend"></div>
          </section>
          <section>
            <h3 class="panel-title" title="Input parameters, timing, validity, and memory diagnostics for the selected sequence step.">Selected Run</h3>
            <div class="table-wrap"><table id="evolution-table"></table></div>
          </section>
        </div>
        <section>
          <h3 class="panel-title" title="Normalized heatmap of selected parameters, derived block volumes, timing, and memory diagnostics across the run sequence.">Parameter Sequence Matrix</h3>
          <div class="plot" id="evolution-heatmap"></div>
        </section>
      </section>
      <section>
        <h2 class="section-title" title="Diagnostics from the Gaussian-process surrogate fitted to the timed observations.">GP Model View <select id="gp-feature-select" title="Choose the feature used for the one-dimensional GP projection plots."></select></h2>
        <div class="legend" id="gp-model-status"></div>
        <section>
          <h3 class="panel-title" title="One-parameter-at-a-time GP perturbations around the best measured successful run.">Local Direction Importance</h3>
          <div class="table-wrap"><table id="gp-local-directions"></table></div>
        </section>
        <div class="split">
          <section>
            <h3 class="panel-title" title="In-sample GP prediction against measured penalized objective, with uncertainty intervals.">Predicted vs Measured</h3>
            <div class="plot" id="gp-calibration"></div>
          </section>
          <section>
            <h3 class="panel-title" title="Tracked memory and little-operator size for runs and candidates, including empirical OOM guard thresholds.">Memory Frontier</h3>
            <div class="plot" id="gp-memory-frontier"></div>
          </section>
        </div>
        <div class="split">
          <section>
            <h3 class="panel-title" title="Candidate-pool GP mean and two-sigma uncertainty summarized along one selected feature.">Posterior Projection</h3>
            <div class="plot" id="gp-posterior"></div>
          </section>
          <section>
            <h3 class="panel-title" title="Expected-improvement acquisition score summarized along one selected feature.">Expected Improvement</h3>
            <div class="plot" id="gp-acquisition"></div>
          </section>
        </div>
      </section>
      <div class="split">
        <section>
          <h2 class="section-title" title="Run-index trajectory for one selected scalarized parameter.">Parameter Evolution <select id="trajectory-select" title="Choose the parameter shown in the trajectory plot."></select></h2>
          <div class="plot" id="trajectory"></div>
        </section>
        <section>
          <h2 class="section-title" title="Relationship between one selected scalarized parameter and the penalized objective.">Parameter vs Objective <select id="scatter-select" title="Choose the parameter shown against objective."></select></h2>
          <div class="plot" id="scatter"></div>
        </section>
      </div>
      <section>
        <h2 class="section-title" title="Parsed observation table with validity, timing, memory diagnostics, input previews, and error evidence.">Run History</h2>
        <div class="table-wrap"><table id="runs-table"></table></div>
      </section>
    </main>
  </div>
  <script>
    const dashboardData = {payload};

    const fmt = new Intl.NumberFormat(undefined, {{ maximumSignificantDigits: 6 }});
    const sec = value => Number.isFinite(value) ? `${{fmt.format(value)}} s` : "n/a";
    const gib = value => Number.isFinite(value) ? `${{fmt.format(value)}} GiB` : "n/a";
    const count = value => Number.isFinite(value) ? fmt.format(Math.round(value)) : "n/a";
    const percent = value => Number.isFinite(value) ? `${{fmt.format(value * 100)}}%` : "n/a";
    const scalar = value => Number.isFinite(value) ? fmt.format(value) : String(value ?? "n/a");
    const valueText = value => Array.isArray(value) ? value.join(" ") : scalar(value);
    const escapeHtml = value => String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
    const explanations = dashboardData.explanations || {{}};
    let evolutionTimer = null;

    function explain(key) {{
      if (!key) return "";
      const normalized = String(key);
      return explanations[normalized] || explanations[normalized.replace(/^acquisition\\./, "")] || "";
    }}

    function titleAttr(key) {{
      const text = explain(key);
      return text ? ` title="${{escapeHtml(text)}}"` : "";
    }}

    function fieldLabel(key, label = key) {{
      const text = explain(key);
      const cls = text ? ` class="explain"` : "";
      return `<span${{cls}}${{titleAttr(key)}}>${{escapeHtml(label)}}</span>`;
    }}

    function fieldCell(key, label = key) {{
      return `<td${{titleAttr(key)}}>${{fieldLabel(key, label)}}</td>`;
    }}

    function headerCell(key, label = key) {{
      return `<th${{titleAttr(key)}}>${{fieldLabel(key, label)}}</th>`;
    }}

    function linePath(points) {{
      return points.map((point, index) => `${{index === 0 ? "M" : "L"}}${{point[0].toFixed(2)}} ${{point[1].toFixed(2)}}`).join(" ");
    }}

    function extent(values, fallback = [0, 1]) {{
      const finite = values.filter(Number.isFinite);
      if (!finite.length) return fallback;
      let min = Math.min(...finite);
      let max = Math.max(...finite);
      if (min === max) {{
        const pad = Math.max(Math.abs(min) * 0.08, 1);
        min -= pad;
        max += pad;
      }} else {{
        const pad = (max - min) * 0.08;
        min -= pad;
        max += pad;
      }}
      return [min, max];
    }}

    function clamp01(value) {{
      if (!Number.isFinite(value)) return null;
      return Math.min(Math.max(value, 0), 1);
    }}

    function copyDomain(domain) {{
      return [Number(domain[0]), Number(domain[1])];
    }}

    function domainSpan(domain) {{
      return Math.max(domain[1] - domain[0], 1e-12);
    }}

    function inDomain(value, domain) {{
      return Number.isFinite(value) && value >= Math.min(domain[0], domain[1]) && value <= Math.max(domain[0], domain[1]);
    }}

    function clampDomain(domain, baseDomain) {{
      const baseSpan = domainSpan(baseDomain);
      let span = domainSpan(domain);
      if (span >= baseSpan) return copyDomain(baseDomain);
      span = Math.max(span, baseSpan * 0.01);
      let low = domain[0];
      let high = low + span;
      if (low < baseDomain[0]) {{
        low = baseDomain[0];
        high = low + span;
      }}
      if (high > baseDomain[1]) {{
        high = baseDomain[1];
        low = high - span;
      }}
      return [low, high];
    }}

    function heatColor(value) {{
      const t = clamp01(value);
      if (t === null) return "var(--surface-2)";
      const hue = 205 - 165 * t;
      const lightness = 82 - 38 * t;
      return `hsl(${{hue}} 68% ${{lightness}}%)`;
    }}

    function drawAxes(svg, width, height, margin, xDomain, yDomain, xLabel, yLabel) {{
      const plotW = width - margin.left - margin.right;
      const plotH = height - margin.top - margin.bottom;
      const sx = value => margin.left + ((value - xDomain[0]) / (xDomain[1] - xDomain[0])) * plotW;
      const sy = value => margin.top + plotH - ((value - yDomain[0]) / (yDomain[1] - yDomain[0])) * plotH;
      const frame = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      frame.setAttribute("class", "frame");
      frame.setAttribute("x", margin.left);
      frame.setAttribute("y", margin.top);
      frame.setAttribute("width", plotW);
      frame.setAttribute("height", plotH);
      svg.appendChild(frame);

      const clipId = `plot-clip-${{Math.random().toString(36).slice(2)}}`;
      const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
      const clip = document.createElementNS("http://www.w3.org/2000/svg", "clipPath");
      clip.setAttribute("id", clipId);
      const clipRect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      clipRect.setAttribute("x", margin.left);
      clipRect.setAttribute("y", margin.top);
      clipRect.setAttribute("width", plotW);
      clipRect.setAttribute("height", plotH);
      clip.appendChild(clipRect);
      defs.appendChild(clip);
      svg.appendChild(defs);

      const xTicks = ticks(xDomain[0], xDomain[1], width < 480 ? 4 : 6);
      const yTicks = ticks(yDomain[0], yDomain[1], 5);
      for (const tick of yTicks) {{
        const y = sy(tick);
        addLine(svg, margin.left, y, margin.left + plotW, y, "grid-line");
        addText(svg, margin.left - 8, y + 4, scalar(tick), "axis", "end");
      }}
      for (const tick of xTicks) {{
        addText(svg, sx(tick), margin.top + plotH + 20, scalar(tick), "axis", "middle");
      }}
      addText(svg, margin.left + plotW / 2, height - 10, xLabel, "axis-title", "middle", explain(xLabel));
      const label = addText(svg, 14, margin.top + plotH / 2, yLabel, "axis-title", "middle", explain(yLabel));
      label.setAttribute("transform", `rotate(-90 14 ${{margin.top + plotH / 2}})`);
      const dataLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
      dataLayer.setAttribute("clip-path", `url(#${{clipId}})`);
      svg.appendChild(dataLayer);
      return {{ sx, sy, plotW, plotH, dataLayer, xDomain, yDomain }};
    }}

    function ticks(min, max, count) {{
      if (!Number.isFinite(min) || !Number.isFinite(max) || count <= 1) return [];
      const step = (max - min) / (count - 1);
      return Array.from({{ length: count }}, (_, index) => min + step * index);
    }}

    function addLine(svg, x1, y1, x2, y2, cls) {{
      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      line.setAttribute("x1", x1);
      line.setAttribute("y1", y1);
      line.setAttribute("x2", x2);
      line.setAttribute("y2", y2);
      line.setAttribute("class", cls);
      svg.appendChild(line);
      return line;
    }}

    function addText(svg, x, y, text, cls, anchor = "start", title = "") {{
      const node = document.createElementNS("http://www.w3.org/2000/svg", "text");
      node.setAttribute("x", x);
      node.setAttribute("y", y);
      node.setAttribute("class", cls);
      node.setAttribute("text-anchor", anchor);
      node.textContent = text;
      if (title) {{
        const label = document.createElementNS("http://www.w3.org/2000/svg", "title");
        label.textContent = title;
        node.appendChild(label);
      }}
      svg.appendChild(node);
      return node;
    }}

    function addPath(svg, points, color, width = 2) {{
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", linePath(points));
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", color);
      path.setAttribute("stroke-width", width);
      path.setAttribute("stroke-linecap", "round");
      path.setAttribute("stroke-linejoin", "round");
      svg.appendChild(path);
      return path;
    }}

    function addBand(svg, upperPoints, lowerPoints, color, opacity = 0.16) {{
      const polygon = upperPoints.concat([...lowerPoints].reverse());
      if (polygon.length < 4) return null;
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", `${{linePath(polygon)}} Z`);
      path.setAttribute("fill", color);
      path.setAttribute("opacity", opacity);
      path.setAttribute("stroke", "none");
      svg.appendChild(path);
      return path;
    }}

    function addCircle(svg, x, y, color, radius = 4, title = "") {{
      const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      circle.setAttribute("cx", x);
      circle.setAttribute("cy", y);
      circle.setAttribute("r", radius);
      circle.setAttribute("fill", color);
      circle.setAttribute("stroke", "var(--surface)");
      circle.setAttribute("stroke-width", 1.5);
      if (title) {{
        const label = document.createElementNS("http://www.w3.org/2000/svg", "title");
        label.textContent = title;
        circle.appendChild(label);
      }}
      svg.appendChild(circle);
      return circle;
    }}

    function addRing(svg, x, y, color, radius = 8, title = "") {{
      const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      circle.setAttribute("cx", x);
      circle.setAttribute("cy", y);
      circle.setAttribute("r", radius);
      circle.setAttribute("fill", "none");
      circle.setAttribute("stroke", color);
      circle.setAttribute("stroke-width", 2.5);
      if (title) {{
        const label = document.createElementNS("http://www.w3.org/2000/svg", "title");
        label.textContent = title;
        circle.appendChild(label);
      }}
      svg.appendChild(circle);
      return circle;
    }}

    const AXIS_ZOOM_TITLE = "Mouse wheel rescales axes, drag pans data domains, double-click resets axes.";

    function resetSvg(svg, titleText = "openQCD dashboard plot") {{
      svg.replaceChildren();
      const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
      title.textContent = titleText;
      svg.appendChild(title);
    }}

    function newSvg(container, height = 330, titleText = "openQCD dashboard plot") {{
      container.replaceChildren();
      const width = Math.max(container.clientWidth - 24, 320);
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", `0 0 ${{width}} ${{height}}`);
      svg.setAttribute("role", "img");
      resetSvg(svg, titleText);
      container.appendChild(svg);
      return {{ svg, width, height }};
    }}

    function newCartesianPlot(container, height, xDomain, yDomain, margin, xLabel, yLabel, drawBody) {{
      const {{ svg, width, height: plotHeight }} = newSvg(container, height, AXIS_ZOOM_TITLE);
      svg.classList.add("axis-zoom");
      const baseXDomain = copyDomain(xDomain);
      const baseYDomain = copyDomain(yDomain);
      const state = {{
        xDomain: copyDomain(baseXDomain),
        yDomain: copyDomain(baseYDomain)
      }};
      const redraw = () => {{
        resetSvg(svg, AXIS_ZOOM_TITLE);
        const scales = drawAxes(svg, width, plotHeight, margin, state.xDomain, state.yDomain, xLabel, yLabel);
        drawBody(svg, scales, state);
        addZoomCapture(svg, margin, scales.plotW, scales.plotH);
      }};
      enableAxisZoom(svg, width, plotHeight, margin, baseXDomain, baseYDomain, state, redraw);
      redraw();
      return {{ svg, width, height: plotHeight, redraw }};
    }}

    function addZoomCapture(svg, margin, plotW, plotH) {{
      const capture = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      capture.setAttribute("class", "zoom-capture");
      capture.setAttribute("x", margin.left);
      capture.setAttribute("y", margin.top);
      capture.setAttribute("width", plotW);
      capture.setAttribute("height", plotH);
      svg.appendChild(capture);
      return capture;
    }}

    function enableAxisZoom(svg, width, height, margin, baseXDomain, baseYDomain, state, redraw) {{
      let drag = null;
      const plotW = Math.max(width - margin.left - margin.right, 1);
      const plotH = Math.max(height - margin.top - margin.bottom, 1);
      const pointerState = event => {{
        const rect = svg.getBoundingClientRect();
        const px = ((event.clientX - rect.left) / Math.max(rect.width, 1)) * width;
        const py = ((event.clientY - rect.top) / Math.max(rect.height, 1)) * height;
        if (px < margin.left || px > margin.left + plotW || py < margin.top || py > margin.top + plotH) {{
          return null;
        }}
        const xRatio = (px - margin.left) / plotW;
        const yRatio = (py - margin.top) / plotH;
        const x = state.xDomain[0] + xRatio * domainSpan(state.xDomain);
        const y = state.yDomain[1] - yRatio * domainSpan(state.yDomain);
        return {{ x, y, xRatio, yRatio }};
      }};
      svg.addEventListener("wheel", event => {{
        const point = pointerState(event);
        if (!point) return;
        event.preventDefault();
        const factor = event.deltaY < 0 ? 0.82 : 1.22;
        const nextXSpan = Math.max(domainSpan(baseXDomain) * 0.01, domainSpan(state.xDomain) * factor);
        const nextYSpan = Math.max(domainSpan(baseYDomain) * 0.01, domainSpan(state.yDomain) * factor);
        state.xDomain = clampDomain(
          [point.x - point.xRatio * nextXSpan, point.x + (1 - point.xRatio) * nextXSpan],
          baseXDomain
        );
        state.yDomain = clampDomain(
          [point.y - (1 - point.yRatio) * nextYSpan, point.y + point.yRatio * nextYSpan],
          baseYDomain
        );
        redraw();
      }}, {{ passive: false }});
      svg.addEventListener("pointerdown", event => {{
        if (event.button !== 0) return;
        const point = pointerState(event);
        if (!point) return;
        drag = {{
          clientX: event.clientX,
          clientY: event.clientY,
          xDomain: copyDomain(state.xDomain),
          yDomain: copyDomain(state.yDomain)
        }};
        svg.classList.add("dragging");
        svg.setPointerCapture(event.pointerId);
      }});
      svg.addEventListener("pointermove", event => {{
        if (!drag) return;
        const rect = svg.getBoundingClientRect();
        const dx = (event.clientX - drag.clientX) / Math.max(rect.width, 1) * width;
        const dy = (event.clientY - drag.clientY) / Math.max(rect.height, 1) * height;
        const dxData = dx / plotW * domainSpan(drag.xDomain);
        const dyData = dy / plotH * domainSpan(drag.yDomain);
        state.xDomain = clampDomain([drag.xDomain[0] - dxData, drag.xDomain[1] - dxData], baseXDomain);
        state.yDomain = clampDomain([drag.yDomain[0] + dyData, drag.yDomain[1] + dyData], baseYDomain);
        redraw();
      }});
      svg.addEventListener("pointerup", event => {{
        drag = null;
        svg.classList.remove("dragging");
        if (svg.hasPointerCapture(event.pointerId)) svg.releasePointerCapture(event.pointerId);
      }});
      svg.addEventListener("pointercancel", () => {{
        drag = null;
        svg.classList.remove("dragging");
      }});
      svg.addEventListener("dblclick", () => {{
        state.xDomain = copyDomain(baseXDomain);
        state.yDomain = copyDomain(baseYDomain);
        redraw();
      }});
    }}

    function renderSummary() {{
      const best = dashboardData.summary.best_solve_time_sec;
      const latest = dashboardData.summary.latest_solve_time_sec;
      const improvement = dashboardData.summary.relative_improvement;
      const lowMemory = dashboardData.summary.lowest_memory_near_best;
      const entries = [
        {{ key: "summary.n_observations", label: "Runs", value: dashboardData.summary.n_observations }},
        {{ key: "summary.n_successful", label: "Successful", value: dashboardData.summary.n_successful }},
        {{ key: "summary.best_solve_time_sec", label: "Best solve time", value: sec(best) }},
        {{ key: "summary.relative_improvement", label: "Improvement", value: Number.isFinite(improvement) ? `${{fmt.format(improvement * 100)}}%` : "n/a" }},
        {{
          key: "summary.lowest_memory_near_best",
          label: "Low-memory near best",
          value: lowMemory ? gib(lowMemory.tracked_gpu_memory_gib_estimate) : "n/a",
          detail: lowMemory
            ? `${{lowMemory.run_id}} · ${{sec(lowMemory.solve_time_sec)}} · ${{fmt.format(lowMemory.n_near_best)}} within +${{fmt.format(lowMemory.window_fraction * 100)}}%`
            : "no successful timed memory estimate",
          highlight: true
        }}
      ];
      document.getElementById("summary").replaceChildren(...entries.map(entry => {{
        const item = document.createElement("div");
        item.className = entry.highlight ? "metric highlight" : "metric";
        const label = document.createElement("label");
        label.textContent = entry.label;
        label.title = explain(entry.key);
        const strong = document.createElement("strong");
        strong.textContent = entry.value;
        if (explain(entry.key)) strong.title = explain(entry.key);
        item.append(label, strong);
        if (entry.detail) {{
          const small = document.createElement("small");
          small.textContent = entry.detail;
          item.appendChild(small);
        }}
        return item;
      }}));

      const context = dashboardData.context;
      const labels = [
        ["context.global_lattice", "Global", context.global_lattice],
        ["context.local_lattice", "Local", context.local_lattice],
        ["context.mpi_process_grid", "MPI grid", context.mpi_process_grid],
        ["context.openmp_threads", "OMP", context.openmp_threads],
        ["summary.latest_solve_time_sec", "Latest", sec(latest)]
      ];
      document.getElementById("context").replaceChildren(...labels.map(([key, label, value]) => {{
        const node = document.createElement("span");
        node.textContent = `${{label}}: ${{Array.isArray(value) ? value.join("x") : value ?? "n/a"}}`;
        node.title = explain(key);
        return node;
      }}));
    }}

    function renderConvergence() {{
      const container = document.getElementById("convergence");
      if (!dashboardData.runs.length) {{
        container.innerHTML = `<div class="empty">No runs parsed</div>`;
        return;
      }}
      const runs = dashboardData.runs;
      const candidateXs = dashboardData.candidates
        .filter(candidate => Number.isFinite(candidate.predicted_solve_time_sec))
        .map(candidate => runs.length + candidate.index);
      const x = runs.map(run => run.iteration).concat(candidateXs);
      const yValues = runs.flatMap(run => [run.solve_time_sec, run.best_so_far_sec]).filter(Number.isFinite);
      for (const candidate of dashboardData.candidates) {{
        if (Number.isFinite(candidate.predicted_solve_time_sec)) yValues.push(candidate.predicted_solve_time_sec);
      }}
      const xDomain = extent(x, [0, 1]);
      xDomain[0] = Math.min(1, xDomain[0]);
      const yDomain = extent(yValues, [0, 1]);
      const margin = {{ top: 18, right: 22, bottom: 48, left: 76 }};
      const measuredRuns = runs.filter(run => Number.isFinite(run.solve_time_sec));
      const bestRuns = runs.filter(run => Number.isFinite(run.best_so_far_sec));
      const successfulMeasuredRuns = measuredRuns.filter(run => run.successful);
      const fastestRun = successfulMeasuredRuns.reduce(
        (bestRun, run) => !bestRun || run.solve_time_sec < bestRun.solve_time_sec ? run : bestRun,
        null
      );
      const lowMemorySummary = dashboardData.summary.lowest_memory_near_best;
      const lowMemoryNearBestRun = lowMemorySummary
        ? measuredRuns.find(run => run.run_id === lowMemorySummary.run_id)
        : null;
      newCartesianPlot(container, 350, xDomain, yDomain, margin, "run index", "solve time (s)", (svg, scales) => {{
        const layer = scales.dataLayer;
        const measured = measuredRuns.map(run => [scales.sx(run.iteration), scales.sy(run.solve_time_sec)]);
        const best = bestRuns.map(run => [scales.sx(run.iteration), scales.sy(run.best_so_far_sec)]);
        addPath(layer, measured, "var(--series-a)", 2);
        addPath(layer, best, "var(--series-b)", 2.5);
        for (const run of measuredRuns) {{
          const isFastest = fastestRun && run.iteration === fastestRun.iteration;
          addCircle(
            layer,
            scales.sx(run.iteration),
            scales.sy(run.solve_time_sec),
            isFastest ? "var(--best-runtime)" : run.successful ? "var(--series-a)" : "var(--bad)",
            isFastest ? 6.5 : run.successful ? 4 : 5,
            `${{run.run_id}}: ${{sec(run.solve_time_sec)}}${{isFastest ? " (fastest measured runtime)" : ""}}`
          );
        }}
        if (lowMemoryNearBestRun) {{
          addRing(
            layer,
            scales.sx(lowMemoryNearBestRun.iteration),
            scales.sy(lowMemoryNearBestRun.solve_time_sec),
            "var(--low-memory-near-best)",
            8,
            `${{lowMemoryNearBestRun.run_id}}: lowest memory within +${{fmt.format(lowMemorySummary.window_fraction * 100)}}% of best runtime; ${{gib(lowMemorySummary.tracked_gpu_memory_gib_estimate)}}`
          );
        }}
        for (const candidate of dashboardData.candidates) {{
          if (!Number.isFinite(candidate.predicted_solve_time_sec)) continue;
          const cx = scales.sx(runs.length + candidate.index);
          const cy = scales.sy(candidate.predicted_solve_time_sec);
          addCircle(layer, cx, cy, "var(--series-c)", 6, `candidate: ${{sec(candidate.predicted_solve_time_sec)}}`);
        }}
      }});
      document.getElementById("convergence-legend").innerHTML =
        `<span style="color:var(--series-a)"><i class="swatch"></i> measured</span>` +
        `<span style="color:var(--series-b)"><i class="swatch"></i> best so far</span>` +
        (fastestRun ? `<span style="color:var(--best-runtime)"><i class="swatch"></i> fastest runtime</span>` : "") +
        (lowMemoryNearBestRun ? `<span style="color:var(--low-memory-near-best)"><i class="swatch"></i> low-memory near best</span>` : "") +
        `<span style="color:var(--series-c)"><i class="swatch"></i> candidate prediction</span>`;
    }}

    function memoryValue(item) {{
      const diagnostics = item.diagnostics || {{}};
      return Number.isFinite(diagnostics.tracked_gpu_memory_gib_estimate)
        ? diagnostics.tracked_gpu_memory_gib_estimate
        : diagnostics.full_lattice_gpu_memory_gib_estimate;
    }}

    function memoryTitle(item) {{
      const diagnostics = item.diagnostics || {{}};
      return `${{item.run_id || item.label || "candidate"}}: tracked ${{gib(diagnostics.tracked_gpu_memory_gib_estimate)}}; full ${{gib(diagnostics.full_lattice_gpu_memory_gib_estimate)}}; little ${{gib(diagnostics.little_operator_gpu_memory_gib_estimate)}}`;
    }}

    function renderMemory() {{
      const container = document.getElementById("memory");
      const runPoints = dashboardData.runs
        .map(run => ({{ ...run, memory: memoryValue(run) }}))
        .filter(run => Number.isFinite(run.memory));
      const candidatePoints = dashboardData.candidates
        .map(candidate => ({{ ...candidate, memory: memoryValue(candidate), x: dashboardData.runs.length + candidate.index }}))
        .filter(candidate => Number.isFinite(candidate.memory));
      if (!runPoints.length && !candidatePoints.length) {{
        container.innerHTML = `<div class="empty">No memory estimates</div>`;
        return;
      }}
      const xValues = runPoints.map(run => run.iteration).concat(candidatePoints.map(candidate => candidate.x));
      const yValues = runPoints.map(run => run.memory).concat(candidatePoints.map(candidate => candidate.memory));
      const limits = runPoints.concat(candidatePoints)
        .map(point => point.diagnostics?.tracked_gpu_memory_limit_gib)
        .filter(Number.isFinite);
      yValues.push(...limits);
      const xDomain = extent(xValues, [0, 1]);
      xDomain[0] = Math.min(1, xDomain[0]);
      const yDomain = extent(yValues, [0, 1]);
      yDomain[0] = Math.min(0, yDomain[0]);
      const margin = {{ top: 18, right: 22, bottom: 48, left: 76 }};
      const limit = limits.length ? Math.max(...limits) : null;
      newCartesianPlot(container, 330, xDomain, yDomain, margin, "run index", "estimated memory (GiB)", (svg, scales) => {{
        const layer = scales.dataLayer;
        const measured = runPoints.map(run => [scales.sx(run.iteration), scales.sy(run.memory)]);
        if (measured.length > 1) addPath(layer, measured, "var(--series-d)", 2);
        if (inDomain(limit, scales.yDomain)) {{
          const y = scales.sy(limit);
          const line = addLine(layer, margin.left, y, margin.left + scales.plotW, y, "grid-line");
          line.setAttribute("stroke-dasharray", "5 5");
          addText(svg, margin.left + scales.plotW - 4, y - 6, `tracked limit ${{gib(limit)}}`, "axis", "end");
        }}
        for (const run of runPoints) {{
          addCircle(
            layer,
            scales.sx(run.iteration),
            scales.sy(run.memory),
            run.successful ? "var(--series-d)" : "var(--bad)",
            run.successful ? 4 : 5,
            memoryTitle(run)
          );
        }}
        for (const candidate of candidatePoints) {{
          addCircle(layer, scales.sx(candidate.x), scales.sy(candidate.memory), "var(--series-c)", 6, memoryTitle(candidate));
        }}
      }});
      document.getElementById("memory-legend").innerHTML =
        `<span style="color:var(--series-d)"><i class="swatch"></i> observed estimates</span>` +
        `<span style="color:var(--series-c)"><i class="swatch"></i> candidate estimate</span>`;
    }}

    function searchEvolutionSteps() {{
      return dashboardData.search_sequence?.steps || [];
    }}

    function searchEvolutionIndex() {{
      const steps = searchEvolutionSteps();
      const slider = document.getElementById("evolution-step");
      const value = Math.round(Number(slider.value));
      return Math.min(Math.max(value - 1, 0), Math.max(steps.length - 1, 0));
    }}

    function stopSearchEvolutionPlayback() {{
      if (evolutionTimer) {{
        window.clearInterval(evolutionTimer);
        evolutionTimer = null;
      }}
      document.getElementById("evolution-play").textContent = "Play";
    }}

    function renderSearchEvolutionControls() {{
      const data = dashboardData.search_sequence || {{}};
      const steps = searchEvolutionSteps();
      const slider = document.getElementById("evolution-step");
      const button = document.getElementById("evolution-play");
      const label = document.getElementById("evolution-label");
      if (!steps.length) {{
        slider.disabled = true;
        button.disabled = true;
        label.textContent = data.reason || "No encodable run sequence";
        return;
      }}
      slider.disabled = false;
      button.disabled = false;
      slider.min = "1";
      slider.max = String(steps.length);
      if (slider.dataset.ready !== "1") {{
        slider.value = String(steps.length);
        slider.dataset.ready = "1";
      }}
      const step = steps[searchEvolutionIndex()];
      label.textContent = `${{step.iteration}} / ${{steps.length}}: ${{step.run_id}}`;
    }}

    function renderSearchEvolution() {{
      const container = document.getElementById("search-evolution");
      const data = dashboardData.search_sequence || {{}};
      const steps = searchEvolutionSteps();
      if (!steps.length) {{
        container.innerHTML = `<div class="empty">${{escapeHtml(data.reason || "No encodable run sequence")}}</div>`;
        document.getElementById("evolution-legend").replaceChildren();
        return;
      }}
      const candidates = data.candidates || [];
      const index = searchEvolutionIndex();
      const timedSteps = steps
        .map((step, stepIndex) => ({{ ...step, stepIndex }}))
        .filter(step => Number.isFinite(step.memory_gib) && Number.isFinite(step.solve_time_sec));
      const candidatePoints = candidates
        .filter(candidate => Number.isFinite(candidate.memory_gib) && Number.isFinite(candidate.predicted_solve_time_sec));
      if (!timedSteps.length && !candidatePoints.length) {{
        container.innerHTML = `<div class="empty">No timed runtime-memory points</div>`;
        document.getElementById("evolution-legend").replaceChildren();
        return;
      }}
      const best = dashboardData.summary.best_solve_time_sec;
      const nearBest = dashboardData.summary.lowest_memory_near_best;
      const nearBestThreshold = nearBest?.runtime_threshold_sec;
      const xValues = timedSteps.map(step => step.memory_gib).concat(candidatePoints.map(candidate => candidate.memory_gib));
      const yValues = timedSteps.map(step => step.solve_time_sec).concat(candidatePoints.map(candidate => candidate.predicted_solve_time_sec));
      if (Number.isFinite(best)) yValues.push(best);
      if (Number.isFinite(nearBestThreshold)) yValues.push(nearBestThreshold);
      const xDomain = extent(xValues, [0, 1]);
      xDomain[0] = Math.min(0, xDomain[0]);
      const yDomain = extent(yValues, [0, 1]);
      yDomain[0] = Math.min(0, yDomain[0]);
      const margin = {{ top: 18, right: 24, bottom: 54, left: 76 }};
      newCartesianPlot(container, 390, xDomain, yDomain, margin, "tracked memory (GiB)", "solve time (s)", (svg, scales) => {{
        const layer = scales.dataLayer;
        if (inDomain(best, scales.yDomain)) {{
          const y = scales.sy(best);
          const line = addLine(layer, margin.left, y, margin.left + scales.plotW, y, "grid-line");
          line.setAttribute("stroke", "var(--good)");
          line.setAttribute("stroke-dasharray", "4 5");
          addText(svg, margin.left + scales.plotW - 4, y - 6, `best ${{sec(best)}}`, "axis", "end");
        }}
        if (inDomain(nearBestThreshold, scales.yDomain)) {{
          const y = scales.sy(nearBestThreshold);
          const line = addLine(layer, margin.left, y, margin.left + scales.plotW, y, "grid-line");
          line.setAttribute("stroke", "var(--series-c)");
          line.setAttribute("stroke-dasharray", "6 5");
          addText(svg, margin.left + scales.plotW - 4, y + 14, `+5% ${{sec(nearBestThreshold)}}`, "axis", "end");
        }}

        const visited = timedSteps
          .filter(step => step.stepIndex <= index)
          .map(step => [scales.sx(step.memory_gib), scales.sy(step.solve_time_sec)]);
        if (visited.length > 1) addPath(layer, visited, "var(--series-d)", 2.2);

        for (const step of timedSteps) {{
          const visitedPoint = step.stepIndex <= index;
          const color = step.oom_error ? "var(--bad)" : (step.successful ? "var(--series-a)" : "var(--series-b)");
          const radius = step.stepIndex === index ? 7 : (visitedPoint ? 4.5 : 3.2);
          const circle = addCircle(
            layer,
            scales.sx(step.memory_gib),
            scales.sy(step.solve_time_sec),
            color,
            radius,
            `${{step.run_id}}: ${{sec(step.solve_time_sec)}}, tracked ${{gib(step.memory_gib)}}`
          );
          if (!visitedPoint) circle.setAttribute("opacity", "0.28");
          if (step.stepIndex === index) {{
            circle.setAttribute("stroke", "var(--text)");
            circle.setAttribute("stroke-width", "2");
          }}
        }}

        for (const candidate of candidatePoints) {{
          addCircle(
            layer,
            scales.sx(candidate.memory_gib),
            scales.sy(candidate.predicted_solve_time_sec),
            "var(--series-c)",
            6,
            `${{candidate.label}}: predicted ${{sec(candidate.predicted_solve_time_sec)}}, tracked ${{gib(candidate.memory_gib)}}`
          );
        }}
      }});

      document.getElementById("evolution-legend").innerHTML =
        `<span style="color:var(--series-d)"><i class="swatch"></i> visited path</span>` +
        `<span style="color:var(--series-a)"><i class="swatch"></i> valid run</span>` +
        `<span style="color:var(--series-b)"><i class="swatch"></i> invalid timed run</span>` +
        `<span style="color:var(--series-c)"><i class="swatch"></i> +5% band / candidate</span>` +
        `<span>no-timing aborts appear in the matrix and selected-run table</span>`;
      renderSearchEvolutionControls();
    }}

    function renderSearchEvolutionTable() {{
      const table = document.getElementById("evolution-table");
      const steps = searchEvolutionSteps();
      if (!steps.length) {{
        table.innerHTML = `<tbody><tr><td>No sequence data</td></tr></tbody>`;
        return;
      }}
      const step = steps[searchEvolutionIndex()];
      const run = dashboardData.runs.find(item => item.iteration === step.iteration) || {{}};
      const parameters = run.parameters || {{}};
      const summaryRows = [
        `<tr>${{fieldCell("run_id", "run")}}<td>${{escapeHtml(step.run_id)}}</td></tr>`,
        `<tr>${{fieldCell("state")}}<td class="${{step.successful ? "ok" : "fail"}}">${{step.successful ? "valid" : "invalid"}}</td></tr>`,
        `<tr>${{fieldCell("solve_time_sec")}}<td>${{sec(step.solve_time_sec)}}</td></tr>`,
        `<tr>${{fieldCell("objective_sec")}}<td>${{sec(step.objective_sec)}}</td></tr>`,
        `<tr>${{fieldCell("best_so_far_sec")}}<td>${{sec(run.best_so_far_sec)}}</td></tr>`,
        `<tr>${{fieldCell("runtime_memory_point")}}<td>${{gib(step.memory_gib)}} · ${{sec(step.solve_time_sec)}}</td></tr>`,
        `<tr>${{fieldCell("memory.tracked_estimate")}}<td>${{gib(step.memory_gib)}}</td></tr>`,
        `<tr>${{fieldCell("memory.little_operator_entries")}}<td>${{count(step.little_operator_entries)}}</td></tr>`,
        `<tr>${{fieldCell("input")}}<td>${{inputDetails(run)}}</td></tr>`
      ].join("");
      const parameterRows = Object.entries(parameters)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([key, value]) => `<tr>${{fieldCell(key)}}<td>${{escapeHtml(valueText(value))}}</td></tr>`)
        .join("");
      table.innerHTML = `<thead><tr>${{headerCell("table.field", "field")}}${{headerCell("table.value", "value")}}</tr></thead><tbody>${{summaryRows}}${{parameterRows}}</tbody>`;
      renderSearchEvolutionControls();
    }}

    function renderSearchEvolutionHeatmap() {{
      const container = document.getElementById("evolution-heatmap");
      const rows = dashboardData.search_sequence?.heatmap?.rows || [];
      const steps = searchEvolutionSteps();
      if (!rows.length || !steps.length) {{
        container.innerHTML = `<div class="empty">No parameter sequence matrix</div>`;
        return;
      }}
      const index = searchEvolutionIndex();
      const rowHeight = 25;
      const height = Math.max(300, 64 + rows.length * rowHeight);
      const {{ svg, width }} = newSvg(container, height);
      const margin = {{ top: 18, right: 24, bottom: 40, left: 188 }};
      const plotW = width - margin.left - margin.right;
      const plotH = rows.length * rowHeight;
      const cellW = plotW / Math.max(steps.length, 1);
      const frame = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      frame.setAttribute("class", "frame");
      frame.setAttribute("x", margin.left);
      frame.setAttribute("y", margin.top);
      frame.setAttribute("width", plotW);
      frame.setAttribute("height", plotH);
      svg.appendChild(frame);

      for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {{
        const row = rows[rowIndex];
        const y = margin.top + rowIndex * rowHeight;
        addText(svg, margin.left - 8, y + 16, row.label, "axis", "end", explain(row.name));
        for (let cellIndex = 0; cellIndex < steps.length; cellIndex += 1) {{
          const cell = row.cells[cellIndex] || {{}};
          const x = margin.left + cellIndex * cellW;
          const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
          rect.setAttribute("x", x);
          rect.setAttribute("y", y);
          rect.setAttribute("width", Math.max(cellW - 1, 1));
          rect.setAttribute("height", rowHeight - 2);
          rect.setAttribute("fill", heatColor(cell.normalized));
          rect.setAttribute("opacity", cellIndex <= index ? "1" : "0.25");
          const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
          title.textContent = `${{cell.run_id || `run-${{cellIndex + 1}}`}}: ${{row.label}} = ${{valueText(cell.raw)}}`;
          rect.appendChild(title);
          svg.appendChild(rect);
        }}
      }}

      const selectedX = margin.left + index * cellW + cellW / 2;
      const marker = addLine(svg, selectedX, margin.top, selectedX, margin.top + plotH, "grid-line");
      marker.setAttribute("stroke", "var(--text)");
      marker.setAttribute("stroke-width", "2");
      const tickEvery = Math.max(1, Math.ceil(steps.length / (width < 560 ? 5 : 9)));
      for (let cellIndex = 0; cellIndex < steps.length; cellIndex += tickEvery) {{
        const x = margin.left + cellIndex * cellW + cellW / 2;
        addText(svg, x, margin.top + plotH + 20, String(steps[cellIndex].iteration), "axis", "middle");
      }}
      addText(svg, margin.left + plotW / 2, height - 8, "run index", "axis-title", "middle", explain("run index"));
    }}

    function toggleSearchEvolutionPlayback() {{
      const steps = searchEvolutionSteps();
      if (!steps.length) return;
      if (evolutionTimer) {{
        stopSearchEvolutionPlayback();
        return;
      }}
      const slider = document.getElementById("evolution-step");
      if (Number(slider.value) >= steps.length) {{
        slider.value = "1";
        renderSearchEvolution();
        renderSearchEvolutionTable();
        renderSearchEvolutionHeatmap();
      }}
      document.getElementById("evolution-play").textContent = "Pause";
      evolutionTimer = window.setInterval(() => {{
        const current = Number(slider.value);
        if (current >= steps.length) {{
          stopSearchEvolutionPlayback();
          return;
        }}
        slider.value = String(current + 1);
        renderSearchEvolution();
        renderSearchEvolutionTable();
        renderSearchEvolutionHeatmap();
      }}, 850);
    }}

    function renderGpFeatureOptions() {{
      const select = document.getElementById("gp-feature-select");
      const features = dashboardData.gp_model?.features || [];
      select.replaceChildren(...features.map(feature => {{
        const option = document.createElement("option");
        option.value = feature.name;
        option.textContent = feature.label;
        option.title = explain(feature.name) || feature.label;
        return option;
      }}));
      select.disabled = !features.length;
      select.title = features.length
        ? (explain(selectedGpFeature()?.name) || "Choose the feature used for the one-dimensional GP projection plots.")
        : "No GP projection features are available yet.";
    }}

    function selectedGpFeature() {{
      const features = dashboardData.gp_model?.features || [];
      const name = document.getElementById("gp-feature-select").value;
      return features.find(feature => feature.name === name) || features[0];
    }}

    function renderGpModelStatus() {{
      const model = dashboardData.gp_model || {{}};
      const status = document.getElementById("gp-model-status");
      if (!model.available) {{
        status.textContent = model.reason || "GP model is not available yet.";
        status.title = "";
        return;
      }}
      const kernel = model.kernel ? `kernel: ${{model.kernel}}` : "";
      const warnings = Number(model.fit_warning_count) || 0;
      const reference = model.local_reference
        ? `, local reference: ${{model.local_reference.run_id}} (${{sec(model.local_reference.observed_objective_sec)}} observed, ${{sec(model.local_reference.predicted_sec)}} GP)`
        : "";
      status.textContent = `training points: ${{model.n_training}}, timed points: ${{model.n_timed}}${{warnings ? `, GP fit warnings: ${{warnings}}` : ""}}${{reference}}${{kernel ? `, ${{kernel}}` : ""}}`;
      status.title = (model.fit_warnings || []).join("\\n");
    }}

    function renderGpLocalDirections() {{
      const table = document.getElementById("gp-local-directions");
      const directions = dashboardData.gp_model?.local_directions || [];
      if (!directions.length) {{
        const reason = dashboardData.gp_model?.local_reason || "No local direction diagnostics yet";
        table.innerHTML = `<thead><tr>${{headerCell("local.direction", "direction")}}${{headerCell("local.state", "state")}}${{headerCell("local.importance", "local importance")}}${{headerCell("local.best_neighbor", "best neighbor")}}${{headerCell("local.worst_neighbor", "worst neighbor")}}${{headerCell("local.length_scale", "GP length scale")}}</tr></thead><tbody><tr><td colspan="6">${{escapeHtml(reason)}}</td></tr></tbody>`;
        return;
      }}
      const rows = directions.map(direction => {{
        const stateClass = `state-${{direction.classification || "constrained"}}`;
        const importance = Number.isFinite(direction.local_importance_sec)
          ? sec(direction.local_importance_sec)
          : "n/a";
        const importanceDetail = Number.isFinite(direction.local_importance_fraction)
          ? `${{percent(direction.local_importance_fraction)}} of reference GP prediction`
          : "no finite local GP change";
        const lengthScale = Number.isFinite(direction.encoded_length_scale)
          ? scalar(direction.encoded_length_scale)
          : "n/a";
        const bestMove = direction.best_neighbor
          ? `${{valueText(direction.best_neighbor.value)}}`
          : "n/a";
        const bestDelta = direction.best_neighbor && Number.isFinite(direction.best_neighbor.delta_sec)
          ? `${{direction.best_neighbor.delta_sec >= 0 ? "+" : ""}}${{sec(direction.best_neighbor.delta_sec)}}`
          : "n/a";
        const worstMove = direction.worst_neighbor
          ? `${{valueText(direction.worst_neighbor.value)}}`
          : "n/a";
        const worstDelta = direction.worst_neighbor && Number.isFinite(direction.worst_neighbor.delta_sec)
          ? `${{direction.worst_neighbor.delta_sec >= 0 ? "+" : ""}}${{sec(direction.worst_neighbor.delta_sec)}}`
          : "n/a";
        return `
          <tr>
            <td${{titleAttr(direction.name)}}><strong>${{fieldLabel(direction.name, direction.label)}}</strong><small>${{escapeHtml(direction.name)}} · ${{escapeHtml(direction.source)}}</small></td>
            <td class="${{stateClass}}">${{escapeHtml(direction.classification_label || direction.classification || "undersampled")}}<small>${{escapeHtml(direction.evidence || "")}}</small></td>
            <td>${{importance}}<small>${{importanceDetail}} · ${{count(direction.neighbor_count)}} valid local moves</small></td>
            <td>${{bestMove}}<small>${{bestDelta}} vs reference</small></td>
            <td>${{worstMove}}<small>${{worstDelta}} vs reference</small></td>
            <td>${{lengthScale}}<small>${{escapeHtml(direction.length_scale_evidence || "")}}</small></td>
          </tr>`;
      }}).join("");
      table.innerHTML = `<thead><tr>${{headerCell("local.direction", "direction")}}${{headerCell("local.state", "state")}}${{headerCell("local.importance", "local importance")}}${{headerCell("local.best_neighbor", "best neighbor")}}${{headerCell("local.worst_neighbor", "worst neighbor")}}${{headerCell("local.length_scale", "GP length scale")}}</tr></thead><tbody>${{rows}}</tbody>`;
    }}

    function renderGpCalibration() {{
      const container = document.getElementById("gp-calibration");
      const points = (dashboardData.gp_model?.calibration || [])
        .filter(point => Number.isFinite(point.observed_objective_sec) && Number.isFinite(point.predicted_objective_sec));
      if (!points.length) {{
        container.innerHTML = `<div class="empty">No GP calibration data</div>`;
        return;
      }}
      const domain = extent(points.flatMap(point => [
        point.observed_objective_sec,
        point.predicted_objective_sec,
        point.lower_sec,
        point.upper_sec
      ]), [0, 1]);
      domain[0] = Math.min(0, domain[0]);
      const margin = {{ top: 18, right: 22, bottom: 52, left: 82 }};
      newCartesianPlot(container, 330, domain, domain, margin, "measured objective (s)", "GP prediction (s)", (svg, scales) => {{
        const layer = scales.dataLayer;
        const diagonal = addLine(layer, scales.sx(domain[0]), scales.sy(domain[0]), scales.sx(domain[1]), scales.sy(domain[1]), "grid-line");
        diagonal.setAttribute("stroke-dasharray", "5 5");
        diagonal.setAttribute("stroke", "var(--muted)");
        for (const point of points) {{
          if (Number.isFinite(point.lower_sec) && Number.isFinite(point.upper_sec)) {{
            const bar = addLine(
              layer,
              scales.sx(point.observed_objective_sec),
              scales.sy(point.lower_sec),
              scales.sx(point.observed_objective_sec),
              scales.sy(point.upper_sec),
              "grid-line"
            );
            bar.setAttribute("stroke", "var(--series-d)");
            bar.setAttribute("opacity", "0.45");
          }}
          addCircle(
            layer,
            scales.sx(point.observed_objective_sec),
            scales.sy(point.predicted_objective_sec),
            point.successful ? "var(--series-a)" : "var(--bad)",
            point.successful ? 4 : 5,
            `${{point.run_id}}: measured ${{sec(point.observed_objective_sec)}}, predicted ${{sec(point.predicted_objective_sec)}}`
          );
        }}
      }});
    }}

    function renderGpPosterior() {{
      const container = document.getElementById("gp-posterior");
      const feature = selectedGpFeature();
      if (!feature) {{
        container.innerHTML = `<div class="empty">No GP projection data</div>`;
        return;
      }}
      const projection = (feature.projection || []).filter(point => Number.isFinite(point.x) && Number.isFinite(point.mean_sec));
      const observations = (feature.observations || []).filter(point => Number.isFinite(point.x) && Number.isFinite(point.objective_sec));
      const candidates = (feature.candidates || []).filter(point => Number.isFinite(point.x) && Number.isFinite(point.predicted_sec));
      if (!projection.length && !observations.length && !candidates.length) {{
        container.innerHTML = `<div class="empty">No GP projection data</div>`;
        return;
      }}
      const xValues = projection.map(point => point.x)
        .concat(observations.map(point => point.x), candidates.map(point => point.x));
      const yValues = projection.flatMap(point => [point.lower_sec, point.mean_sec, point.upper_sec])
        .concat(observations.map(point => point.objective_sec), candidates.map(point => point.predicted_sec));
      const xDomain = extent(xValues, [0, 1]);
      const yDomain = extent(yValues, [0, 1]);
      yDomain[0] = Math.min(0, yDomain[0]);
      const margin = {{ top: 18, right: 22, bottom: 52, left: 82 }};
      newCartesianPlot(container, 330, xDomain, yDomain, margin, feature.label, "objective (s)", (svg, scales) => {{
        const layer = scales.dataLayer;
        const sorted = [...projection].sort((a, b) => a.x - b.x);
        const meanLine = sorted.map(point => [scales.sx(point.x), scales.sy(point.mean_sec)]);
        const upper = sorted
          .filter(point => Number.isFinite(point.upper_sec))
          .map(point => [scales.sx(point.x), scales.sy(point.upper_sec)]);
        const lower = sorted
          .filter(point => Number.isFinite(point.lower_sec))
          .map(point => [scales.sx(point.x), scales.sy(point.lower_sec)]);
        addBand(layer, upper, lower, "var(--series-a)", 0.14);
        if (meanLine.length > 1) addPath(layer, meanLine, "var(--series-a)", 2.2);
        for (const point of observations) {{
          addCircle(
            layer,
            scales.sx(point.x),
            scales.sy(point.objective_sec),
            point.successful ? "var(--series-d)" : "var(--bad)",
            point.successful ? 3.8 : 5,
            `${{point.run_id}}: ${{feature.label}} ${{scalar(point.x)}} -> ${{sec(point.objective_sec)}}`
          );
        }}
        for (const candidate of candidates) {{
          addCircle(
            layer,
            scales.sx(candidate.x),
            scales.sy(candidate.predicted_sec),
            "var(--series-c)",
            6,
            `${{candidate.label || "candidate"}}: ${{feature.label}} ${{scalar(candidate.x)}} -> ${{sec(candidate.predicted_sec)}}`
          );
        }}
      }});
    }}

    function renderGpAcquisition() {{
      const container = document.getElementById("gp-acquisition");
      const feature = selectedGpFeature();
      if (!feature) {{
        container.innerHTML = `<div class="empty">No acquisition data</div>`;
        return;
      }}
      const projection = (feature.projection || [])
        .filter(point => Number.isFinite(point.x) && Number.isFinite(point.expected_improvement_scaled));
      const candidates = (feature.candidates || [])
        .filter(point => Number.isFinite(point.x) && Number.isFinite(point.expected_improvement_scaled));
      if (!projection.length && !candidates.length) {{
        container.innerHTML = `<div class="empty">No acquisition data</div>`;
        return;
      }}
      const xValues = projection.map(point => point.x).concat(candidates.map(point => point.x));
      const yValues = projection.map(point => point.expected_improvement_scaled)
        .concat(candidates.map(point => point.expected_improvement_scaled));
      const xDomain = extent(xValues, [0, 1]);
      const yDomain = extent(yValues, [0, 1]);
      yDomain[0] = Math.min(0, yDomain[0]);
      const margin = {{ top: 18, right: 22, bottom: 52, left: 82 }};
      newCartesianPlot(container, 330, xDomain, yDomain, margin, feature.label, "expected improvement", (svg, scales) => {{
        const layer = scales.dataLayer;
        const line = [...projection]
          .sort((a, b) => a.x - b.x)
          .map(point => [scales.sx(point.x), scales.sy(point.expected_improvement_scaled)]);
        if (line.length > 1) addPath(layer, line, "var(--series-b)", 2.2);
        for (const candidate of candidates) {{
          addCircle(
            layer,
            scales.sx(candidate.x),
            scales.sy(candidate.expected_improvement_scaled),
            "var(--series-c)",
            6,
            `${{candidate.label || "candidate"}}: EI ${{scalar(candidate.expected_improvement_scaled)}}`
          );
        }}
      }});
    }}

    function renderGpMemoryFrontier() {{
      const container = document.getElementById("gp-memory-frontier");
      const frontier = dashboardData.gp_model?.memory_frontier || {{}};
      const runs = frontier.runs || [];
      const candidates = frontier.candidates || [];
      const points = runs.concat(candidates);
      if (!points.length) {{
        container.innerHTML = `<div class="empty">No memory frontier data</div>`;
        return;
      }}
      const guard = dashboardData.gp_model?.empirical_memory_guard?.thresholds || {{}};
      const trackedGuard = Number(guard.tracked_gpu_memory_gib_estimate);
      const littleGuard = Number(guard.little_operator_entries);
      const xValues = points.map(point => point.tracked_gib).filter(Number.isFinite);
      const yValues = points.map(point => point.little_operator_entries).filter(Number.isFinite);
      if (Number.isFinite(trackedGuard)) xValues.push(trackedGuard);
      if (Number.isFinite(littleGuard)) yValues.push(littleGuard);
      const xDomain = extent(xValues, [0, 1]);
      xDomain[0] = Math.min(0, xDomain[0]);
      const yDomain = extent(yValues, [0, 1]);
      yDomain[0] = Math.min(0, yDomain[0]);
      const margin = {{ top: 18, right: 22, bottom: 52, left: 82 }};
      newCartesianPlot(container, 330, xDomain, yDomain, margin, "tracked memory (GiB)", "little entries", (svg, scales) => {{
        const layer = scales.dataLayer;
        if (inDomain(trackedGuard, scales.xDomain)) {{
          const x = scales.sx(trackedGuard);
          const line = addLine(layer, x, margin.top, x, margin.top + scales.plotH, "grid-line");
          line.setAttribute("stroke", "var(--bad)");
          line.setAttribute("stroke-dasharray", "5 5");
          addText(svg, x - 6, margin.top + 14, `guard ${{gib(trackedGuard)}}`, "axis", "end");
        }}
        if (inDomain(littleGuard, scales.yDomain)) {{
          const y = scales.sy(littleGuard);
          const line = addLine(layer, margin.left, y, margin.left + scales.plotW, y, "grid-line");
          line.setAttribute("stroke", "var(--bad)");
          line.setAttribute("stroke-dasharray", "5 5");
          addText(svg, margin.left + scales.plotW - 4, y - 6, `guard ${{count(littleGuard)}}`, "axis", "end");
        }}
        for (const point of runs) {{
          const color = point.oom_error ? "var(--bad)" : (point.successful ? "var(--good)" : "var(--series-b)");
          addCircle(
            layer,
            scales.sx(point.tracked_gib),
            scales.sy(point.little_operator_entries),
            color,
            point.oom_error ? 5.5 : 4,
            `${{point.run_id}}: tracked ${{gib(point.tracked_gib)}}, little entries ${{count(point.little_operator_entries)}}`
          );
        }}
        for (const candidate of candidates) {{
          addCircle(
            layer,
            scales.sx(candidate.tracked_gib),
            scales.sy(candidate.little_operator_entries),
            "var(--series-c)",
            6,
            `${{candidate.label}}: tracked ${{gib(candidate.tracked_gib)}}, little entries ${{count(candidate.little_operator_entries)}}`
          );
        }}
      }});
    }}

    function renderGpModel() {{
      renderGpModelStatus();
      renderGpLocalDirections();
      renderGpCalibration();
      renderGpMemoryFrontier();
      renderGpPosterior();
      renderGpAcquisition();
    }}

    function renderParameterOptions() {{
      const names = dashboardData.parameter_series.map(series => series.name);
      for (const id of ["trajectory-select", "scatter-select"]) {{
        const select = document.getElementById(id);
        select.replaceChildren(...names.map(name => {{
          const option = document.createElement("option");
          option.value = name;
          option.textContent = name;
          option.title = explain(name) || name;
          return option;
        }}));
        select.title = names.length ? (explain(select.value) || "Choose a scalarized parameter series.") : "No parameter series available.";
      }}
    }}

    function selectedSeries(id) {{
      const name = document.getElementById(id).value;
      return dashboardData.parameter_series.find(series => series.name === name) || dashboardData.parameter_series[0];
    }}

    function renderTrajectory() {{
      const container = document.getElementById("trajectory");
      const series = selectedSeries("trajectory-select");
      if (!series || !series.points.length) {{
        container.innerHTML = `<div class="empty">No parameter data</div>`;
        return;
      }}
      const xDomain = extent(series.points.map(point => point.iteration), [0, 1]);
      const yDomain = extent(series.points.map(point => point.value), [0, 1]);
      const margin = {{ top: 18, right: 22, bottom: 48, left: 76 }};
      newCartesianPlot(container, 330, xDomain, yDomain, margin, "run index", series.name, (svg, scales) => {{
        const layer = scales.dataLayer;
        const points = series.points.map(point => [scales.sx(point.iteration), scales.sy(point.value)]);
        if (points.length > 1) addPath(layer, points, "var(--series-d)", 2);
        for (const point of series.points) {{
          addCircle(layer, scales.sx(point.iteration), scales.sy(point.value), "var(--series-d)", 4, `${{point.run_id}}: ${{scalar(point.raw)}}`);
        }}
      }});
    }}

    function renderScatter() {{
      const container = document.getElementById("scatter");
      const series = selectedSeries("scatter-select");
      if (!series || !series.points.length) {{
        container.innerHTML = `<div class="empty">No parameter data</div>`;
        return;
      }}
      const points = series.points
        .map(point => {{
          const run = dashboardData.runs.find(item => item.iteration === point.iteration);
          return {{ ...point, objective: run?.objective_sec, successful: run?.successful }};
        }})
        .filter(point => Number.isFinite(point.objective));
      const xDomain = extent(points.map(point => point.value), [0, 1]);
      const yDomain = extent(points.map(point => point.objective), [0, 1]);
      const margin = {{ top: 18, right: 22, bottom: 48, left: 76 }};
      newCartesianPlot(container, 330, xDomain, yDomain, margin, series.name, "objective (s)", (svg, scales) => {{
        const layer = scales.dataLayer;
        for (const point of points) {{
          addCircle(
            layer,
            scales.sx(point.value),
            scales.sy(point.objective),
            point.successful ? "var(--series-c)" : "var(--bad)",
            4,
            `${{point.run_id}}: ${{scalar(point.raw)}} -> ${{sec(point.objective)}}`
          );
        }}
      }});
    }}

    function inputDetails(item) {{
      const text = item.input_text || "";
      if (!text) return "n/a";
      return `<details><summary>input</summary><pre>${{escapeHtml(text)}}</pre></details>`;
    }}

    function diagnosticsRows(diagnostics) {{
      if (!diagnostics) return "";
      const entries = [
        ["diagnostics.valid", diagnostics.valid ? "yes" : "no"],
        ["memory.tracked_estimate", `${{gib(diagnostics.tracked_gpu_memory_gib_estimate)}} / ${{gib(diagnostics.tracked_gpu_memory_limit_gib)}} (${{percent(diagnostics.tracked_gpu_memory_fraction)}})`],
        ["memory.full_lattice_estimate", `${{gib(diagnostics.full_lattice_gpu_memory_gib_estimate)}} / ${{gib(diagnostics.full_lattice_gpu_memory_limit_gib)}} (${{percent(diagnostics.full_lattice_gpu_memory_fraction)}})`],
        ["memory.little_operator_estimate", `${{gib(diagnostics.little_operator_gpu_memory_gib_estimate)}} / ${{gib(diagnostics.little_operator_gpu_memory_limit_gib)}}`],
        ["memory.little_operator_entries", `${{count(diagnostics.little_operator_entries)}} / ${{count(diagnostics.little_operator_entries_limit)}} (${{percent(diagnostics.little_operator_entries_fraction)}})`],
        ["memory.DFLVOLUME", count(diagnostics.dfl_volume)],
        ["memory.deflation_block_volume", count(diagnostics.dfl_block_volume)],
        ["prior_penalty", scalar(diagnostics.prior_penalty)]
      ];
      return entries
        .filter(([, value]) => value && !String(value).includes("n/a / n/a"))
        .map(([key, value]) => `<tr>${{fieldCell(key)}}<td>${{escapeHtml(value)}}</td></tr>`)
        .join("");
    }}

    function memoryCell(diagnostics) {{
      if (!diagnostics) return "n/a";
      return `
        <div class="memory-cell"${{titleAttr("memory.tracked_estimate")}}>
          <span>${{gib(diagnostics.tracked_gpu_memory_gib_estimate)}}</span>
          <small${{titleAttr("memory.full_lattice_estimate")}}>full ${{gib(diagnostics.full_lattice_gpu_memory_gib_estimate)}}</small>
          <small${{titleAttr("memory.little_operator_estimate")}}>little ${{gib(diagnostics.little_operator_gpu_memory_gib_estimate)}}</small>
          <small${{titleAttr("memory.little_operator_entries")}}>${{count(diagnostics.little_operator_entries)}} little entries</small>
        </div>
      `;
    }}

    function errorCell(run) {{
      const lines = [];
      if (run.memory_failure_family) lines.push(`family ${{run.memory_failure_family}}`);
      if (run.cuda_error_file) lines.push(`${{run.cuda_error_file}}:${{run.cuda_error_line ?? "?"}}`);
      if (run.runtime_error) lines.push(run.runtime_error);
      if (run.mpi_err_file) lines.push(`mpi-err ${{run.mpi_err_file}}`);
      if (!lines.length) return "n/a";
      return `<details><summary>error</summary><pre>${{escapeHtml(lines.join("\\n"))}}</pre></details>`;
    }}

    function renderCandidateTable() {{
      const table = document.getElementById("candidate-table");
      const candidate = dashboardData.candidates[0];
      if (!candidate) {{
        table.innerHTML = `<tbody><tr><td>No candidate loaded</td></tr></tbody>`;
        return;
      }}
      const rows = Object.entries(candidate.parameters)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([key, value]) => `<tr>${{fieldCell(key)}}<td>${{escapeHtml(valueText(value))}}</td></tr>`)
        .join("");
      const acquisitionRows = Object.entries(candidate.acquisition || {{}})
        .filter(([, value]) => value === null || ["string", "number", "boolean"].includes(typeof value))
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([key, value]) => `<tr>${{fieldCell("acquisition." + key)}}<td>${{escapeHtml(scalar(value))}}</td></tr>`)
        .join("");
      const prediction = Number.isFinite(candidate.predicted_solve_time_sec) && !("predicted_solve_time_sec" in (candidate.acquisition || {{}}))
        ? `<tr>${{fieldCell("predicted_solve_time_sec")}}<td>${{sec(candidate.predicted_solve_time_sec)}}</td></tr>`
        : "";
      const inputRow = `<tr>${{fieldCell("input")}}<td>${{inputDetails(candidate)}}</td></tr>`;
      table.innerHTML = `<thead><tr>${{headerCell("table.field", "field")}}${{headerCell("table.value", "value")}}</tr></thead><tbody>${{diagnosticsRows(candidate.diagnostics)}}${{acquisitionRows}}${{prediction}}${{inputRow}}${{rows}}</tbody>`;
    }}

    function renderRunsTable() {{
      const rows = dashboardData.runs.map(run => `
        <tr>
          <td>${{escapeHtml(run.iteration)}}</td>
          <td>${{escapeHtml(run.run_id)}}</td>
          <td class="${{run.successful ? "ok" : "fail"}}">${{run.successful ? "valid" : "invalid"}}</td>
          <td>${{sec(run.solve_time_sec)}}</td>
          <td>${{sec(run.best_so_far_sec)}}</td>
          <td>${{memoryCell(run.diagnostics)}}</td>
          <td>${{inputDetails(run)}}</td>
          <td>${{errorCell(run)}}</td>
          <td>${{escapeHtml(run.solver_status || "n/a")}}</td>
          <td>${{escapeHtml(scalar(run.check_secondary))}}</td>
        </tr>
      `).join("");
      document.getElementById("runs-table").innerHTML = `
        <thead><tr>${{headerCell("iteration", "#")}}${{headerCell("run_id", "run")}}${{headerCell("state")}}${{headerCell("solve_time_sec", "solve time")}}${{headerCell("best_so_far_sec", "best so far")}}${{headerCell("memory.tracked_estimate", "memory estimate")}}${{headerCell("input")}}${{headerCell("runtime_error", "error")}}${{headerCell("solver_status", "status")}}${{headerCell("check_secondary", "check")}}</tr></thead>
        <tbody>${{rows || `<tr><td colspan="10">No observations</td></tr>`}}</tbody>
      `;
    }}

    function renderAll() {{
      renderSummary();
      renderConvergence();
      renderMemory();
      renderSearchEvolutionControls();
      renderSearchEvolution();
      renderSearchEvolutionTable();
      renderSearchEvolutionHeatmap();
      renderGpFeatureOptions();
      renderGpModel();
      renderParameterOptions();
      renderTrajectory();
      renderScatter();
      renderCandidateTable();
      renderRunsTable();
    }}

    document.getElementById("trajectory-select").addEventListener("change", event => {{
      event.target.title = explain(event.target.value) || "Choose a scalarized parameter series.";
      renderTrajectory();
    }});
    document.getElementById("scatter-select").addEventListener("change", event => {{
      event.target.title = explain(event.target.value) || "Choose a scalarized parameter series.";
      renderScatter();
    }});
    document.getElementById("evolution-play").addEventListener("click", toggleSearchEvolutionPlayback);
    document.getElementById("evolution-step").addEventListener("input", () => {{
      stopSearchEvolutionPlayback();
      renderSearchEvolution();
      renderSearchEvolutionTable();
      renderSearchEvolutionHeatmap();
    }});
    document.getElementById("gp-feature-select").addEventListener("change", () => {{
      const select = document.getElementById("gp-feature-select");
      select.title = explain(select.value) || "Choose the feature used for the one-dimensional GP projection plots.";
      renderGpPosterior();
      renderGpAcquisition();
    }});
    window.addEventListener("resize", () => {{
      window.clearTimeout(window.__openqcdResize);
      window.__openqcdResize = window.setTimeout(() => {{
        renderConvergence();
        renderMemory();
        renderSearchEvolution();
        renderSearchEvolutionTable();
        renderSearchEvolutionHeatmap();
        renderGpModel();
        renderTrajectory();
        renderScatter();
      }}, 120);
    }});

    renderAll();
  </script>
</body>
</html>
"""


def dashboard_data(
    space: SearchSpace,
    observations: list[Observation],
    candidates: list[Candidate],
    invalid_penalty: float = 10.0,
) -> dict[str, Any]:
    """Assemble serializable run, constraint, candidate, and GP dashboard data."""
    runs = []
    best_valid_time = None
    best_observation: Observation | None = None
    for index, observation in enumerate(observations, start=1):
        solve_time = _solve_time_or_none(observation)
        objective = _objective_or_none(observation, invalid_penalty)
        if (
            observation.is_successful
            and solve_time is not None
            and (best_valid_time is None or solve_time < best_valid_time)
        ):
            best_valid_time = solve_time
            best_observation = observation
        runs.append(
            {
                "iteration": index,
                "run_id": observation.run_id
                or Path(observation.source_file).stem
                or f"run-{index}",
                "source_file": observation.source_file,
                "successful": observation.is_successful,
                "parameters": _ordered_parameters(space, observation.parameters),
                "input_text": _input_text(space, observation.parameters),
                "diagnostics": space.diagnostics(observation.parameters),
                "solve_time_sec": solve_time,
                "objective_sec": objective,
                "best_so_far_sec": best_valid_time,
                "solver_status": _format_status(
                    observation.metrics.get("solver_status")
                ),
                "check_primary": observation.metrics.get("check_primary"),
                "check_secondary": observation.metrics.get("check_secondary"),
                "max_relative_residue": observation.metrics.get("max_relative_residue"),
                "runtime_error": observation.metrics.get("runtime_error"),
                "oom_error": bool(observation.metrics.get("oom_error")),
                "memory_failure_family": observation.metrics.get(
                    "memory_failure_family"
                ),
                "cuda_error_file": observation.metrics.get("cuda_error_file"),
                "cuda_error_line": observation.metrics.get("cuda_error_line"),
                "mpi_err_file": observation.metrics.get("mpi_err_file"),
                "mpi_err_actionable_lines": observation.metrics.get(
                    "mpi_err_actionable_lines", []
                ),
            }
        )

    first_time = next(
        (
            run["solve_time_sec"]
            for run in runs
            if run["successful"] and run["solve_time_sec"] is not None
        ),
        None,
    )
    best_time = best_valid_time
    relative_improvement = None
    if first_time and best_time is not None and first_time > 0:
        relative_improvement = (first_time - best_time) / first_time
    lowest_memory_near_best = _lowest_memory_near_best_run(runs, window_fraction=0.05)

    return {
        "context": _dashboard_context(space, observations),
        "explanations": _dashboard_explanations(space),
        "summary": {
            "n_observations": len(observations),
            "n_successful": sum(
                observation.is_successful for observation in observations
            ),
            "best_run_id": best_observation.run_id if best_observation else None,
            "best_solve_time_sec": best_time,
            "latest_solve_time_sec": runs[-1]["solve_time_sec"] if runs else None,
            "relative_improvement": relative_improvement,
            "lowest_memory_near_best": lowest_memory_near_best,
        },
        "runs": runs,
        "parameter_series": _parameter_series(space, observations),
        "candidates": [
            _candidate_record(space, index, candidate)
            for index, candidate in enumerate(candidates, start=1)
        ],
        "search_sequence": _search_sequence(
            space, observations, candidates, invalid_penalty
        ),
        "gp_model": _gp_model_view(space, observations, candidates, invalid_penalty),
    }


def _lowest_memory_near_best_run(
    runs: list[dict[str, Any]],
    window_fraction: float,
) -> dict[str, Any] | None:
    """Return the lowest-memory successful run within a best-time window."""
    timed_successes = [
        run
        for run in runs
        if run["successful"]
        and isinstance(run.get("solve_time_sec"), (int, float))
        and math.isfinite(run["solve_time_sec"])
    ]
    if not timed_successes:
        return None

    best_time = min(float(run["solve_time_sec"]) for run in timed_successes)
    threshold = best_time * (1.0 + window_fraction)
    near_best = [
        run for run in timed_successes if float(run["solve_time_sec"]) <= threshold
    ]
    candidates = []
    for run in near_best:
        diagnostics = run.get("diagnostics") or {}
        memory = _finite_float(diagnostics.get("tracked_gpu_memory_gib_estimate"))
        if memory is None:
            memory = _finite_float(
                diagnostics.get("full_lattice_gpu_memory_gib_estimate")
            )
        if memory is None:
            continue
        candidates.append(
            (memory, float(run["solve_time_sec"]), int(run["iteration"]), run)
        )
    if not candidates:
        return None

    memory, solve_time, _, run = min(
        candidates, key=lambda item: (item[0], item[1], item[2])
    )
    diagnostics = run.get("diagnostics") or {}
    return {
        "run_id": run["run_id"],
        "iteration": run["iteration"],
        "solve_time_sec": solve_time,
        "best_solve_time_sec": best_time,
        "runtime_threshold_sec": threshold,
        "window_fraction": window_fraction,
        "n_near_best": len(near_best),
        "tracked_gpu_memory_gib_estimate": memory,
        "full_lattice_gpu_memory_gib_estimate": _finite_float(
            diagnostics.get("full_lattice_gpu_memory_gib_estimate")
        ),
        "little_operator_gpu_memory_gib_estimate": _finite_float(
            diagnostics.get("little_operator_gpu_memory_gib_estimate")
        ),
        "little_operator_entries": _finite_float(
            diagnostics.get("little_operator_entries")
        ),
    }


def _search_sequence(
    space: SearchSpace,
    observations: list[Observation],
    candidates: list[Candidate],
    invalid_penalty: float,
) -> dict[str, Any]:
    """Project observations, candidates, and feasible samples into a PCA search view."""
    seed = _candidate_seed(candidates)
    empirical_memory_guard = _empirical_memory_guard(space, observations)
    records: list[tuple[str, dict[str, Any], np.ndarray]] = []

    background_parameters = _gp_projection_pool(
        space, seed + 211, 240, empirical_memory_guard
    )
    for index, parameters in enumerate(background_parameters, start=1):
        try:
            projected = _project_parameters(space, parameters)
            records.append(("background", {"index": index}, space.encode(projected)))
        except ValueError:
            continue

    best_valid_time = None
    for index, observation in enumerate(observations, start=1):
        try:
            parameters = _project_parameters(space, observation.parameters)
            encoded = space.encode(parameters)
            diagnostics = space.diagnostics(parameters)
        except ValueError:
            continue
        solve_time = _solve_time_or_none(observation)
        if (
            observation.is_successful
            and solve_time is not None
            and (best_valid_time is None or solve_time < best_valid_time)
        ):
            best_valid_time = solve_time
        records.append(
            (
                "step",
                {
                    "iteration": index,
                    "run_id": observation.run_id
                    or Path(observation.source_file).stem
                    or f"run-{index}",
                    "successful": observation.is_successful,
                    "oom_error": bool(observation.metrics.get("oom_error")),
                    "memory_failure_family": observation.metrics.get(
                        "memory_failure_family"
                    ),
                    "solve_time_sec": solve_time,
                    "objective_sec": _objective_or_none(observation, invalid_penalty),
                    "best_so_far_sec": best_valid_time,
                    "memory_gib": _finite_float(
                        diagnostics.get("tracked_gpu_memory_gib_estimate")
                    ),
                    "little_operator_entries": _finite_float(
                        diagnostics.get("little_operator_entries")
                    ),
                },
                encoded,
            )
        )

    for index, candidate in enumerate(candidates, start=1):
        try:
            parameters = _project_parameters(space, candidate.parameters)
            diagnostics = space.diagnostics(parameters)
            encoded = space.encode(parameters)
        except ValueError:
            continue
        records.append(
            (
                "candidate",
                {
                    "index": index,
                    "label": f"candidate-{index}",
                    "predicted_solve_time_sec": candidate.acquisition.get(
                        "predicted_solve_time_sec"
                    ),
                    "memory_gib": _finite_float(
                        diagnostics.get("tracked_gpu_memory_gib_estimate")
                    ),
                    "little_operator_entries": _finite_float(
                        diagnostics.get("little_operator_entries")
                    ),
                },
                encoded,
            )
        )

    if not records:
        return {
            "available": False,
            "reason": "No observations or candidates could be encoded in the configured search space.",
            "basis": None,
            "explained_variance": [],
            "background": [],
            "steps": [],
            "candidates": [],
            "heatmap": {"rows": []},
        }

    coordinates, explained_variance = _pca_coordinates(
        np.vstack([encoded for _, _, encoded in records])
    )
    background = []
    steps = []
    candidate_points = []
    for (kind, payload, _), coordinate in zip(records, coordinates, strict=True):
        payload = dict(payload)
        payload["x"] = float(coordinate[0])
        payload["y"] = float(coordinate[1])
        if kind == "background":
            background.append(payload)
        elif kind == "step":
            steps.append(payload)
        elif kind == "candidate":
            candidate_points.append(payload)

    return {
        "available": bool(steps),
        "reason": None
        if steps
        else "No observations could be encoded in the configured search space.",
        "basis": "PCA of normalized GP/search-space encoding, including feasible background samples",
        "explained_variance": explained_variance,
        "background": background,
        "steps": steps,
        "candidates": candidate_points,
        "heatmap": _sequence_heatmap(space, observations),
    }


def _sequence_heatmap(
    space: SearchSpace, observations: list[Observation]
) -> dict[str, Any]:
    """Build normalized per-run feature rows for the search-sequence heatmap."""
    row_values: dict[str, list[Any]] = {
        name: [] for name, *_ in _SEQUENCE_MATRIX_FEATURES
    }
    run_ids = []
    iterations = []
    for index, observation in enumerate(observations, start=1):
        run_ids.append(
            observation.run_id or Path(observation.source_file).stem or f"run-{index}"
        )
        iterations.append(index)
        try:
            parameters = _project_parameters(space, observation.parameters)
            diagnostics = space.diagnostics(parameters)
        except ValueError:
            parameters = {}
            diagnostics = {}
        metrics = {"solve_time_sec": _solve_time_or_none(observation)}
        for name, _, source, key, _ in _SEQUENCE_MATRIX_FEATURES:
            if source == "metric":
                value = metrics.get(key)
            elif source == "diagnostic":
                value = diagnostics.get(key)
            elif source == "derived":
                value = _tuple_volume(parameters.get(key))
            else:
                value = parameters.get(key)
            row_values[name].append(value)

    rows = []
    for name, label, _, _, log_scale in _SEQUENCE_MATRIX_FEATURES:
        raw_values = row_values[name]
        numeric_values = [_finite_float(value) for value in raw_values]
        finite_values = [
            value
            for value in numeric_values
            if value is not None and (not log_scale or value > 0.0)
        ]
        if log_scale:
            scaled_values = [math.log(value) for value in finite_values]
        else:
            scaled_values = list(finite_values)
        low = min(scaled_values) if scaled_values else None
        high = max(scaled_values) if scaled_values else None
        cells = []
        for index, raw in enumerate(raw_values):
            numeric = _finite_float(raw)
            normalized = None
            if (
                numeric is not None
                and low is not None
                and high is not None
                and (not log_scale or numeric > 0.0)
            ):
                scaled = math.log(numeric) if log_scale else numeric
                normalized = 0.5 if high == low else (scaled - low) / (high - low)
            cells.append(
                {
                    "iteration": iterations[index],
                    "run_id": run_ids[index],
                    "raw": raw,
                    "normalized": normalized,
                }
            )
        rows.append(
            {"name": name, "label": label, "log_scale": log_scale, "cells": cells}
        )
    return {"rows": rows}


def _pca_coordinates(x: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Return two principal-component coordinates and explained variance."""
    if x.ndim != 2 or x.shape[0] == 0:
        return np.zeros((0, 2), dtype=float), []
    centered = x - np.mean(x, axis=0, keepdims=True)
    if x.shape[0] == 1 or not np.any(centered):
        return np.zeros((x.shape[0], 2), dtype=float), [0.0, 0.0]
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    n_components = min(2, vt.shape[0])
    coordinates = centered @ vt[:n_components].T
    if n_components < 2:
        coordinates = np.column_stack([coordinates, np.zeros(x.shape[0], dtype=float)])
    variance = singular_values**2
    total_variance = float(np.sum(variance))
    explained = [0.0, 0.0]
    if total_variance > 0.0:
        for index in range(min(2, len(variance))):
            explained[index] = float(variance[index] / total_variance)
    return coordinates[:, :2], explained


def _gp_model_view(
    space: SearchSpace,
    observations: list[Observation],
    candidates: list[Candidate],
    invalid_penalty: float,
) -> dict[str, Any]:
    """Build GP predictions, projections, calibration, and memory data."""
    seed = _candidate_seed(candidates)
    xi = _candidate_xi(candidates)
    empirical_memory_guard = _empirical_memory_guard(space, observations)
    memory_frontier = _memory_frontier(space, observations, candidates)
    surrogate = fit_surrogate(
        space,
        observations,
        invalid_penalty=invalid_penalty,
        seed=seed,
        min_observations=5,
    )
    if surrogate is None:
        return {
            "available": False,
            "reason": "Need at least five encodable observations before fitting the GP model view.",
            "n_training": 0,
            "kernel": None,
            "fit_warning_count": 0,
            "fit_warnings": [],
            "calibration": [],
            "features": [],
            "local_reference": None,
            "local_reason": "Need at least five encodable observations before fitting the GP model view.",
            "local_directions": [],
            "empirical_memory_guard": empirical_memory_guard,
            "memory_frontier": memory_frontier,
        }

    pool = _gp_projection_pool(space, seed, 900, empirical_memory_guard)
    pool_predictions = _gp_prediction_records(space, surrogate, pool, xi)
    candidate_predictions = _gp_prediction_records(
        space,
        surrogate,
        [candidate.parameters for candidate in candidates],
        xi,
        labels=[f"candidate-{index}" for index, _ in enumerate(candidates, start=1)],
    )
    feature_payloads = []
    for name, label in _GP_PROJECTION_FEATURES:
        projection = _binned_gp_projection(name, pool_predictions)
        observed = _feature_observation_points(
            space, observations, name, invalid_penalty
        )
        candidate_points = _feature_candidate_points(name, candidate_predictions)
        if projection or observed or candidate_points:
            feature_payloads.append(
                {
                    "name": name,
                    "label": label,
                    "projection": projection,
                    "observations": observed,
                    "candidates": candidate_points,
                }
            )

    local_view = _local_direction_importance(
        space, observations, surrogate, invalid_penalty
    )

    return {
        "available": True,
        "reason": None,
        "n_training": len(surrogate.observations),
        "n_timed": sum(
            observation.has_valid_timing for observation in surrogate.observations
        ),
        "kernel": surrogate.kernel,
        "fit_warning_count": len(surrogate.fit_warnings),
        "fit_warnings": list(surrogate.fit_warnings[:12]),
        "calibration": _gp_calibration(space, observations, surrogate, invalid_penalty),
        "features": feature_payloads,
        "local_reference": local_view["reference"],
        "local_reason": local_view["reason"],
        "local_directions": local_view["directions"],
        "empirical_memory_guard": empirical_memory_guard,
        "memory_frontier": memory_frontier,
    }


def _candidate_seed(candidates: list[Candidate]) -> int:
    """Return the first finite acquisition seed, defaulting to one."""
    for candidate in candidates:
        seed = candidate.acquisition.get("seed")
        if isinstance(seed, (int, float)) and math.isfinite(seed):
            return int(seed)
    return 1


def _candidate_xi(candidates: list[Candidate]) -> float:
    """Return the first finite acquisition exploration offset, defaulting to 0.01."""
    for candidate in candidates:
        xi = candidate.acquisition.get("xi")
        if isinstance(xi, (int, float)) and math.isfinite(xi):
            return float(xi)
    return 0.01


def _gp_projection_pool(
    space: SearchSpace,
    seed: int,
    count: int,
    empirical_memory_guard: dict[str, Any],
) -> list[dict[str, Any]]:
    """Sample distinct feasible candidates for dashboard GP projections."""
    rng = np.random.default_rng(seed + 1009)
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempts = 0
    while len(pool) < count and attempts < count * 200:
        attempts += 1
        try:
            candidate = space.sample(rng)
        except RuntimeError:
            break
        if empirical_memory_guard and not _passes_empirical_memory_guard(
            space, candidate, empirical_memory_guard
        ):
            continue
        key = canonical_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        pool.append(candidate)
    return pool


def _gp_prediction_records(
    space: SearchSpace,
    surrogate: Any,
    candidates: list[dict[str, Any]],
    xi: float,
    labels: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate GP mean, interval, and expected improvement for candidates."""
    encoded = []
    records: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        try:
            parameters = _project_parameters(space, candidate)
            x = space.encode(parameters)
            diagnostics = space.diagnostics(parameters)
        except ValueError:
            continue
        encoded.append(x)
        records.append(
            {
                "label": labels[index] if labels and index < len(labels) else None,
                "parameters": parameters,
                "diagnostics": diagnostics,
            }
        )
    if not encoded:
        return []

    x_pool = np.vstack(encoded)
    mu_log, sigma_log = surrogate.predict_log(x_pool)
    mu_scaled, sigma_scaled = surrogate.predict_scaled(x_pool)
    best_scaled = float(np.min(surrogate.y_train_scaled))
    expected_improvement = _expected_improvement_for_minimization(
        mu_scaled, sigma_scaled, best_scaled, xi
    )
    for index, record in enumerate(records):
        lower, upper = _gp_interval_seconds(
            float(mu_log[index]), float(sigma_log[index])
        )
        record.update(
            {
                "mean_sec": _safe_exp(float(mu_log[index])),
                "lower_sec": lower,
                "upper_sec": upper,
                "sigma_log": float(sigma_log[index]),
                "expected_improvement_scaled": float(expected_improvement[index]),
            }
        )
    return records


def _gp_calibration(
    space: SearchSpace,
    observations: list[Observation],
    surrogate: Any,
    invalid_penalty: float,
) -> list[dict[str, Any]]:
    """Measure GP calibration against observed objectives."""
    observation_index = {
        id(observation): index
        for index, observation in enumerate(observations, start=1)
    }
    calibration = []
    for observation in surrogate.observations:
        if not observation.has_valid_timing:
            continue
        try:
            x = space.encode(
                _project_parameters(space, observation.parameters)
            ).reshape(1, -1)
        except ValueError:
            continue
        mu_log, sigma_log = surrogate.predict_log(x)
        lower, upper = _gp_interval_seconds(float(mu_log[0]), float(sigma_log[0]))
        observed = observation.objective(invalid_penalty)
        calibration.append(
            {
                "iteration": observation_index.get(id(observation)),
                "run_id": observation.run_id or Path(observation.source_file).stem,
                "successful": observation.is_successful,
                "observed_objective_sec": observed,
                "predicted_objective_sec": _safe_exp(float(mu_log[0])),
                "lower_sec": lower,
                "upper_sec": upper,
                "sigma_log": float(sigma_log[0]),
            }
        )
    return calibration


def _local_direction_importance(
    space: SearchSpace,
    observations: list[Observation],
    surrogate: Any,
    invalid_penalty: float,
) -> dict[str, Any]:
    """Estimate local one-step GP sensitivity around the best valid observation."""
    reference_record = _local_reference_observation(
        space, observations, surrogate, invalid_penalty
    )
    if reference_record is None:
        return {
            "reference": None,
            "reason": "No successful timed encodable run is available as a local minimum reference.",
            "directions": [],
        }

    reference_index, reference_observation, reference_parameters = reference_record
    reference_prediction = _gp_predict_candidate(space, surrogate, reference_parameters)
    if reference_prediction is None:
        return {
            "reference": None,
            "reason": "Could not evaluate the GP at the current best observed run.",
            "directions": [],
        }

    reference_mean = float(reference_prediction["mean_sec"])
    length_scales = _encoded_length_scales_by_name(space, surrogate)
    directions = []
    for direction in _local_neighbor_directions(space, reference_parameters):
        neighbor_predictions = []
        for neighbor in direction["neighbors"]:
            prediction = _gp_predict_candidate(space, surrogate, neighbor["parameters"])
            if prediction is None:
                continue
            mean_sec = float(prediction["mean_sec"])
            neighbor_predictions.append(
                {
                    "value": neighbor["value"],
                    "parameters": neighbor["parameters"],
                    "predicted_sec": mean_sec,
                    "delta_sec": mean_sec - reference_mean,
                    "lower_sec": prediction["lower_sec"],
                    "upper_sec": prediction["upper_sec"],
                }
            )

        length_scale = length_scales.get(str(direction["name"]))
        if not neighbor_predictions:
            directions.append(
                {
                    "name": direction["name"],
                    "label": direction["label"],
                    "source": direction["source"],
                    "reference_value": direction["reference_value"],
                    "classification": "constrained",
                    "classification_label": "constrained",
                    "evidence": "no valid one-step neighbor satisfies the current constraints",
                    "neighbor_count": 0,
                    "local_importance_sec": None,
                    "local_importance_fraction": None,
                    "best_neighbor": None,
                    "worst_neighbor": None,
                    "encoded_length_scale": length_scale,
                    "length_scale_evidence": _length_scale_evidence(length_scale),
                }
            )
            continue

        best_neighbor = min(
            neighbor_predictions, key=lambda item: item["predicted_sec"]
        )
        worst_neighbor = max(
            neighbor_predictions, key=lambda item: item["predicted_sec"]
        )
        local_importance = max(
            abs(float(item["delta_sec"])) for item in neighbor_predictions
        )
        local_fraction = (
            local_importance / reference_mean if reference_mean > 0 else None
        )
        classification, classification_label, evidence = (
            _local_importance_classification(
                best_delta=float(best_neighbor["delta_sec"]),
                reference_mean=reference_mean,
                local_importance_fraction=local_fraction,
                neighbor_count=len(neighbor_predictions),
            )
        )
        directions.append(
            {
                "name": direction["name"],
                "label": direction["label"],
                "source": direction["source"],
                "reference_value": direction["reference_value"],
                "classification": classification,
                "classification_label": classification_label,
                "evidence": evidence,
                "neighbor_count": len(neighbor_predictions),
                "local_importance_sec": local_importance,
                "local_importance_fraction": local_fraction,
                "best_neighbor": _neighbor_summary(best_neighbor),
                "worst_neighbor": _neighbor_summary(worst_neighbor),
                "encoded_length_scale": length_scale,
                "length_scale_evidence": _length_scale_evidence(length_scale),
            }
        )

    directions.sort(
        key=lambda item: (
            item["classification"] == "constrained",
            -_sort_float(item.get("local_importance_fraction"), default=0.0),
            str(item["name"]),
        )
    )
    return {
        "reference": {
            "iteration": reference_index,
            "run_id": reference_observation.run_id
            or Path(reference_observation.source_file).stem
            or f"run-{reference_index}",
            "observed_objective_sec": reference_observation.objective(invalid_penalty),
            "predicted_sec": reference_mean,
            "lower_sec": reference_prediction["lower_sec"],
            "upper_sec": reference_prediction["upper_sec"],
            "parameters": _ordered_parameters(space, reference_parameters),
        },
        "reason": None,
        "directions": directions,
    }


def _local_reference_observation(
    space: SearchSpace,
    observations: list[Observation],
    surrogate: Any,
    invalid_penalty: float,
) -> tuple[int, Observation, dict[str, Any]] | None:
    """Return the best successful timed observation encodable by the space."""
    surrogate_ids = {id(observation) for observation in surrogate.observations}
    successful = []
    fallback = []
    for index, observation in enumerate(observations, start=1):
        if id(observation) not in surrogate_ids or not observation.has_valid_timing:
            continue
        try:
            parameters = _project_parameters(space, observation.parameters)
            space.encode(parameters)
        except ValueError:
            continue
        item = (observation.objective(invalid_penalty), index, observation, parameters)
        if observation.is_successful:
            successful.append(item)
        else:
            fallback.append(item)
    rows = successful or fallback
    if not rows:
        return None
    _, index, observation, parameters = min(rows, key=lambda item: (item[0], item[1]))
    return index, observation, parameters


def _gp_predict_candidate(
    space: SearchSpace, surrogate: Any, parameters: dict[str, Any]
) -> dict[str, float] | None:
    """Return GP mean and interval seconds for one candidate."""
    try:
        x = space.encode(parameters).reshape(1, -1)
        mu_log, sigma_log = surrogate.predict_log(x)
    except ValueError:
        return None
    mean_sec = _safe_exp(float(mu_log[0]))
    lower, upper = _gp_interval_seconds(float(mu_log[0]), float(sigma_log[0]))
    return {
        "mean_sec": mean_sec,
        "lower_sec": lower,
        "upper_sec": upper,
        "sigma_log": float(sigma_log[0]),
    }


def _local_neighbor_directions(
    space: SearchSpace, reference: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return valid one-step parameter perturbations around a local reference."""
    directions = []
    for spec in space.parameters:
        value = reference.get(spec.name)
        if spec.kind == "int_tuple" and isinstance(value, list):
            for index in range(int(spec.length or len(value))):
                if index >= len(value):
                    continue
                neighbors = []
                for local_value in _local_numeric_values(spec, value[index], index):
                    candidate = _copy_parameters(reference)
                    tuple_value = list(candidate[spec.name])
                    tuple_value[index] = local_value
                    candidate[spec.name] = tuple_value
                    if _is_valid_local_candidate(space, candidate):
                        neighbors.append(
                            {"value": local_value, "parameters": candidate}
                        )
                directions.append(
                    {
                        "name": f"{spec.name}[{index}]",
                        "label": f"{_readable_name(spec.name)}[{index}]",
                        "source": "one-step local parameter move",
                        "reference_value": value[index],
                        "neighbors": _unique_neighbors(neighbors),
                    }
                )
        else:
            neighbors = []
            for local_value in _local_numeric_values(spec, value, None):
                candidate = _copy_parameters(reference)
                candidate[spec.name] = local_value
                if _is_valid_local_candidate(space, candidate):
                    neighbors.append({"value": local_value, "parameters": candidate})
            directions.append(
                {
                    "name": spec.name,
                    "label": _readable_name(spec.name),
                    "source": "one-step local parameter move",
                    "reference_value": value,
                    "neighbors": _unique_neighbors(neighbors),
                }
            )
    return directions


def _local_numeric_values(spec: Any, value: Any, tuple_index: int | None) -> list[Any]:
    """Return nearby permitted scalar, tuple, or categorical values."""
    if spec.choices is not None and spec.kind != "int_tuple":
        return [
            _copy_value(choice)
            for choice in spec.choices
            if _choice_sort_key(choice) != _choice_sort_key(value)
        ]

    if spec.kind in {"int", "int_tuple"}:
        if not isinstance(value, (int, float)):
            return []
        if spec.kind == "int_tuple" and tuple_index is not None:
            low, high = spec._tuple_int_bounds(tuple_index)
        else:
            low, high = spec._int_bounds()
        step = int(spec.step or 1)
        candidates = [int(value) - step, int(value) + step]
        if spec.require_divides is not None and tuple_index is not None:
            dimension = int(spec.require_divides[tuple_index])
            candidates = [
                candidate
                for candidate in candidates
                if candidate != 0 and dimension % candidate == 0
            ]
        return [
            candidate
            for candidate in candidates
            if low <= candidate <= high and candidate != int(value)
        ]

    if spec.kind in {"float", "log_float"}:
        numeric = _finite_float(value)
        if numeric is None:
            return []
        low, high = spec._float_bounds()
        if spec.log_scale:
            if numeric <= 0:
                return []
            delta = 0.10 * max(math.log(high) - math.log(low), 1e-12)
            raw_candidates = [
                math.exp(math.log(numeric) - delta),
                math.exp(math.log(numeric) + delta),
            ]
        else:
            delta = 0.10 * max(high - low, 1e-12)
            raw_candidates = [numeric - delta, numeric + delta]
        float_candidates = [
            float(min(max(candidate, low), high)) for candidate in raw_candidates
        ]
        return [
            candidate
            for candidate in float_candidates
            if not math.isclose(candidate, numeric)
        ]

    if spec.kind == "categorical" and spec.choices is not None:
        return [
            _copy_value(choice)
            for choice in spec.choices
            if _choice_sort_key(choice) != _choice_sort_key(value)
        ]

    return []


def _is_valid_local_candidate(space: SearchSpace, candidate: dict[str, Any]) -> bool:
    """Return whether candidate can be encoded and satisfies hard constraints."""
    try:
        space.encode(candidate)
        return space.is_valid(candidate)
    except ValueError:
        return False


def _unique_neighbors(neighbors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """De-duplicate local candidate records by parameter key."""
    seen = set()
    unique = []
    for neighbor in neighbors:
        key = canonical_key(neighbor["parameters"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(neighbor)
    return unique


def _neighbor_summary(neighbor: dict[str, Any]) -> dict[str, Any]:
    """Return display fields for one predicted local neighbor."""
    return {
        "value": neighbor["value"],
        "predicted_sec": neighbor["predicted_sec"],
        "delta_sec": neighbor["delta_sec"],
        "lower_sec": neighbor["lower_sec"],
        "upper_sec": neighbor["upper_sec"],
    }


def _local_importance_classification(
    *,
    best_delta: float,
    reference_mean: float,
    local_importance_fraction: float | None,
    neighbor_count: int,
) -> tuple[str, str, str]:
    """Classify local GP sensitivity from one-step prediction changes."""
    if neighbor_count == 0:
        return "constrained", "constrained", "no valid local perturbation"
    if local_importance_fraction is None:
        return "undersampled", "undetermined", "local GP change could not be normalized"
    best_delta_fraction = best_delta / reference_mean if reference_mean > 0 else 0.0
    if best_delta_fraction <= -0.02:
        return (
            "improvement",
            "better neighbor",
            "GP predicts a neighboring move may improve the current best point",
        )
    if local_importance_fraction <= 0.02:
        return (
            "flat",
            "locally flat",
            "all valid one-step moves change the GP prediction by less than 2%",
        )
    if local_importance_fraction <= 0.05:
        return "weak", "weak local effect", "largest one-step GP change is below 5%"
    if local_importance_fraction <= 0.15:
        return (
            "important",
            "important",
            "largest one-step GP change is between 5% and 15%",
        )
    return "dominant", "dominant", "largest one-step GP change is above 15%"


def _copy_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    """Return parameters with list values copied."""
    return {name: _copy_value(value) for name, value in parameters.items()}


def _copy_value(value: Any) -> Any:
    """Copy a list value and otherwise return the scalar value."""
    return list(value) if isinstance(value, list) else value


def _choice_sort_key(value: Any) -> str:
    """Return a stable key for ordering categorical choices."""
    return json.dumps(value, sort_keys=True)


def _encoded_length_scales_by_name(
    space: SearchSpace, surrogate: Any
) -> dict[str, float]:
    """Map fitted GP length scales to encoded feature names."""
    length_scales = _surrogate_length_scales(surrogate)
    if length_scales is None:
        return {}
    names = _encoded_dimension_names(space)
    return {
        name: float(length_scales[index])
        for index, name in enumerate(names)
        if index < len(length_scales) and math.isfinite(float(length_scales[index]))
    }


def _surrogate_length_scales(surrogate: Any) -> np.ndarray | None:
    """Extract length scales matching the surrogate input dimension."""
    expected = int(getattr(surrogate.x_train, "shape", [0, 0])[1])
    if expected <= 0:
        return None
    return _kernel_length_scales(getattr(surrogate.gp, "kernel_", None), expected)


def _kernel_length_scales(kernel: Any, expected: int) -> np.ndarray | None:
    """Recursively locate a length-scale vector in a GP kernel."""
    if kernel is None:
        return None
    if hasattr(kernel, "length_scale"):
        values = np.asarray(getattr(kernel, "length_scale"), dtype=float).ravel()
        if values.size == expected:
            return values
    for child_name in ("k1", "k2", "kernel", "base_kernel"):
        child = getattr(kernel, child_name, None)
        child_values = _kernel_length_scales(child, expected)
        if child_values is not None:
            return child_values
    return None


def _encoded_dimension_names(space: SearchSpace) -> list[str]:
    """Return names in the order used by the GP encoding."""
    names: list[str] = []
    for spec in space.parameters:
        if spec.kind == "int_tuple":
            length = int(spec.length or 0)
            names.extend(f"{spec.name}[{index}]" for index in range(length))
        else:
            names.append(spec.name)
    names.extend(spec.name for spec in space.derived_features)
    return names


def _length_scale_evidence(value: float | None) -> str:
    """Return a qualitative label for an encoded GP length scale."""
    if value is None:
        return "not a direct encoded GP dimension"
    if value >= 50.0:
        return "very long encoded length scale"
    if value >= 20.0:
        return "long encoded length scale"
    if value >= 5.0:
        return "moderate encoded length scale"
    return "short encoded length scale"


def _sort_float(value: Any, default: float = float("inf")) -> float:
    """Return a finite numeric sort key or a fallback."""
    finite = _finite_float(value)
    return finite if finite is not None else default


def _readable_name(name: str) -> str:
    """Convert a machine parameter name into a display label."""
    return name.replace("_", " ").replace(".", " ")


def _binned_gp_projection(
    name: str, predictions: list[dict[str, Any]], max_bins: int = 48
) -> list[dict[str, Any]]:
    """Bin GP predictions by one feature for a compact plot."""
    rows = []
    for prediction in predictions:
        x_value = _gp_feature_value(
            name, prediction["parameters"], prediction["diagnostics"]
        )
        if x_value is None:
            continue
        mean_sec = prediction.get("mean_sec")
        lower_sec = prediction.get("lower_sec")
        upper_sec = prediction.get("upper_sec")
        expected_improvement = prediction.get("expected_improvement_scaled")
        if not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in [mean_sec, lower_sec, upper_sec]
        ):
            continue
        rows.append(
            {
                "x": float(x_value),
                "mean_log": math.log(max(float(cast(int | float, mean_sec)), 1e-300)),
                "lower_log": math.log(max(float(cast(int | float, lower_sec)), 1e-300)),
                "upper_log": math.log(max(float(cast(int | float, upper_sec)), 1e-300)),
                "expected_improvement_scaled": float(expected_improvement or 0.0),
            }
        )
    if not rows:
        return []

    rows.sort(key=lambda row: row["x"])
    bin_size = max(1, math.ceil(len(rows) / max_bins))
    points = []
    for start in range(0, len(rows), bin_size):
        chunk = rows[start : start + bin_size]
        x_values = [row["x"] for row in chunk]
        points.append(
            {
                "x": float(np.median(x_values)),
                "mean_sec": _safe_exp(
                    float(np.mean([row["mean_log"] for row in chunk]))
                ),
                "lower_sec": _safe_exp(
                    float(np.mean([row["lower_log"] for row in chunk]))
                ),
                "upper_sec": _safe_exp(
                    float(np.mean([row["upper_log"] for row in chunk]))
                ),
                "expected_improvement_scaled": float(
                    max(row["expected_improvement_scaled"] for row in chunk)
                ),
                "n": len(chunk),
            }
        )
    return points


def _feature_observation_points(
    space: SearchSpace,
    observations: list[Observation],
    name: str,
    invalid_penalty: float,
) -> list[dict[str, Any]]:
    """Return observed objectives positioned by one display feature."""
    points = []
    for index, observation in enumerate(observations, start=1):
        try:
            parameters = _project_parameters(space, observation.parameters)
            diagnostics = space.diagnostics(parameters)
        except ValueError:
            continue
        x_value = _gp_feature_value(name, parameters, diagnostics)
        if x_value is None:
            continue
        points.append(
            {
                "x": float(x_value),
                "objective_sec": _objective_or_none(observation, invalid_penalty),
                "iteration": index,
                "run_id": observation.run_id
                or Path(observation.source_file).stem
                or f"run-{index}",
                "successful": observation.is_successful,
                "oom_error": bool(observation.metrics.get("oom_error")),
                "memory_failure_family": observation.metrics.get(
                    "memory_failure_family"
                ),
            }
        )
    return points


def _feature_candidate_points(
    name: str, predictions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return proposed candidates positioned by one display feature."""
    points = []
    for prediction in predictions:
        x_value = _gp_feature_value(
            name, prediction["parameters"], prediction["diagnostics"]
        )
        if x_value is None:
            continue
        points.append(
            {
                "x": float(x_value),
                "label": prediction.get("label"),
                "predicted_sec": prediction.get("mean_sec"),
                "lower_sec": prediction.get("lower_sec"),
                "upper_sec": prediction.get("upper_sec"),
                "expected_improvement_scaled": prediction.get(
                    "expected_improvement_scaled"
                ),
            }
        )
    return points


def _memory_frontier(
    space: SearchSpace,
    observations: list[Observation],
    candidates: list[Candidate],
) -> dict[str, Any]:
    """Return observed and proposed points on the tracked-memory frontier."""
    runs = []
    for index, observation in enumerate(observations, start=1):
        try:
            parameters = _project_parameters(space, observation.parameters)
            diagnostics = space.diagnostics(parameters)
        except ValueError:
            continue
        tracked = _finite_float(diagnostics.get("tracked_gpu_memory_gib_estimate"))
        little_entries = _finite_float(diagnostics.get("little_operator_entries"))
        if tracked is None or little_entries is None:
            continue
        runs.append(
            {
                "iteration": index,
                "run_id": observation.run_id
                or Path(observation.source_file).stem
                or f"run-{index}",
                "tracked_gib": tracked,
                "little_operator_entries": little_entries,
                "successful": observation.is_successful,
                "oom_error": bool(observation.metrics.get("oom_error")),
                "memory_failure_family": observation.metrics.get(
                    "memory_failure_family"
                ),
            }
        )

    candidate_points = []
    for index, candidate in enumerate(candidates, start=1):
        try:
            parameters = _project_parameters(space, candidate.parameters)
            diagnostics = space.diagnostics(parameters)
        except ValueError:
            continue
        tracked = _finite_float(diagnostics.get("tracked_gpu_memory_gib_estimate"))
        little_entries = _finite_float(diagnostics.get("little_operator_entries"))
        if tracked is None or little_entries is None:
            continue
        candidate_points.append(
            {
                "label": f"candidate-{index}",
                "tracked_gib": tracked,
                "little_operator_entries": little_entries,
            }
        )
    return {"runs": runs, "candidates": candidate_points}


def _gp_feature_value(
    name: str,
    parameters: dict[str, Any],
    diagnostics: dict[str, Any],
    space: SearchSpace | None = None,
) -> float | None:
    """Return a numeric parameter, diagnostic, or derived feature value."""
    if name in diagnostics:
        return _finite_float(diagnostics.get(name))
    value = parameters.get(name)
    if isinstance(value, (int, float)):
        return _finite_float(value)
    if match := re.fullmatch(r"(.+)\[(\d+)\]", name):
        tuple_value = parameters.get(match.group(1))
        index = int(match.group(2))
        if isinstance(tuple_value, list) and 0 <= index < len(tuple_value):
            return _finite_float(tuple_value[index])
    if space is not None:
        for spec in space.derived_features:
            if spec.name == name:
                return _finite_float(spec.value(parameters))
    if name == "sap.bs_volume":
        return _tuple_volume(parameters.get("sap.bs"))
    if name == "deflation_subspace.bs_volume":
        return _tuple_volume(parameters.get("deflation_subspace.bs"))
    return None


def _tuple_volume(value: Any) -> float | None:
    """Return the product of a finite numeric tuple, or None."""
    if not isinstance(value, list):
        return None
    numeric = [_finite_float(item) for item in value]
    if any(item is None for item in numeric):
        return None
    return float(math.prod(item for item in numeric if item is not None))


def _gp_interval_seconds(mu_log: float, sigma_log: float) -> tuple[float, float]:
    """Return a two-standard-deviation GP interval in seconds."""
    return _safe_exp(mu_log - 2.0 * sigma_log), _safe_exp(mu_log + 2.0 * sigma_log)


def _safe_exp(value: float) -> float:
    """Exponentiate a value while clamping overflow and underflow."""
    if not math.isfinite(value):
        return 1e300
    return float(math.exp(min(max(value, -745.0), 690.0)))


def _finite_float(value: Any) -> float | None:
    """Return a finite numeric value as float, or None."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _solve_time_or_none(observation: Observation) -> float | None:
    """Return the valid measured solver time, or None."""
    if not observation.has_valid_timing:
        return None
    return observation.solve_time_sec


def _objective_or_none(
    observation: Observation, invalid_penalty: float
) -> float | None:
    """Return the timed objective with invalid-run penalty, or None."""
    if not observation.has_valid_timing:
        return None
    return observation.objective(invalid_penalty)


def _input_text(space: SearchSpace, parameters: dict[str, Any]) -> str:
    """Render compact input sections for dashboard display."""
    return render_input_sections(space, parameters).rstrip()


def _ordered_parameters(
    space: SearchSpace, parameters: dict[str, Any]
) -> dict[str, Any]:
    """Return parameters in fixed then tunable search-space order."""
    ordered = {}
    for name in list(space.fixed_parameters) + space.tunable_names:
        if name in parameters:
            ordered[name] = parameters[name]
    for name in sorted(parameters):
        if name not in ordered:
            ordered[name] = parameters[name]
    return ordered


def _dashboard_context(
    space: SearchSpace, observations: list[Observation]
) -> dict[str, Any]:
    """Merge fixed campaign context with first-seen parsed run context."""
    context = dict(space.fixed_context)
    for observation in observations:
        context.update(
            {
                key: value
                for key, value in observation.context.items()
                if key not in context
            }
        )
    return context


def _dashboard_explanations(space: SearchSpace) -> dict[str, str]:
    """Return tooltip explanations for dashboard fields."""
    explanations = dict(_EXPLANATIONS)
    for spec in space.parameters:
        detail = _parameter_detail(spec)
        if detail:
            explanations[spec.name] = (
                f"{explanations.get(spec.name, _readable_name(spec.name))} {detail}"
            )
        if spec.kind == "int_tuple":
            for index in range(int(spec.length or 0)):
                key = f"{spec.name}[{index}]"
                explanations[key] = (
                    f"Component {index} of {spec.name}. {explanations.get(spec.name, '')}".strip()
                )
    for name in space.fixed_parameters:
        explanations.setdefault(
            name,
            f"Fixed input parameter {name}; it is rendered but not varied by the optimizer.",
        )
    for derived_spec in space.derived_features:
        explanations.setdefault(
            derived_spec.name,
            f"Derived GP feature computed from {derived_spec.source}.",
        )
    return explanations


def _parameter_detail(spec: Any) -> str:
    """Describe configured parameter bounds, choices, and baseline."""
    details = []
    if spec.bounds is not None:
        low, high = spec.bounds
        details.append(f"Configured bounds: {low:g} to {high:g}.")
    if spec.choices is not None:
        details.append(
            f"Allowed choices: {', '.join(str(choice) for choice in spec.choices)}."
        )
    if spec.step is not None:
        details.append(f"Sampling step: {spec.step}.")
    if spec.baseline is not None:
        details.append(f"Baseline: {spec.baseline}.")
    if spec.require_divides is not None:
        details.append(
            "Each tuple component is sampled so it divides the local lattice component inferred from global.h."
        )
    return " ".join(details)


def _parameter_series(
    space: SearchSpace, observations: list[Observation]
) -> list[dict[str, Any]]:
    """Return flattened numeric parameter histories for plotting."""
    names = space.tunable_names
    flattened: dict[str, list[dict[str, Any]]] = {}
    for index, observation in enumerate(observations, start=1):
        for name in names:
            if name not in observation.parameters:
                continue
            for flat_name, raw, numeric in _flatten_parameter(
                name, observation.parameters[name]
            ):
                if numeric is None:
                    continue
                flattened.setdefault(flat_name, []).append(
                    {
                        "iteration": index,
                        "run_id": observation.run_id
                        or Path(observation.source_file).stem
                        or f"run-{index}",
                        "raw": raw,
                        "value": numeric,
                    }
                )
    return [
        {"name": name, "points": points} for name, points in sorted(flattened.items())
    ]


def _flatten_parameter(name: str, value: Any) -> list[tuple[str, Any, float | None]]:
    """Flatten a scalar or tuple parameter into labeled plot values."""
    if isinstance(value, list):
        return [
            (f"{name}[{index}]", item, _numeric_value(item))
            for index, item in enumerate(value)
        ]
    return [(name, value, _numeric_value(value))]


def _numeric_value(value: Any) -> float | None:
    """Return a scalar value as float when numeric."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _candidate_record(
    space: SearchSpace, index: int, candidate: Candidate
) -> dict[str, Any]:
    """Return one candidate record with rendered input and diagnostics."""
    acquisition = candidate.acquisition
    return {
        "index": index,
        "label": f"candidate-{index}",
        "parameters": _ordered_parameters(space, candidate.parameters),
        "input_text": _input_text(space, candidate.parameters),
        "diagnostics": space.diagnostics(candidate.parameters),
        "acquisition": acquisition,
        "predicted_solve_time_sec": acquisition.get("predicted_solve_time_sec"),
        "mode": acquisition.get("mode"),
    }


def _format_status(value: Any) -> str | None:
    """Format a solver status list or scalar for dashboard display."""
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    if value is None:
        return None
    return str(value)
