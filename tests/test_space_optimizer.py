from pathlib import Path
from typing import cast

import numpy as np

from openqcd_gp_tuner.model import Observation
from openqcd_gp_tuner.optimizer import (
    OptimizerSettings,
    _empirical_memory_guard,
    _passes_empirical_memory_guard,
    suggest_next,
)
from openqcd_gp_tuner.space import SearchSpace

SPACE_PATH = Path(__file__).parents[1] / "examples" / "search_space.json"


def test_space_samples_dividing_blocks():
    space = SearchSpace.from_file(SPACE_PATH)
    rng = np.random.default_rng(3)

    assert space.fixed_context["isw"] == 0

    for _ in range(100):
        candidate = space.sample(rng)
        for key in ["sap.bs", "deflation_subspace.bs"]:
            blocks = candidate[key]
            assert isinstance(blocks, list)
            for block, local in zip(blocks, space.fixed_context["local_lattice"]):
                assert isinstance(block, int)
                assert local % block == 0
        sap_values = candidate["sap.bs"]
        dfl_values = candidate["deflation_subspace.bs"]
        assert isinstance(sap_values, list) and all(
            isinstance(value, int) for value in sap_values
        )
        assert isinstance(dfl_values, list) and all(
            isinstance(value, int) for value in dfl_values
        )
        sap_blocks = cast(list[int], sap_values)
        dfl_blocks = cast(list[int], dfl_values)
        ns = candidate["deflation_subspace.Ns"]
        gcr_nkv, gcr_nmx = candidate["gcr.nkv"], candidate["gcr.nmx"]
        projection_nkv = candidate["deflation_projection.nkv"]
        projection_nmx = candidate["deflation_projection.nmx_gcr"]
        assert isinstance(ns, int)
        assert isinstance(gcr_nkv, int) and isinstance(gcr_nmx, int)
        assert isinstance(projection_nkv, int) and isinstance(projection_nmx, int)
        assert np.prod(sap_blocks) <= 1024
        assert np.prod(dfl_blocks) <= 1024
        assert ns * np.prod(dfl_blocks) <= 40960
        assert gcr_nkv <= gcr_nmx
        assert projection_nkv <= projection_nmx


def test_derived_block_features_extend_encoding():
    space = SearchSpace.from_file(SPACE_PATH)
    baseline = space.baseline()
    raw_dimension = sum(spec.dimension for spec in space.parameters)

    encoded = space.encode(baseline)

    assert space.is_valid(baseline)
    assert space.derived_feature_names == [
        "sap.bs_volume",
        "sap.bs_max",
        "deflation_subspace.bs_volume",
        "deflation_subspace.bs_max",
    ]
    assert len(encoded) == raw_dimension + 4


def test_large_block_prior_penalty_is_soft_and_progressive():
    space = SearchSpace.from_file(SPACE_PATH)
    baseline = space.baseline()
    medium = dict(baseline)
    medium["sap.bs"] = [8, 8, 8, 8]
    medium["deflation_subspace.bs"] = [8, 8, 8, 8]
    large = dict(baseline)
    large["sap.bs"] = [16, 16, 16, 16]
    large["deflation_subspace.bs"] = [16, 16, 16, 16]

    assert space.acquisition_penalty(baseline) == 0.0
    assert 0.0 < space.acquisition_penalty(medium) < space.acquisition_penalty(large)
    assert not space.is_valid(large)


def test_manual_memory_constrained_ns_value_is_encoded():
    space = SearchSpace.from_file(SPACE_PATH)
    candidate = dict(space.baseline())
    candidate["deflation_subspace.Ns"] = 34
    candidate["deflation_subspace.bs"] = [8, 4, 8, 4]
    candidate["sap.bs"] = [4, 8, 4, 8]
    candidate["deflation_projection.nkv"] = 28
    candidate["deflation_projection.nmx_gcr"] = 56
    candidate["gcr.nkv"] = 12

    assert space.is_valid(candidate)
    assert len(space.encode(candidate)) == sum(
        spec.dimension for spec in space.parameters
    ) + len(space.derived_features)


def test_rejects_observed_gpu_oom_candidate():
    space = SearchSpace.from_file(SPACE_PATH)
    candidate = dict(space.baseline())
    candidate.update(
        {
            "sap.bs": [4, 16, 4, 4],
            "sap.isolv": 0,
            "sap.nmr": 9,
            "sap.ncy": 2,
            "deflation_subspace.bs": [16, 4, 4, 4],
            "deflation_subspace.Ns": 40,
            "deflation_subspace_generation.ninv": 23,
            "deflation_subspace_generation.nmr": 2,
            "deflation_subspace_generation.ncy": 3,
            "deflation_projection.nkv": 44,
            "deflation_projection.nmx": 60,
            "deflation_projection.res": 0.046161953,
            "deflation_projection.nmx_gcr": 48,
            "deflation_projection.res_gcr": 0.13074051,
            "gcr.nkv": 60,
            "gcr.nmx": 100,
            "gcr.istop": 0,
        }
    )

    assert not space.is_valid(candidate)


def test_rejects_observed_little_operator_oom_candidate():
    space = SearchSpace.from_file(SPACE_PATH)
    candidate = dict(space.baseline())
    candidate.update(
        {
            "sap.bs": [4, 4, 4, 4],
            "sap.isolv": 1,
            "sap.nmr": 10,
            "sap.ncy": 5,
            "deflation_subspace.bs": [8, 4, 4, 4],
            "deflation_subspace.Ns": 40,
            "deflation_subspace_generation.ninv": 16,
            "deflation_subspace_generation.nmr": 9,
            "deflation_subspace_generation.ncy": 2,
            "deflation_projection.nkv": 8,
            "deflation_projection.nmx": 48,
            "deflation_projection.res": 0.00082222711,
            "deflation_projection.nmx_gcr": 28,
            "deflation_projection.res_gcr": 0.014617903,
            "gcr.nkv": 16,
            "gcr.nmx": 150,
            "gcr.istop": 0,
        }
    )

    assert not space.is_valid(candidate)


def test_suggests_baseline_without_observations():
    space = SearchSpace.from_file(SPACE_PATH)
    candidate = suggest_next(space, [], OptimizerSettings(seed=4, n_candidates=10))

    assert candidate.acquisition["mode"] == "baseline"
    assert candidate.parameters["sap.bs"] == [4, 4, 4, 4]
    assert candidate.acquisition["prior_penalty"] == 0.0


def test_suggests_space_filling_with_few_observations():
    space = SearchSpace.from_file(SPACE_PATH)
    observation = Observation(
        source_file="baseline.log",
        parameters=space.baseline(),
        metrics={"solve_time_sec": 4.3, "solver_failed": 0, "ifail_values": [0, 0]},
    )

    candidate = suggest_next(
        space, [observation], OptimizerSettings(seed=5, n_candidates=100)
    )

    assert candidate.acquisition["mode"] == "space_filling"
    assert candidate.parameters != observation.parameters
    assert "prior_penalty" in candidate.acquisition
    assert "acquisition_score" in candidate.acquisition


def test_suggest_handles_untimed_oom_observation():
    space = SearchSpace.from_file(SPACE_PATH)
    baseline = space.baseline()
    observations = []
    for index, seconds in enumerate([8.5, 19.4, 64.9, 69.3, 37.4]):
        parameters = dict(baseline)
        parameters["sap.nmr"] = 4 + index
        observations.append(
            Observation(
                source_file=f"timed-{index}.log",
                parameters=parameters,
                metrics={
                    "solve_time_sec": seconds,
                    "solver_failed": 0,
                    "ifail_values": [0, 0],
                },
            )
        )

    oom_parameters = dict(baseline)
    oom_parameters.update(
        {
            "sap.bs": [4, 4, 4, 4],
            "sap.isolv": 1,
            "sap.nmr": 10,
            "sap.ncy": 5,
            "deflation_subspace.bs": [8, 4, 4, 4],
            "deflation_subspace.Ns": 40,
            "deflation_subspace_generation.ninv": 16,
            "deflation_subspace_generation.nmr": 9,
            "deflation_subspace_generation.ncy": 2,
            "deflation_projection.nkv": 8,
            "deflation_projection.nmx": 48,
            "deflation_projection.res": 0.00082222711,
            "deflation_projection.nmx_gcr": 28,
            "deflation_projection.res_gcr": 0.014617903,
            "gcr.nkv": 16,
            "gcr.nmx": 150,
            "gcr.istop": 0,
        }
    )
    observations.append(
        Observation(
            source_file="oom.log",
            parameters=oom_parameters,
            metrics={
                "ifail_values": [],
                "oom_error": True,
                "runtime_error": "cudaCheck: out of memory",
            },
        )
    )

    candidate = suggest_next(
        space,
        observations,
        OptimizerSettings(seed=11, n_candidates=80, random_until=5),
    )

    assert candidate.acquisition["mode"] == "gaussian_process_expected_improvement"
    assert space.is_valid(candidate.parameters)
    assert candidate.parameters != oom_parameters


def test_empirical_memory_guard_uses_stderr_confirmed_oom_frontier():
    space = SearchSpace.from_file(SPACE_PATH)
    oom_parameters = dict(space.baseline())
    oom_parameters.update(
        {
            "sap.bs": [4, 16, 4, 4],
            "sap.isolv": 0,
            "sap.nmr": 4,
            "sap.ncy": 2,
            "deflation_subspace.bs": [16, 4, 4, 4],
            "deflation_subspace.Ns": 32,
            "deflation_subspace_generation.ninv": 17,
            "deflation_subspace_generation.nmr": 8,
            "deflation_subspace_generation.ncy": 3,
            "deflation_projection.nkv": 16,
            "deflation_projection.nmx": 8,
            "deflation_projection.res": 0.019,
            "deflation_projection.nmx_gcr": 48,
            "deflation_projection.res_gcr": 0.13,
            "gcr.nkv": 32,
            "gcr.nmx": 400,
            "gcr.istop": 0,
        }
    )
    observation = Observation(
        source_file="oom.log",
        run_id="oom",
        parameters=oom_parameters,
        metrics={
            "ifail_values": [],
            "oom_error": True,
            "runtime_error": "cudaCheck: out of memory ../modules/little_gpu/Awhat_dble_gpu.cu 112",
            "memory_failure_family": "little_operator",
        },
    )

    guard = _empirical_memory_guard(space, [observation])

    assert (
        guard["thresholds"]["tracked_gpu_memory_gib_estimate"]
        == space.diagnostics(oom_parameters)["tracked_gpu_memory_gib_estimate"]
    )
    assert not _passes_empirical_memory_guard(space, oom_parameters, guard)
    assert _passes_empirical_memory_guard(space, space.baseline(), guard)


def test_empirical_memory_guard_ignores_nonseparating_tracked_oom():
    space = SearchSpace.from_file(SPACE_PATH)
    low_memory_oom = dict(space.baseline())
    low_memory_oom.update(
        {
            "sap.bs": [4, 4, 4, 4],
            "sap.isolv": 0,
            "deflation_subspace.bs": [4, 16, 4, 4],
            "deflation_subspace.Ns": 40,
            "deflation_projection.nkv": 8,
            "deflation_projection.nmx": 52,
            "deflation_projection.nmx_gcr": 8,
            "gcr.nkv": 8,
            "gcr.nmx": 350,
        }
    )
    higher_memory_success = dict(space.baseline())
    higher_memory_success.update(
        {
            "sap.bs": [4, 4, 8, 4],
            "sap.isolv": 1,
            "deflation_subspace.bs": [4, 4, 4, 8],
            "deflation_subspace.Ns": 24,
            "deflation_projection.nkv": 24,
            "deflation_projection.nmx_gcr": 44,
            "gcr.nkv": 36,
            "gcr.nmx": 550,
        }
    )
    observations = [
        Observation(
            source_file="low-memory-oom.log",
            run_id="low-memory-oom",
            parameters=low_memory_oom,
            metrics={
                "ifail_values": [],
                "oom_error": True,
                "runtime_error": "cudaCheck: out of memory ../modules/little_gpu/Awhat_dble_gpu.cu 112",
                "memory_failure_family": "little_operator",
            },
        ),
        Observation(
            source_file="higher-memory-success.log",
            run_id="higher-memory-success",
            parameters=higher_memory_success,
            metrics={"solve_time_sec": 9.4, "solver_failed": 0, "ifail_values": [0, 0]},
        ),
    ]

    guard = _empirical_memory_guard(space, observations)

    assert "tracked_gpu_memory_gib_estimate" not in guard.get("thresholds", {})
