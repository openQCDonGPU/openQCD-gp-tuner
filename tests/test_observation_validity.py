import math

import numpy as np
import pytest

from openqcd_gp_tuner.model import Observation
from openqcd_gp_tuner.optimizer import _objective_values


@pytest.mark.parametrize(
    "timing", [None, 0, -1, math.nan, math.inf, -math.inf, "bad", []]
)
def test_invalid_timing_is_not_success_or_fast_objective(timing: object) -> None:
    observation = Observation("invalid", {}, {"solve_time_sec": timing})
    assert not observation.has_valid_timing
    assert not observation.is_successful
    assert math.isnan(observation.objective())
    valid = Observation("valid", {}, {"solve_time_sec": 4.0})
    np.testing.assert_array_equal(
        _objective_values([valid, observation], 10.0), [4.0, 40.0]
    )
    np.testing.assert_array_equal(_objective_values([observation], 10.0), [10.0])


def test_valid_primary_and_average_timing_precedence() -> None:
    for metrics in [
        {"solve_time_sec": 2.0},
        {"average_time_sec": 2.0},
        {"solve_time_sec": 2.0, "average_time_sec": 3.0},
    ]:
        observation = Observation("valid", {}, metrics)
        assert observation.has_valid_timing
        assert observation.is_successful
        assert observation.objective() == 2.0
    invalid_primary = Observation(
        "invalid", {}, {"solve_time_sec": 0, "average_time_sec": 3.0}
    )
    assert not invalid_primary.has_valid_timing


@pytest.mark.parametrize(
    "failure",
    [
        {"oom_error": True},
        {"runtime_error": "aborted"},
        {"solver_failed": 1},
        {"ifail_values": [0, 1]},
    ],
)
def test_positive_timing_failure_penalty_is_preserved(
    failure: dict[str, object],
) -> None:
    observation = Observation("failed", {}, {"solve_time_sec": 2.0, **failure})
    assert observation.has_valid_timing
    assert not observation.is_successful
    assert observation.objective() == 20.0
    np.testing.assert_array_equal(_objective_values([observation], 10.0), [20.0])
