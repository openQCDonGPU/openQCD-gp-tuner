"""Fit a Gaussian-process runtime surrogate and propose openQCD candidates."""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import Candidate, Observation, ParameterValue
from .space import SearchSpace, canonical_key


@dataclass(frozen=True)
class OptimizerSettings:
    """User-facing knobs for one acquisition step."""

    seed: int = 1
    n_candidates: int = 2000
    random_until: int = 5
    xi: float = 0.01
    invalid_penalty: float = 10.0


@dataclass(frozen=True)
class FittedSurrogate:
    """Gaussian-process model fitted to encoded observations.

    The GP is trained on standardized log-objective values. Predictions are
    exposed both in scaled space, where expected improvement is computed, and
    in log-second space, where dashboard/runtime predictions are easier to
    interpret.
    """

    gp: Any
    scaler: Any
    observations: tuple[Observation, ...]
    x_train: np.ndarray
    y_train_raw: np.ndarray
    y_train_log: np.ndarray
    y_train_scaled: np.ndarray
    kernel: str
    fit_warnings: tuple[str, ...]

    def predict_scaled(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return surrogate mean and standard deviation in standardized log space."""
        mu, sigma = self.gp.predict(x, return_std=True)
        return np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)

    def predict_log(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return surrogate mean and standard deviation in log-second space."""
        mu_scaled, sigma_scaled = self.predict_scaled(x)
        mu_log = self.scaler.inverse_transform(mu_scaled.reshape(-1, 1)).ravel()
        sigma_log = sigma_scaled * float(self.scaler.scale_[0])
        return mu_log, sigma_log


def fit_surrogate(
    space: SearchSpace,
    observations: list[Observation],
    invalid_penalty: float,
    seed: int = 1,
    min_observations: int = 2,
) -> FittedSurrogate | None:
    """Fit the GP surrogate when enough encodable observations are available."""

    encoded_observations, x_rows = _encoded_observations(space, observations)
    if len(encoded_observations) < min_observations:
        return None

    x_train = np.vstack(x_rows)
    y_train_raw = np.maximum(
        _objective_values(encoded_observations, invalid_penalty), 1e-12
    )
    y_train_log = np.log(y_train_raw)

    # Suppress native CPU feature-probing warnings emitted by scikit-learn's
    # compiled dependencies in restricted macOS/container environments. Python
    # ConvergenceWarning diagnostics are still captured below.
    os.environ.setdefault("GLOG_minloglevel", "2")

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    y_scaled = scaler.fit_transform(y_train_log.reshape(-1, 1)).ravel()

    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=np.ones(x_train.shape[1]), length_scale_bounds=(1e-2, 1e2), nu=2.5
    ) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e1))
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-8,
        normalize_y=False,
        n_restarts_optimizer=8,
        random_state=seed,
    )
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        gp.fit(x_train, y_scaled)
    fit_warnings = tuple(
        _unique_preserving_order(
            str(item.message)
            for item in caught_warnings
            if issubclass(item.category, ConvergenceWarning)
        )
    )
    return FittedSurrogate(
        gp=gp,
        scaler=scaler,
        observations=tuple(encoded_observations),
        x_train=x_train,
        y_train_raw=y_train_raw,
        y_train_log=y_train_log,
        y_train_scaled=y_scaled,
        kernel=str(gp.kernel_),
        fit_warnings=fit_warnings,
    )


def suggest_next(
    space: SearchSpace,
    observations: list[Observation],
    settings: OptimizerSettings,
) -> Candidate:
    """Choose one new candidate for the next openQCD run.

    The acquisition policy has three phases: baseline before any data,
    space-filling while the GP would be underdetermined, and GP expected
    improvement after enough usable observations are available. Runtime OOM
    observations can add an empirical memory guard on top of the static search
    constraints.
    """

    rng = np.random.default_rng(settings.seed)
    tried = {
        canonical_key(_project_parameters(space, obs.parameters))
        for obs in observations
    }
    usable = _usable_observations(space, observations)
    empirical_memory_guard = _empirical_memory_guard(space, usable)

    if not observations:
        baseline = space.baseline()
        return Candidate(
            parameters=baseline,
            acquisition={
                "mode": "baseline",
                "reason": "no observations yet",
                "prior_penalty": space.acquisition_penalty(baseline),
                "seed": settings.seed,
            },
        )

    pool = _untried_pool(
        space, rng, settings.n_candidates, tried, empirical_memory_guard
    )
    if not pool:
        raise RuntimeError(
            "candidate pool is empty; enlarge the search space or allow repeats"
        )

    if len(usable) < settings.random_until:
        chosen, score, distance, penalty = _farthest_candidate(space, pool, usable)
        return Candidate(
            parameters=chosen,
            acquisition={
                "mode": "space_filling",
                "reason": f"need at least {settings.random_until} observations before GP acquisition",
                "n_observations": len(usable),
                "space_filling_distance": distance,
                "prior_penalty": penalty,
                "acquisition_score": score,
                "empirical_memory_guard": empirical_memory_guard,
                "seed": settings.seed,
            },
        )

    surrogate = fit_surrogate(
        space,
        usable,
        invalid_penalty=settings.invalid_penalty,
        seed=settings.seed,
        min_observations=settings.random_until,
    )
    if surrogate is None:
        chosen, score, distance, penalty = _farthest_candidate(space, pool, usable)
        return Candidate(
            parameters=chosen,
            acquisition={
                "mode": "space_filling",
                "reason": f"need at least {settings.random_until} encodable observations before GP acquisition",
                "n_observations": len(usable),
                "space_filling_distance": distance,
                "prior_penalty": penalty,
                "acquisition_score": score,
                "empirical_memory_guard": empirical_memory_guard,
                "seed": settings.seed,
            },
        )

    x_pool = np.vstack([space.encode(candidate) for candidate in pool])
    mu_scaled, sigma_scaled = surrogate.predict_scaled(x_pool)
    best_scaled = float(np.min(surrogate.y_train_scaled))
    ei = _expected_improvement_for_minimization(
        mu_scaled, sigma_scaled, best_scaled, settings.xi
    )
    prior_penalties = np.asarray(
        [space.acquisition_penalty(candidate) for candidate in pool], dtype=float
    )
    acquisition_scores = ei - prior_penalties
    index = int(np.argmax(acquisition_scores))

    mu_log, sigma_log = surrogate.predict_log(x_pool[index : index + 1])
    chosen = pool[index]
    return Candidate(
        parameters=chosen,
        acquisition={
            "mode": "gaussian_process_expected_improvement",
            "n_observations": len(usable),
            "n_candidate_pool": len(pool),
            "expected_improvement_scaled": float(ei[index]),
            "prior_penalty": float(prior_penalties[index]),
            "acquisition_score": float(acquisition_scores[index]),
            "predicted_solve_time_sec": float(np.exp(mu_log[0])),
            "predicted_log_time_sigma": float(sigma_log[0]),
            "best_observed_objective_sec": float(np.min(surrogate.y_train_raw)),
            "empirical_memory_guard": empirical_memory_guard,
            "gp_fit_warning_count": len(surrogate.fit_warnings),
            "gp_fit_warnings": list(surrogate.fit_warnings[:8]),
            "kernel": surrogate.kernel,
            "seed": settings.seed,
            "xi": settings.xi,
        },
    )


def _untried_pool(
    space: SearchSpace,
    rng: np.random.Generator,
    count: int,
    tried: set[str],
    empirical_memory_guard: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Sample unseen candidates that satisfy any empirical OOM guard."""
    candidates: list[dict[str, ParameterValue]] = []
    seen = set(tried)
    attempts = 0
    while len(candidates) < count and attempts < count * 200:
        attempts += 1
        candidate = space.sample(rng)
        if empirical_memory_guard and not _passes_empirical_memory_guard(
            space, candidate, empirical_memory_guard
        ):
            continue
        key = canonical_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(candidate)
    return candidates


def _farthest_candidate(
    space: SearchSpace,
    pool: list[dict[str, Any]],
    observations: list[Observation],
) -> tuple[dict[str, Any], float, float, float]:
    """Return the most distant candidate after subtracting its prior penalty."""
    encoded_observations, x_rows = _encoded_observations(space, observations)
    if not encoded_observations:
        candidate = pool[0]
        penalty = space.acquisition_penalty(candidate)
        return candidate, -penalty, 0.0, penalty
    observed_x = np.vstack(x_rows)
    pool_x = np.vstack([space.encode(candidate) for candidate in pool])
    distances = np.sqrt(
        ((pool_x[:, None, :] - observed_x[None, :, :]) ** 2).sum(axis=2)
    )
    raw_min_distances = distances.min(axis=1)
    distance_scale = max(math.sqrt(float(pool_x.shape[1])), 1.0)
    min_distances = raw_min_distances / distance_scale
    prior_penalties = np.asarray(
        [space.acquisition_penalty(candidate) for candidate in pool], dtype=float
    )
    scores = min_distances - prior_penalties
    index = int(np.argmax(scores))
    return (
        pool[index],
        float(scores[index]),
        float(min_distances[index]),
        float(prior_penalties[index]),
    )


def _usable_observations(
    space: SearchSpace, observations: list[Observation]
) -> list[Observation]:
    """Return observations whose complete parameters can be encoded by space."""
    encoded_observations, _ = _encoded_observations(space, observations)
    return encoded_observations


def _encoded_observations(
    space: SearchSpace,
    observations: list[Observation],
) -> tuple[list[Observation], list[np.ndarray]]:
    """Return observations and encoded rows accepted by the current search space."""
    encoded_observations: list[Observation] = []
    x_rows: list[np.ndarray] = []
    for observation in observations:
        if not _contains_all(space, observation.parameters):
            continue
        try:
            x_rows.append(
                space.encode(_project_parameters(space, observation.parameters))
            )
        except ValueError:
            continue
        encoded_observations.append(observation)
    return encoded_observations, x_rows


def _unique_preserving_order(values):
    """Yield each hashable value once, retaining first-occurrence order."""
    seen = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        yield value


def _objective_values(
    observations: list[Observation], invalid_penalty: float
) -> np.ndarray:
    """Return finite optimization objectives, anchoring runs without timing."""
    values = []
    for observation in observations:
        if not observation.has_valid_timing:
            values.append(math.nan)
            continue
        values.append(observation.objective(invalid_penalty))

    finite_values = [value for value in values if math.isfinite(value)]
    fallback_anchor = max(finite_values) if finite_values else 1.0
    missing_timing_objective = fallback_anchor * invalid_penalty
    return np.asarray(
        [
            value if math.isfinite(value) else missing_timing_objective
            for value in values
        ],
        dtype=float,
    )


def _empirical_memory_guard(
    space: SearchSpace, observations: list[Observation]
) -> dict[str, Any]:
    """Derive conservative diagnostic thresholds from separated OOM observations."""
    failed_by_metric: dict[str, list[tuple[float, str]]] = {}
    successful_by_metric: dict[str, list[float]] = {}
    for observation in observations:
        try:
            parameters = _project_parameters(space, observation.parameters)
            diagnostics = space.diagnostics(parameters)
        except ValueError:
            continue
        metrics = _empirical_memory_metrics(observation, diagnostics)
        if observation.is_successful:
            metrics = {"little_operator_entries", "tracked_gpu_memory_gib_estimate"}
        for metric in metrics:
            value = diagnostics.get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            if observation.metrics.get("oom_error"):
                failed_by_metric.setdefault(metric, []).append(
                    (float(value), observation.run_id or observation.source_file)
                )
            elif observation.is_successful:
                successful_by_metric.setdefault(metric, []).append(float(value))

    thresholds: dict[str, float] = {}
    sources: dict[str, str] = {}
    for metric, failures in failed_by_metric.items():
        successful_frontier = max(
            successful_by_metric.get(metric, []), default=-math.inf
        )
        separated_failures = [
            (value, source) for value, source in failures if value > successful_frontier
        ]
        if not separated_failures:
            continue
        value, source = min(separated_failures, key=lambda item: item[0])
        thresholds[metric] = value
        sources[metric] = source
    if not thresholds:
        return {}
    return {"thresholds": thresholds, "sources": sources}


def _empirical_memory_metrics(
    observation: Observation, diagnostics: dict[str, Any]
) -> set[str]:
    """Return diagnostics implicated by one observation's memory-failure family."""
    family = observation.metrics.get("memory_failure_family")
    metrics = {"tracked_gpu_memory_gib_estimate"}
    if (
        family == "little_operator"
        and float(diagnostics.get("little_operator_entries_fraction") or 0.0) >= 1.0
    ):
        metrics.add("little_operator_entries")
    return metrics


def _passes_empirical_memory_guard(
    space: SearchSpace,
    candidate: dict[str, Any],
    empirical_memory_guard: dict[str, Any],
) -> bool:
    """Return whether candidate stays below every empirical OOM threshold."""
    thresholds = empirical_memory_guard.get("thresholds", {})
    if not thresholds:
        return True
    diagnostics = space.diagnostics(candidate)
    for metric, threshold in thresholds.items():
        value = diagnostics.get(metric)
        if (
            isinstance(value, (int, float))
            and math.isfinite(value)
            and value >= float(threshold)
        ):
            return False
    return True


def _expected_improvement_for_minimization(
    mu: np.ndarray,
    sigma: np.ndarray,
    best: float,
    xi: float,
) -> np.ndarray:
    """Compute Gaussian expected improvement for minimizing scaled log runtime."""
    sigma = np.maximum(sigma, 1e-12)
    improvement = best - mu - xi
    z = improvement / sigma
    return improvement * _normal_cdf(z) + sigma * _normal_pdf(z)


def _normal_pdf(z: np.ndarray) -> np.ndarray:
    """Return the standard-normal probability density at z."""
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    """Return the standard-normal cumulative probability at z."""
    erf = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))


def _contains_all(space: SearchSpace, parameters: dict[str, Any]) -> bool:
    """Return whether parameters contain every tunable name required by space."""
    return all(name in parameters for name in space.tunable_names)


def _project_parameters(
    space: SearchSpace, parameters: dict[str, Any]
) -> dict[str, Any]:
    """Return exactly the tunable observation parameters, or raise if incomplete."""
    projected = {
        name: parameters[name] for name in space.tunable_names if name in parameters
    }
    missing = sorted(set(space.tunable_names) - set(projected))
    if missing:
        raise ValueError(f"observation is missing tunable parameters: {missing}")
    return projected
