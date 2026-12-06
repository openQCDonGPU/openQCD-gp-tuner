from pathlib import Path

from openqcd_gp_tuner.dashboard import dashboard_data, render_dashboard_html
from openqcd_gp_tuner.model import Candidate, Observation
from openqcd_gp_tuner.space import SearchSpace

SPACE_PATH = Path(__file__).parents[1] / "examples" / "search_space.json"


def test_dashboard_data_tracks_best_so_far_and_parameters():
    space = SearchSpace.from_file(SPACE_PATH)
    first = Observation(
        source_file="run-1.log",
        run_id="run-1",
        parameters=space.baseline(),
        metrics={"solve_time_sec": 4.3, "solver_failed": 0, "ifail_values": [0, 0]},
    )
    second_parameters = dict(space.baseline())
    second_parameters["sap.nmr"] = 6
    second_parameters["gcr.nkv"] = 64
    second = Observation(
        source_file="run-2.log",
        run_id="run-2",
        parameters=second_parameters,
        metrics={"solve_time_sec": 3.9, "solver_failed": 0, "ifail_values": [0, 0]},
    )
    third_parameters = dict(space.baseline())
    third_parameters["sap.nmr"] = 7
    third_parameters["deflation_subspace.Ns"] = 16
    third_parameters["gcr.nkv"] = 8
    third = Observation(
        source_file="run-3.log",
        run_id="run-3",
        parameters=third_parameters,
        metrics={"solve_time_sec": 4.05, "solver_failed": 0, "ifail_values": [0, 0]},
    )

    data = dashboard_data(space, [first, second, third], [], invalid_penalty=10.0)

    assert data["summary"]["best_solve_time_sec"] == 3.9
    assert data["runs"][0]["best_so_far_sec"] == 4.3
    assert data["runs"][1]["best_so_far_sec"] == 3.9
    assert data["runs"][2]["best_so_far_sec"] == 3.9
    assert data["summary"]["lowest_memory_near_best"]["run_id"] == "run-3"
    assert data["summary"]["lowest_memory_near_best"]["n_near_best"] == 2
    assert data["runs"][0]["diagnostics"]["tracked_gpu_memory_gib_estimate"] > 0.0
    assert data["runs"][0]["diagnostics"]["little_operator_entries"] == 12582912.0
    assert "sap.bs" in data["explanations"]
    assert "local lattice" in data["explanations"]["sap.bs"]
    assert "[SAP]" in data["runs"][0]["input_text"]
    assert "mu           0.0" in data["runs"][0]["input_text"]
    assert data["search_sequence"]["available"] is True
    assert len(data["search_sequence"]["steps"]) == 3
    assert "x" in data["search_sequence"]["steps"][0]
    assert "explained_variance" in data["search_sequence"]
    assert data["search_sequence"]["heatmap"]["rows"]
    sap_nmr = next(
        series for series in data["parameter_series"] if series["name"] == "sap.nmr"
    )
    assert [point["value"] for point in sap_nmr["points"]] == [4.0, 6.0, 7.0]


def test_dashboard_data_keeps_untimed_aborts_in_table_without_crashing():
    space = SearchSpace.from_file(SPACE_PATH)
    good = Observation(
        source_file="run-1.log",
        run_id="run-1",
        parameters=space.baseline(),
        metrics={"solve_time_sec": 4.3, "solver_failed": 0, "ifail_values": [0, 0]},
    )
    aborted = Observation(
        source_file="oom.log",
        run_id="oom",
        parameters=space.baseline(),
        metrics={
            "ifail_values": [],
            "oom_error": True,
            "runtime_error": "cudaCheck: out of memory",
        },
    )

    data = dashboard_data(space, [good, aborted], [], invalid_penalty=10.0)

    assert data["summary"]["n_observations"] == 2
    assert data["summary"]["n_successful"] == 1
    assert data["runs"][1]["successful"] is False
    assert data["runs"][1]["solve_time_sec"] is None
    assert data["runs"][1]["objective_sec"] is None
    assert data["runs"][1]["best_so_far_sec"] == 4.3


def test_render_dashboard_html_contains_candidate_and_chart_targets():
    space = SearchSpace.from_file(SPACE_PATH)
    observation = Observation(
        source_file="run-1.log",
        run_id="run-1",
        parameters=space.baseline(),
        metrics={"solve_time_sec": 4.3, "solver_failed": 0, "ifail_values": [0, 0]},
    )
    candidate = Candidate(
        parameters=space.baseline(),
        acquisition={
            "mode": "gaussian_process_expected_improvement",
            "predicted_solve_time_sec": 3.8,
        },
    )

    html = render_dashboard_html(space, [observation], [candidate])

    assert "<!doctype html>" in html
    assert "openQCD GP Tuner" in html
    assert "convergence" in html
    assert "Memory Estimates" in html
    assert "Low-memory near best" in html
    assert "fastest runtime" in html
    assert "low-memory near best" in html
    assert "Search Sequence" in html
    assert "Runtime-Memory Path" in html
    assert "Parameter Sequence Matrix" in html
    assert "evolution-step" in html
    assert "GP Model View" in html
    assert "Local Direction Importance" in html
    assert "enableAxisZoom" in html
    assert "Mouse wheel rescales axes" in html
    assert "summary.best_solve_time_sec" in html
    assert "memory.tracked_estimate" in html
    assert "predicted_solve_time_sec" in html


def test_dashboard_data_includes_gp_model_view_when_enough_observations():
    space = SearchSpace.from_file(SPACE_PATH)
    observations = []
    for index, solve_time in enumerate([4.3, 4.0, 4.7, 3.8, 5.2], start=1):
        parameters = dict(space.baseline())
        parameters["sap.nmr"] = 3 + index
        parameters["gcr.nkv"] = 16 + 4 * index
        observations.append(
            Observation(
                source_file=f"run-{index}.log",
                run_id=f"run-{index}",
                parameters=parameters,
                metrics={
                    "solve_time_sec": solve_time,
                    "solver_failed": 0,
                    "ifail_values": [0, 0],
                },
            )
        )
    candidate = Candidate(
        parameters=space.baseline(), acquisition={"seed": 3, "xi": 0.01}
    )

    data = dashboard_data(space, observations, [candidate], invalid_penalty=10.0)

    model = data["gp_model"]
    assert model["available"] is True
    assert model["n_training"] == 5
    assert "fit_warning_count" in model
    assert "fit_warnings" in model
    assert len(model["calibration"]) == 5
    assert model["local_reference"]["run_id"] == "run-4"
    assert model["local_directions"]
    assert {
        "name",
        "classification",
        "local_importance_fraction",
        "best_neighbor",
        "worst_neighbor",
    }.issubset(model["local_directions"][0])
    assert any(
        direction["name"] == "sap.nmr" for direction in model["local_directions"]
    )
    tracked = next(
        feature
        for feature in model["features"]
        if feature["name"] == "tracked_gpu_memory_gib_estimate"
    )
    assert tracked["projection"]
    assert tracked["observations"]
    assert model["memory_frontier"]["runs"]
