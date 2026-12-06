from openqcd_gp_tuner.cli import main
from openqcd_gp_tuner.model import Observation
from openqcd_gp_tuner.store import load_observations, write_observations


def test_prune_compile_failures_removes_compile_records_only(tmp_path):
    db = tmp_path / "observations.jsonl"
    observations = [
        Observation(
            source_file="good.log",
            run_id="good",
            parameters={"sap.nmr": 4},
            metrics={"solve_time_sec": 8.0, "solver_failed": 0, "ifail_values": [0]},
        ),
        Observation(
            source_file="input_plus_error.log",
            run_id="runtime_oom",
            parameters={"sap.nmr": 5},
            metrics={
                "runtime_error": "cudaCheck: out of memory",
                "oom_error": True,
                "mpi_err_file": "mpi-err.1404282",
            },
        ),
        Observation(
            source_file="input_plus_error.log",
            run_id="compile_fallback",
            parameters={"sap.nmr": 6},
            metrics={"runtime_error": "Program aborted", "mpi_err_file": "compile.log"},
        ),
        Observation(
            source_file="compile.log",
            run_id="compile_source",
            parameters={"sap.nmr": 7},
            metrics={
                "runtime_error": "make: *** No rule to make target 'check_dflsapgcr'. Stop."
            },
        ),
    ]
    write_observations(db, observations)

    main(["prune-compile-failures", "--db", str(db)])

    kept = load_observations(db)
    assert [observation.run_id for observation in kept] == ["good", "runtime_oom"]
    assert len(list(tmp_path.glob("observations.jsonl.bak-*"))) == 1


def test_prune_compile_failures_dry_run_does_not_rewrite(tmp_path):
    db = tmp_path / "observations.jsonl"
    write_observations(
        db,
        [
            Observation(
                source_file="input_plus_error.log",
                run_id="compile_fallback",
                parameters={},
                metrics={
                    "runtime_error": "Program aborted",
                    "mpi_err_file": "compile.log",
                },
            )
        ],
    )

    main(["prune-compile-failures", "--db", str(db), "--dry-run"])

    assert len(load_observations(db)) == 1
    assert not list(tmp_path.glob("observations.jsonl.bak-*"))
