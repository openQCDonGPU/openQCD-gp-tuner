from openqcd_gp_tuner.parser import parse_openqcd_text

SAMPLE_LOG = """
192x64x64x64 lattice, 96x64x32x32 local lattice, 96x64x32x32 thread-local lattice
2x1x2x2 MPI process grid, 1x1x2x2 process block size
1 OpenMP thread

Lattice parameters:
kappa[0] = 0.1372067
isw = 1, csw = 1.8248654

SAP parameters:
bs = 4 4 4 4
isolv = 1
nmr = 4
ncy = 5

Deflation subspace:
bs = 4 4 4 8
Ns = 32

Deflation projection:
nkv = 24
nmx = 16
res = 1.0e-02
nmx_gcr = 24
res_gcr = 1.0e-01

Deflation subspace generation:
kappa = 0.1372067
mu = 0.0
ninv = 10
nmr = 4
ncy = 5

GCR parameters:
mu = 0.000000e+00
eoflg = 0
nkv = 24
nmx = 300
istop = 0
res = 1.00e-12

Subspace generation: ifail = 0, status = 2,5
ifail = 0, status = 12,2,6
rho   = 3.17e-09, res   = 1.00e-12
check = 3.17e-09, check = 1.29e-13
time 1.372067e-01 4.297889e+00
Processed 1 configurations
Solver failed in 0 cases
Average status = 12,2,6
Average time = 4.30e+00 sec (w/o preparatory steps)
             = 5.69e-02 usec (per point, thread and GCR iteration)
"""


def test_parse_openqcd_solver_log():
    obs = parse_openqcd_text(SAMPLE_LOG)

    assert obs.context["global_lattice"] == [192, 64, 64, 64]
    assert obs.context["mpi_process_grid"] == [2, 1, 2, 2]
    assert obs.parameters["sap.bs"] == [4, 4, 4, 4]
    assert obs.parameters["deflation_subspace.bs"] == [4, 4, 4, 8]
    assert obs.parameters["deflation_projection.res_gcr"] == 0.1
    assert obs.parameters["gcr.nmx"] == 300
    assert obs.metrics["solve_time_sec"] == 4.297889
    assert obs.metrics["average_time_sec"] == 4.30
    assert obs.metrics["solver_status"] == [12, 2, 6]
    assert obs.metrics["solver_failed"] == 0
    assert obs.is_successful


def test_parse_cuda_out_of_memory_as_invalid_runtime_error():
    obs = parse_openqcd_text(
        """
SAP parameters:
bs = 4 4 4 4

Deflation subspace:
bs = 8 4 4 4
Ns = 40

cudaCheck: out of memory ../modules/little_gpu/Awhat_dble_gpu.cu 112
Program aborted
"""
    )

    assert not obs.has_timing
    assert not obs.is_successful
    assert obs.metrics["solver_failed"] == 1
    assert obs.metrics["oom_error"] is True
    assert "Awhat_dble_gpu.cu" in obs.metrics["runtime_error"]


def test_parse_mpi_err_mpich_noise_does_not_invalidate_run():
    obs = parse_openqcd_text(
        SAMPLE_LOG,
        mpi_err_text="""
MPICH: freeing inactive persistent request ec000076 on communicator 44000000.
MPICH: freeing inactive persistent request ec000077 on communicator 44000000.
""",
        mpi_err_source="mpi-err.noise",
    )

    assert obs.is_successful
    assert obs.metrics["mpi_err_file"] == "mpi-err.noise"
    assert obs.metrics["mpi_err_ignored_mpich_lines"] == 2
    assert "mpi_err_actionable_lines" not in obs.metrics


def test_parse_mpi_err_cuda_oom_marks_observation_invalid():
    obs = parse_openqcd_text(
        """
SAP parameters:
bs = 4 16 4 4

Deflation subspace:
bs = 16 4 4 4
Ns = 32
""",
        mpi_err_text="""
cudaCheck: out of memory ../modules/little_gpu/Awhat_dble_gpu.cu 112
cudaCheck: out of memory ../modules/little_gpu/Awhat_dble_gpu.cu 112
MPICH: freeing inactive persistent request ec000076 on communicator 44000000.
srun: error: jpbo-066-17: task 2: Exited with exit code 2
""",
        mpi_err_source="mpi-err.oom",
    )

    assert not obs.is_successful
    assert obs.metrics["oom_error"] is True
    assert obs.metrics["solver_failed"] == 1
    assert obs.metrics["mpi_err_file"] == "mpi-err.oom"
    assert obs.metrics["mpi_err_ignored_mpich_lines"] == 1
    assert obs.metrics["mpi_err_actionable_line_count"] == 3
    assert obs.metrics["cuda_error_count"] == 2
    assert obs.metrics["cuda_error_file"] == "../modules/little_gpu/Awhat_dble_gpu.cu"
    assert obs.metrics["cuda_error_line"] == 112
    assert obs.metrics["memory_failure_family"] == "little_operator"
    assert obs.metrics["srun_exit_code"] == 2


def test_parse_rendered_input_sections_for_early_abort_observation():
    obs = parse_openqcd_text(
        """
[Lattice parameters]
kappa        0.1372067
isw          0
csw          1.8248654

[SAP]
bs           4 4 4 4
isolv        1
nmr          4
ncy          5

[Deflation subspace]
bs           8 4 4 4
Ns           34

[Deflation subspace generation]
kappa        0.1372067
mu           0.0
ninv         10
nmr          4
ncy          5

[Deflation projection]
nkv          24
nmx          16
res          0.01
nmx_gcr      24
res_gcr      0.1

[GCR]
mu           0.0
eoflg        0
nkv          24
nmx          300
istop        0
res          1.0e-12

Program aborted
""",
        source="fallback.log",
    )

    assert obs.context["isw"] == 0
    assert obs.context["csw"] == 1.8248654
    assert obs.parameters["sap.bs"] == [4, 4, 4, 4]
    assert obs.parameters["deflation_subspace.Ns"] == 34
    assert obs.parameters["gcr.res"] == 1.0e-12
    assert obs.metrics["solver_failed"] == 1
    assert not obs.is_successful
