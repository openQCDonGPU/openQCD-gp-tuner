import json
from pathlib import Path

from openqcd_gp_tuner.slurm_campaign import (
    parse_sbatch_job_id,
    render_step_script,
    write_campaign_scripts,
)

ROOT = Path(__file__).parents[1]


def _campaign_config(tmp_path: Path) -> dict:
    return {
        "steps": 2,
        "campaign_dir": str(tmp_path / "campaign"),
        "slurm": {
            "job_shell": "#!/bin/bash",
            "directives": [
                "#SBATCH --nodes=2",
                "#SBATCH --ntasks-per-node=4",
            ],
        },
        "tuner": {
            "project_dir": str(ROOT),
            "python": "python",
            "pythonpath": "src",
            "setup_commands": ["useconda"],
            "space": "examples/search_space.json",
            "db": "work/observations.jsonl",
            "input_template": "examples/input_template.in",
            "global_template": "examples/global.h.template",
            "dashboard": "work/dashboard.html",
            "seed": 7,
            "run_id_prefix": "chain_{step_pad}_",
        },
        "environment": {
            "variables": {"RUN_PLAIN": "1"},
            "setup_commands": [
                'export MPIRUNTEST="srun -n 8"',
            ],
        },
        "openqcd": {
            "work_dir": str(tmp_path / "openqcd"),
            "executable": "check_dflsapgcr",
            "input_target": "check_dflsapgcr.in",
            "global_h_target": "../../openQCD-2.4.2/include/global.h",
            "openqcd_log": "check_dflsapgcr.log",
            "compile_flags_command": "grep -e '^CC_EXTRA_FLAGS' Makefile",
            "pre_compile_commands": [
                "find . -name '*.d' -delete",
                "make clean",
            ],
            "compile_command": "make",
            "record_compile_failures": False,
            "fail_on_compile_error": True,
            "run_command": "$MPIRUNTEST ./check_dflsapgcr -i ./check_dflsapgcr.in",
        },
    }


def test_parse_sbatch_job_id():
    assert parse_sbatch_job_id("Submitted batch job 1404282\n") == "1404282"


def test_render_step_script_generates_one_optimizer_run(tmp_path):
    config = _campaign_config(tmp_path)
    script_path, text = render_step_script(config, tmp_path / "campaign.json", 3)

    assert script_path == tmp_path / "campaign" / "step_0003" / "job.sh"
    assert text.startswith("#!/bin/bash\n#SBATCH --nodes=2")
    assert "STEP_LABEL=0003" in text
    assert "RUN_ID_PREFIX=chain_0003_" in text
    assert "useconda" in text
    assert 'export PYTHONPATH="$TUNER_PYTHONPATH:$PYTHONPATH"' in text
    assert '--global-template "$GLOBAL_TEMPLATE"' in text
    assert 'SETUP_LOG="$STEP_DIR/setup.log"' in text
    assert "run_setup_command" in text
    assert "environment setup command failed" in text
    assert "setup exit code:" in text
    assert "check_openqcd_work_dir" in text
    assert 'WORKDIR_LISTING="$STEP_DIR/openqcd_workdir_listing.txt"' in text
    assert "full directory listing: $WORKDIR_LISTING" in text
    assert "no Makefile, makefile, or GNUmakefile found" in text
    assert 'install_file "$GLOBAL_H_FILE" "$GLOBAL_H_TARGET"' in text
    assert "== installed global.h ==" in text
    assert "Ns_GPU" in text
    assert "== pre-compile command ==" in text
    assert "PRE_COMPILE_STATUS=$?" in text
    assert "pre-compile exit code:" in text
    assert "== compile command ==" in text
    assert "compile exit code:" in text
    assert 'make ) >> "$COMPILE_LOG"' in text
    assert "$MPIRUNTEST ./check_dflsapgcr -i ./check_dflsapgcr.in" in text
    assert 'parse-log "$log_file"' in text
    assert "input_plus_error.log" in text
    assert "Program aborted" in text
    compile_failure_block = text.split('if [ "$COMPILE_STATUS" -ne 0 ]; then', 1)[
        1
    ].split("fi", 1)[0]
    assert (
        'parse_observation "$FALLBACK_LOG" "$COMPILE_LOG"' not in compile_failure_block
    )
    assert 'exit "$COMPILE_STATUS"' in compile_failure_block


def test_write_campaign_scripts_writes_fixed_number_of_steps(tmp_path):
    config_path = tmp_path / "campaign.json"
    config_path.write_text(json.dumps(_campaign_config(tmp_path)), encoding="utf-8")

    jobs = write_campaign_scripts(config_path, steps=2, start_step=4)

    assert [job.step_label for job in jobs] == ["0004", "0005"]
    assert all(job.script_path.exists() for job in jobs)
    assert "STEP_LABEL=0004" in jobs[0].script_path.read_text(encoding="utf-8")
