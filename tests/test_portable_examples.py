import json
import shutil
import subprocess
from pathlib import Path

from openqcd_gp_tuner.slurm_campaign import render_step_script

ROOT = Path(__file__).parents[1]


def test_campaign_example_has_no_installation_or_resource_binding():
    config = json.loads((ROOT / "examples/slurm_campaign.json").read_text())
    assert config["tuner"]["setup_commands"] == []
    assert config["environment"] == {"variables": {}, "setup_commands": []}
    assert not Path(config["openqcd"]["work_dir"]).is_absolute()
    assert not Path(config["openqcd"]["global_h_target"]).is_absolute()
    assert config["openqcd"]["pre_compile_commands"] == []
    assert config["openqcd"]["compile_command"] == "make"
    allowed = ("--ntasks=", "--cpus-per-task=", "--output=", "--error=")
    for directive in config["slurm"]["directives"]:
        assert directive.removeprefix("#SBATCH ").startswith(allowed)


def test_campaign_example_relocates_with_space_in_checkout_path(tmp_path):
    scripts = []
    for location in ("first location", "second location"):
        prefix = (tmp_path / location).resolve()
        project = prefix / "checkout with spaces"
        shutil.copytree(ROOT / "examples", project / "examples")
        config_path = project / "examples/slurm_campaign.json"
        config = json.loads(config_path.read_text())
        script_path, text = render_step_script(config, config_path, 1)
        assert script_path.is_relative_to(project / "work/slurm_campaign")
        script_path.parent.mkdir(parents=True)
        script_path.write_text(text)
        subprocess.run(["bash", "-n", str(script_path)], check=True)
        assert str(ROOT) not in text
        assert str(project) in text
        assert str(prefix / "solver-workdir") in text
        scripts.append(text.replace(str(prefix), "<LOCATION>"))
    assert scripts[0] == scripts[1]
