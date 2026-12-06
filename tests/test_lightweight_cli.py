from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_render_command_does_not_import_numpy(tmp_path):
    code = f"""
import importlib.abc
import json
from pathlib import Path
import sys
import tempfile


class BlockNumpy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numpy" or fullname.startswith("numpy."):
            raise ModuleNotFoundError("blocked numpy for lightweight render test")
        return None


sys.meta_path.insert(0, BlockNumpy())

root = Path({str(ROOT)!r})
candidate = {{
    "parameters": {{
        "sap.bs": [4, 4, 4, 4],
        "sap.isolv": 1,
        "sap.nmr": 4,
        "sap.ncy": 5,
        "deflation_subspace.bs": [4, 4, 4, 8],
        "deflation_subspace.Ns": 32,
        "deflation_subspace_generation.ninv": 10,
        "deflation_subspace_generation.nmr": 4,
        "deflation_subspace_generation.ncy": 5,
        "deflation_projection.nkv": 24,
        "deflation_projection.nmx": 16,
        "deflation_projection.res": 0.01,
        "deflation_projection.nmx_gcr": 24,
        "deflation_projection.res_gcr": 0.1,
        "gcr.nkv": 24,
        "gcr.nmx": 300,
        "gcr.istop": 0
    }},
    "acquisition": {{"mode": "manual"}}
}}

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    candidate_path = tmp_path / "candidate.json"
    input_path = tmp_path / "input.in"
    global_path = tmp_path / "global.h"
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")

    from openqcd_gp_tuner.cli import main

    main([
        "render",
        str(candidate_path),
        "--space", str(root / "examples" / "search_space.json"),
        "--global-h", str(root / "examples" / "global.h.template"),
        "--template", str(root / "examples" / "input_template.in"),
        "--out", str(input_path),
        "--global-template", str(root / "examples" / "global.h.template"),
        "--global-out", str(global_path),
    ])
    assert input_path.exists()
    assert global_path.exists()
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr + result.stdout
