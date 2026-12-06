from pathlib import Path

from openqcd_gp_tuner.render import (
    render_full_input,
    render_global_h,
    render_input_sections,
)
from openqcd_gp_tuner.space import SearchSpace

ROOT = Path(__file__).parents[1]
SPACE_PATH = ROOT / "examples" / "search_space.json"
TEMPLATE_PATH = ROOT / "examples" / "input_template.in"
GLOBAL_H_TEMPLATE_PATH = ROOT / "examples" / "global.h.template"

GLOBAL_H_TEMPLATE = """
#ifndef GLOBAL_H
#define GLOBAL_H
#define NPROC0 9
#define NPROC1 9
#define NPROC2 9
#define NPROC3 9
#define NPROC0_BLK 9
#define NPROC1_BLK 9
#define NPROC2_BLK 9
#define NPROC3_BLK 9
#define L0 9
#define L1 9
#define L2 9
#define L3 9
#define CBLK0 4
#define CBLK1 4
#define CBLK2 4
#define CBLK3 4
#define SAPBS0 9
#define SAPBS1 9
#define SAPBS2 9
#define SAPBS3 9
#define DFLBS0 9
#define DFLBS1 9
#define DFLBS2 9
#define DFLBS3 9
#define L0_TRD L0
#define L1_TRD L1
#define L2_TRD L2
#define L3_TRD L3
#define Ns_GPU 9
#endif
"""


def test_render_full_input_updates_candidate_values_and_preserves_fixed_sections():
    space = SearchSpace.from_file(SPACE_PATH)
    candidate = dict(space.baseline())
    candidate.update(
        {
            "sap.bs": [16, 4, 4, 16],
            "sap.nmr": 9,
            "deflation_subspace.bs": [12, 16, 4, 4],
            "deflation_subspace.Ns": 24,
            "deflation_projection.nkv": 48,
            "deflation_projection.nmx": 60,
            "deflation_projection.res": 0.017919856625873257,
            "deflation_projection.nmx_gcr": 52,
            "gcr.nkv": 64,
            "gcr.nmx": 350,
        }
    )

    rendered = render_full_input(
        TEMPLATE_PATH.read_text(encoding="utf-8"), space, candidate
    )

    assert "[Run name]" in rendered
    assert "name         J250r001" in rendered
    assert "isw          0" in rendered
    assert "isw          1" not in rendered
    assert "[Boundary conditions]" in rendered
    assert "phi'         0.92 0.76" in rendered
    assert "bs           16 4 4 16" in rendered
    assert "Ns           24" in rendered
    assert "nkv          48" in rendered
    assert "nmx          60" in rendered
    assert "nkv          64" in rendered
    assert "nmx          350" in rendered
    assert "mu           0.0" in rendered
    assert "eoflg        0" in rendered
    assert "res          1.0e-12" in rendered
    assert "# Added by openqcd-gp-tuner" not in rendered


def test_render_input_sections_remains_available():
    space = SearchSpace.from_file(SPACE_PATH)
    rendered = render_input_sections(space, space.baseline())

    assert rendered.startswith("[SAP]")
    assert "[Configurations]" not in rendered


def test_render_global_h_updates_geometry_and_candidate_macros():
    space = SearchSpace.from_file(SPACE_PATH)
    candidate = dict(space.baseline())
    candidate.update(
        {
            "sap.bs": [16, 4, 4, 8],
            "deflation_subspace.bs": [8, 4, 8, 4],
            "deflation_subspace.Ns": 22,
        }
    )

    rendered = render_global_h(
        GLOBAL_H_TEMPLATE_PATH.read_text(encoding="utf-8"), space, candidate
    )

    assert "#define NPROC0 2" in rendered
    assert "#define NPROC1 1" in rendered
    assert "#define NPROC2 2" in rendered
    assert "#define NPROC3 2" in rendered
    assert "#define NPROC0_BLK 1" in rendered
    assert "#define NPROC2_BLK 2" in rendered
    assert "#define L0 96" in rendered
    assert "#define L1 64" in rendered
    assert "#define L2 32" in rendered
    assert "#define L3 32" in rendered
    assert "#define L0_TRD 96" in rendered
    assert "#define SAPBS0 16" in rendered
    assert "#define SAPBS3 8" in rendered
    assert "#define DFLBS0 8" in rendered
    assert "#define DFLBS2 8" in rendered
    assert "#define Ns_GPU 22" in rendered
    assert "#define CBLK0 4" in rendered


def test_render_global_h_uses_template_geometry_when_it_differs_from_space_json():
    space = SearchSpace.from_file(SPACE_PATH)
    candidate = dict(space.baseline())

    rendered = render_global_h(GLOBAL_H_TEMPLATE, space, candidate)

    assert "#define NPROC0 9" in rendered
    assert "#define L0 9" in rendered
    assert "#define L0_TRD 9" in rendered
    assert "#define SAPBS0 4" in rendered
    assert "#define DFLBS3 8" in rendered
