from pathlib import Path

from openqcd_gp_tuner.global_h import (
    fixed_context_from_global_h_text,
    parse_global_h_defines,
)
from openqcd_gp_tuner.space import SearchSpace

ROOT = Path(__file__).parents[1]
SPACE_PATH = ROOT / "examples" / "search_space.json"


GLOBAL_H_TEXT = """
#define NPROC0 4
#define NPROC1 1
#define NPROC2 2
#define NPROC3 2
#define NPROC0_BLK 2
#define NPROC1_BLK 1
#define NPROC2_BLK 1
#define NPROC3_BLK 2
#define L0 48
#define L1 32
#define L2 24
#define L3 16
#define L0_TRD L0
#define L1_TRD 16
#define L2_TRD 12
#define L3_TRD 8
#define VOLUME (L0 * L1 * L2 * L3)
#define VOLUME_TRD (L0_TRD * L1_TRD * L2_TRD * L3_TRD)
#define NTHREAD (VOLUME / VOLUME_TRD)
"""


def test_global_h_parser_resolves_integer_macro_expressions():
    defines = parse_global_h_defines(GLOBAL_H_TEXT)

    assert defines["L0_TRD"] == 48
    assert defines["VOLUME"] == 589824
    assert defines["NTHREAD"] == 8


def test_fixed_context_is_inferred_from_global_h():
    context = fixed_context_from_global_h_text(GLOBAL_H_TEXT)

    assert context["local_lattice"] == [48, 32, 24, 16]
    assert context["thread_local_lattice"] == [48, 16, 12, 8]
    assert context["mpi_process_grid"] == [4, 1, 2, 2]
    assert context["process_block_size"] == [2, 1, 1, 2]
    assert context["global_lattice"] == [192, 32, 48, 32]
    assert context["openmp_threads"] == 8


def test_search_space_can_override_fixed_context_from_global_h(tmp_path):
    global_h = tmp_path / "global.h"
    global_h.write_text(GLOBAL_H_TEXT, encoding="utf-8")

    space = SearchSpace.from_file(SPACE_PATH, global_h_path=global_h)
    candidate = dict(space.baseline())

    assert space.fixed_context["local_lattice"] == [48, 32, 24, 16]
    assert space.fixed_context["global_lattice"] == [192, 32, 48, 32]
    blocks = candidate["sap.bs"]
    assert isinstance(blocks, list)
    for block, local in zip(blocks, space.fixed_context["local_lattice"], strict=True):
        assert isinstance(block, int)
        assert local % block == 0
