"""End-to-end checks: the generated C program must match the generated CFG.

Each case runs the full pipeline for one (seed, complexity, criterion) and then
compiles and executes the generated C code with every test input.
"""
from __future__ import annotations

import functools
import itertools

import pytest

from tests.program_check import GCC, ProgramReport, check_program, generate

SEEDS = range(1, 11)
COMPLEXITIES = [1, 2, 3, 4]
CRITERIA = ["NC", "EC", "EPC", "PPC"]
CASES = list(itertools.product(SEEDS, COMPLEXITIES, CRITERIA))
IDS = [f"s{s}-c{c}-{k}" for s, c, k in CASES]

pytestmark = pytest.mark.skipif(GCC is None, reason="gcc is required to run generated programs")


@functools.lru_cache(maxsize=None)
def report_for(seed: int, complexity: int, criterion: str) -> ProgramReport:
    code, paths = generate(seed, complexity, criterion)
    return check_program(code, paths)


@pytest.mark.parametrize("seed,complexity,criterion", CASES, ids=IDS)
def test_every_cfg_node_is_emitted_once(seed, complexity, criterion):
    report = report_for(seed, complexity, criterion)
    assert report.missing_nodes == [], "CFG nodes missing from generated C code"
    assert report.duplicated_nodes == [], "CFG nodes emitted more than once"


@pytest.mark.parametrize("seed,complexity,criterion", CASES, ids=IDS)
def test_program_compiles_and_terminates(seed, complexity, criterion):
    report = report_for(seed, complexity, criterion)
    assert report.compile_error == ""
    assert report.hangs == [], f"test inputs never terminate: paths {[p.path_id for p in report.hangs]}"


@pytest.mark.parametrize("seed,complexity,criterion", CASES, ids=IDS)
def test_inputs_cover_their_path(seed, complexity, criterion):
    """Every generated input executes all nodes of its path

    Loops may run more iterations than the path lists (possibly visiting other
    branches inside the loop), which still covers the path. Paths that no input
    can reach have no inputs and are not checked here
    """
    report = report_for(seed, complexity, criterion)
    wrong = [(p.path_id, p.expected, p.visited) for p in report.wrong_paths]
    assert wrong == [], f"inputs miss nodes of their path: {wrong}"
