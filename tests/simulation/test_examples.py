"""
Differential testing: the example catalog against the simulator (#182).

Every example the simulator can run is analysed (loops are unrolled, which gives a sound interval
with the residual mass, or an exact result if the loop terminates during unrolling) and simulated
with a fixed seed; every reported probability, expected value, marginal row and the mass must meet
the simulation's confidence interval (``z = 5``, see :func:`prodigy.simulator.compare`). This is
statistical, not a proof: it finds errors larger than the width of the intervals. The seed of an example is
its program id (a companion's: its file name without ``.ppy``, e.g. ``geometric.invariant``), so moving a file
into another folder does not change its samples.

Left out: examples with parameters or constructs the simulator does not implement (``sample_pgf``,
``Pr``/``Ex`` of ``dist`` values), the examples whose sidecar says ``simulator.skip`` (with the reason), and
the slow ones (``simulator.slow``, in seconds) unless ``PRODIGY_FUZZ=nightly`` (the weekly
workflow ``.github/workflows/fuzzing.yml``). Each comparison runs in a child process with a time
budget (:data:`BUDGET`) and a memory limit (:func:`tests.fuzzing.oracles.isolated`), so a slow or
memory-hungry example fails on its own instead of hanging or killing the whole run.
"""
import os
from pathlib import Path

import pytest

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.session import AnalysisSession
from prodigy.language.parser import parse_program
from prodigy.simulator import UnsupportedConstruct, compare, simulate
from prodigy.examples import SimulatorHints
from tests.examples.catalog import CATALOG, all_files
from tests.fuzzing.oracles import ProgramCrash, ProgramError, ProgramTimeout, isolated

RUNS = 3000
UNROLL = 30
LOOP_BUDGET = 1000
pytestmark = pytest.mark.fuzz
NIGHTLY = os.environ.get("PRODIGY_FUZZ") == "nightly"
BUDGET = 900.0 if NIGHTLY else 100.0
"""Seconds for the analysis and simulation of one example (the slowest need about 80 s)."""

PROGRAMS = {program.path: program for program in CATALOG.programs}
"""The programs of the catalog by file; a companion file (an invariant, a counterpart) has no entry and no hints."""
FILES = {(PROGRAMS[path].id if path in PROGRAMS else path.name.removesuffix(".ppy")): path for path in all_files()}
"""Every program and companion by its name, which is also its seed."""


def _hints(path: Path) -> SimulatorHints:
    """How the program at ``path`` is compared: its sidecar's ``simulator`` table (``docs/source/examples.md``)."""
    program = PROGRAMS.get(path)
    return program.simulator if program is not None else SimulatorHints()


def _examples():
    for name, path in FILES.items():
        hints = _hints(path)
        if hints.skip:
            yield pytest.param(name, marks=pytest.mark.skip(reason=hints.skip))
        elif not NIGHTLY and hints.slow:
            yield pytest.param(name, marks=pytest.mark.skip(reason="slow; only with PRODIGY_FUZZ=nightly"))
        else:
            yield name


def _compare(name: str) -> str:
    """Analyses and simulates the example ``name``; the mismatches, or ``skip: <reason>``."""
    source = FILES[name].read_text(encoding="utf-8")
    program = parse_program(source, "ppy")
    try:
        simulation = simulate(program, RUNS, seed=name, loop_budget=LOOP_BUDGET)
    except UnsupportedConstruct as reason:
        return f"skip: the simulator does not implement {reason}"
    session = AnalysisSession(program, source=source, config=ForwardAnalysisConfig(),
                              decisions={"*": f"iterate:iterations={_hints(FILES[name]).unroll or UNROLL}"},
                              capture_output=True,
                              coefficient_limit=12)
    result = session.run().to_json()
    if result["status"] == "error" and "observing a valid run is 0" in result["error"]["message"]:
        # no run terminates and passes the observations; the simulation must not see one either
        return "" if not simulation.samples else "the analysis finds no valid run, the simulation does"
    if result["status"] != "ok":
        return f"status {result['status']}: {result['error']}"
    return "\n".join(map(str, compare(program, result, simulation)))


@pytest.mark.parametrize("name", list(_examples()))
def test_example_agrees_with_simulation(name):
    try:
        mismatches = isolated(_compare, name, seconds=BUDGET, seed=name)
    except (ProgramTimeout, ProgramCrash) as reason:
        pytest.fail(f"{name}: {reason}")
    except ProgramError as error:
        pytest.fail(f"{name}:\n{error}")
    if mismatches.startswith("skip: "):
        pytest.skip(mismatches.removeprefix("skip: "))
    assert not mismatches, mismatches


def test_every_file_has_its_own_seed():
    assert len(FILES) == len(all_files())


def test_most_examples_are_compared():
    compared = [p for p in _examples() if isinstance(p, str)]
    assert len(compared) >= 60
