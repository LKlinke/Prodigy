"""
Who may make a measure without a proof (#572, ``docs/source/design-measure.md`` §4.2).

A :class:`~prodigy.distribution.measure.Measure` has non-negative weights, and the proof rules rely on it. The
constructor of ``GFMeasure`` checks nothing, the named entry of ``linear-program-search`` and ``with_finite_mass`` trust
their caller, and the escape ``as_unproven_measure`` marks a function whose sign is undecided. This test lists the
modules that may use each of them; a new caller needs a reason here. The second part shows that the type checker refuses
a generating function where a measure is needed, and the generating function of a measure in general.
"""
import ast
from pathlib import Path

import pytest

import prodigy

ROOT = Path(prodigy.__file__).parent
MEASURE = "distribution/measure.py"

ALLOWED = {
    # the constructor: every way to a measure is in its module
    "GFMeasure": {MEASURE},
    # the certificate that the exact checker of linear-program-search accepted
    "from_checked_certificate": {"analysis/loops/invariants/bounds/strategies.py"},
    "as_unproven_measure": {
        "analysis/loops/invariants/exact/candidate.py",  # the step of a candidate: proposes or refutes, never proves
        "analysis/loops/invariants/exact/strategies.py",  # an invariant whose sign is undecided: no guarantee
        "analysis/instructionhandler/sample_handler.py",  # sample_pgf(G, x) with a G that is not proven: no guarantee
        "web/requests.py",  # a closed form that the browser sends back
    },
    "with_finite_mass": {
        "analysis/session.py",  # the outputs of an exact run or a lower bound lie below an input of finite mass
        "analysis/loops/rules/common.py",  # a candidate whose finite mass is proven
    },
}


def _calls():
    """Every call in ``prodigy`` by the last name of the function, with its module and line."""
    for path in sorted(ROOT.rglob("*.py")):
        module = path.relative_to(ROOT).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=module)):
            if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
                yield node.func.id if isinstance(node.func, ast.Name) else node.func.attr, module, node


@pytest.mark.parametrize("name", ALLOWED)
def test_only_the_listed_modules_make_a_measure_without_a_proof(name):
    found = {module for called, module, _ in _calls() if called == name}
    assert found == ALLOWED[name]  # equal, so that the list has no module that no longer needs it


def test_the_constructor_is_called_under_its_name_only():
    """No alias, no subclass and no ``cls(…)`` outside the module gets around the list."""
    for path in sorted(ROOT.rglob("*.py")):
        module = path.relative_to(ROOT).as_posix()
        if module == MEASURE:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=module)):
            if isinstance(node, ast.ImportFrom) and node.module == "prodigy.distribution.measure":
                assert all(name.asname is None for name in node.names), f"{module}:{node.lineno}"
                assert all(not name.name.startswith("_") for name in node.names), f"{module}:{node.lineno}"
            if isinstance(node, ast.ClassDef):
                bases = {ast.unparse(base).rpartition(".")[2] for base in node.bases}
                assert not bases & {"Measure", "GFMeasure"}, f"{module}:{node.lineno}"


def test_a_conversion_takes_its_proof_from_the_rules():
    """A measure keeps the ``Proven`` that a rule of the engines returned; the only one written by hand is that of the
    named entry."""
    written = [f"{module}:{node.lineno}" for called, module, node in _calls()
               if called == "Proven" and module == MEASURE]
    assert len(written) == 1, written


SNIPPET = """
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import GFMeasure, Measure
from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.loops.invariants.exact.candidate import step_of_candidate
from prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant import lower_bound_by_finite_subinvariant
from prodigy.analysis.loops.rules.operators import exit_part, occupation_time_step
from prodigy.analysis.loops.rules.upper_bound_by_superinvariant import upper_bound_by_superinvariant
from prodigy.language import Expr, WhileInstr


def needs_a_measure(dist: Measure) -> None:
    ...


def statements_and_rules(frame: Frame, loop: WhileInstr, function: GeneratingFunction, dist: Measure) -> None:
    frame.run(loop.body, ProgramState(dist, dist.zero()))
    frame.run(loop.body, ProgramState(function, dist.zero()))  # refused: a statement runs on measures
    needs_a_measure(occupation_time_step(frame, loop, dist, dist))  # refused: the violation mass is forgotten
    upper_bound_by_superinvariant(frame, loop, dist, dist)
    upper_bound_by_superinvariant(frame, loop, dist, function)  # refused: a rule takes a measure
    lower_bound_by_finite_subinvariant(frame, loop, dist, function)  # refused: a rule takes a measure
    upper_bound_by_superinvariant(frame, loop, dist, step_of_candidate(frame, loop, dist, function).image)  # refused


def callers(function: GeneratingFunction, guard: Expr, dist: Measure) -> None:
    dist.generating_function.is_non_negative()  # refused: a measure has none, only a GFMeasure
    needs_a_measure(function)  # refused: a function of any sign
    needs_a_measure(GFMeasure.from_function(function))  # refused: the conversion may give no measure
    needs_a_measure(function.outside(guard))  # refused: a part of a function is a function
    converted = GFMeasure.from_function(function)
    if isinstance(converted, GFMeasure):
        needs_a_measure(converted)
        needs_a_measure(exit_part(converted, guard))
        needs_a_measure(converted.generating_function - converted.generating_function)  # refused: a difference
"""


@pytest.mark.slow
def test_the_type_checker_refuses_a_generating_function_where_a_measure_is_needed(tmp_path):
    api = pytest.importorskip("mypy.api")
    snippet = tmp_path / "snippet.py"
    snippet.write_text(SNIPPET, encoding="utf-8")
    output, _, _ = api.run([str(snippet), "--config-file", str(ROOT.parent / "pyproject.toml"),
                            "--cache-dir", str(tmp_path / "cache"), "--follow-imports", "silent"])
    refused = {int(line.split(":")[1]) for line in output.splitlines() if "snippet.py" in line and ": error: " in line}
    expected = {number for number, line in enumerate(SNIPPET.splitlines(), 1) if "# refused" in line}
    assert refused == expected, output
