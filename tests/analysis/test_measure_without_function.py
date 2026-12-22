"""
A measure need not be a generating function (#572, ``docs/source/design-measure.md`` §4.2): programs run on a
:class:`~tests.weight_table.WeightTable`, a measure that is held as a table of weights. The statements, the queries for
numbers and the iteration of a loop use only what every measure can do, and give the same as on a generating function;
what works on a formula ends with "not implemented" and says for what it needs one.
"""
from fractions import Fraction

import pytest

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loops.api import Bound
from prodigy.analysis.loops.rules.common import exit_part_converges, series_identity
from prodigy.analysis.session import AnalysisSession, compute_discrete_distribution
from prodigy.distribution.measure import GFMeasure
from prodigy.distribution.printing import print_distribution
from prodigy.distribution.values import Undecided
from prodigy.language import parse_program
from prodigy.language.numeric import constant_value
from tests.distribution.engines import ENGINES, skip_unless_installed
from tests.weight_table import WeightTable

FORMULA = "not held as a generating function"

STATEMENTS = """x: nat;
y: nat;
def f(a: nat) -> nat { b: nat; b = unif(0, 1); return a + b; }
x = unif(0, 3);
{ y = x + 1; } [1/3] { y = f(1); }
if (y > 1) { x = x * 2; } else { { x = 0; } [1/(x + 1)] { skip; } }
observe(x < 6);
y = y - 1;
loop (2) { { x = x + 1; } [1/2] { abort; } }
"""
QUERIES = "query Pr[x == 2];\nquery Ex[x + y];\n"

LOOP = """x: nat;
y: nat;
x = 1;
while (x == 1) { { x = 0; } [1/2] { y = y + 1; } }
"""


def _run(source, engine, start, decision=None):
    """The output of ``source`` on ``start`` (called with the engine's factory and the variables), and its session."""
    skip_unless_installed(engine)
    program = parse_program(source)
    config = ForwardAnalysisConfig(engine=engine)
    session = AnalysisSession(program, source=source, config=config, decisions=decision or {}, capture_output=True)
    dist, _ = compute_discrete_distribution(program, start(config.factory, *sorted(program.variables)), config,
                                            session=session)
    return dist, session


def _table(_, *variables):
    return WeightTable.one(*variables)


def _weights(dist):
    return {tuple(sorted(state.valuations.items())): str(weight) for weight, state in dist.terms()}


@pytest.mark.parametrize("engine", ENGINES)
def test_a_loop_free_program_runs_on_a_table_of_weights(engine):
    table, on_table = _run(STATEMENTS + QUERIES, engine, _table)
    function, on_function = _run(STATEMENTS + QUERIES, engine, GFMeasure.one)
    assert isinstance(table, WeightTable) and table.generating_function is None
    assert len(table.weights) > 5
    for state, weight in table._states():  # pylint: disable=protected-access
        condition = " and ".join(f"{name} == {value}" for name, value in state.items())
        assert Fraction(str(function.mass_of(condition)).replace(" ", "")) == weight
    assert [query.value.exact for query in on_table.queries] == [query.value.exact for query in on_function.queries]
    assert on_table.bound_kind == on_function.bound_kind == Bound.EXACT


@pytest.mark.parametrize("engine", ENGINES)
def test_the_iteration_of_a_loop_runs_on_a_table_of_weights(engine):
    """``lower_bound_by_iteration`` compares and adds measures only."""
    dist, session = _run(LOOP, engine, _table, {"0": {"strategy": "iterate", "params": {"iterations": 4}}})
    assert dist.weights == {(0, n): Fraction(1, 2 ** (n + 1)) for n in range(4)}
    assert session.bound_kind == Bound.LOWER and constant_value(session.residual) == Fraction(1, 16)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("strategy, params", [
    ("check-occupation-invariant", {"invariant": "(x + 1/2)/(1 - y/2)"}),
    ("rational-function-enumeration", {}),
    ("linear-program-search", {}),
])
def test_a_strategy_that_needs_a_formula_says_so(engine, strategy, params):
    with pytest.raises(NotImplementedError, match=f"(invariant|search) is not implemented for .* {FORMULA}"):
        _run(LOOP, engine, _table, {"0": {"strategy": strategy, "params": params}})


@pytest.mark.parametrize("engine", ENGINES)
def test_the_automatic_strategy_falls_back_to_the_iteration(engine):
    dist, session = _run(LOOP, engine, _table, {"0": {"strategy": "auto", "params": {"iterations": 3}}})
    assert len(dist.weights) == 3 and session.bound_kind == Bound.LOWER


@pytest.mark.parametrize("engine", ENGINES)
def test_a_query_that_prints_a_closed_form_says_so(engine):
    _, session = _run(STATEMENTS + "print;\nquery Pr[x];\n", engine, _table)
    assert len(session.queries) == 2 and all(FORMULA in query.error["message"] for query in session.queries)


def test_a_closed_form_is_not_printed():
    with pytest.raises(NotImplementedError, match=f"Printing a closed form .* {FORMULA}"):
        print_distribution(WeightTable.one("x"))


def test_the_series_identity_holds_without_a_closed_form():
    """The premise is about a formula whose series may diverge; decided on the weights, the equation needs none."""
    program = parse_program(LOOP)
    table = WeightTable.one("x", "y")
    assert series_identity(table, ["x", "y"], program.instructions[1], Undecided("open")) == "no closed form"
    assert exit_part_converges(table)
