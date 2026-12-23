"""
The states of an analysis are measures (#572, ``docs/source/design-measure.md`` §4.2): every state of a run on a proven
input is one without a reason of an escape, an outcome with a guarantee never comes from the escape, and an instruction
on measures that the check of a candidate reaches gets a measure that says why it may be none.
"""
import pytest

from prodigy.analysis.analyzer import frame_in
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import ProgramState, on_measures
from prodigy.analysis.instructionhandler import while_handler
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.loops.api import Bound
from prodigy.analysis.session import AnalysisSession, compute_discrete_distribution
from prodigy.distribution.measure import GFMeasure, MassKnowledge, function_of
from prodigy.language import parse_program
from tests.distribution.engines import ENGINES, skip_unless_installed

UNPROVEN = "(7/13 * (3 * x ** 3 - 16 * x) / (x ** 2 + 8 * x - 16)) ** 2"
"""A probability generating function that no rule proves to be one (its poles are irrational and double)."""


def _run(source, engine, decisions=None):
    """The final states of ``source``, its session and the states after its top-level instructions."""
    skip_unless_installed(engine)
    program = parse_program(source)
    config = ForwardAnalysisConfig(engine=engine)
    session = AnalysisSession(program, source=source, config=config, decisions=decisions or {}, capture_output=True)
    states = []
    result = compute_discrete_distribution(program, GFMeasure.one(config.factory, *program.variables), config,
                                           lambda _, dist, error: states.extend([dist, error]), session=session)
    return result, session, states


def _check(invariant):
    return {"strategy": "check-occupation-invariant", "params": {"invariant": invariant}}


# -- on_measures -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
def test_a_state_of_measures_is_passed_on_as_it_is(engine):
    """The same objects, so that whatever the run keeps about a measure (its upper bound) is found again."""
    skip_unless_installed(engine)
    factory = ForwardAnalysisConfig(engine=engine).factory
    state = ProgramState(GFMeasure.one(factory, "x"), GFMeasure.empty(factory))
    seen = []
    result = on_measures(state, "a guess", lambda measured: seen.append(measured) or measured)
    assert seen[0].dist is state.dist and seen[0].error is state.error
    assert result.dist is state.dist and result.error is state.error


@pytest.mark.parametrize("engine", ENGINES)
def test_a_state_of_functions_gets_the_reason_and_comes_back_as_functions(engine):
    skip_unless_installed(engine)
    factory = ForwardAnalysisConfig(engine=engine).factory
    state = ProgramState(factory.parse("1 - x", "x"), factory.parse("0"))
    seen = []
    result = on_measures(state, "a guess", lambda measured: seen.append(measured) or measured)
    assert seen[0].dist.unproven_reason == seen[0].error.unproven_reason == "a guess"
    assert result == state


# -- the states of a run -----------------------------------------------------------------------------------------------

PROGRAMS = {
    "statements": "x: nat;\ny: nat;\nx = geometric(1/2);\ny = unif(1, 4);\nif (x < y) { x = x + y; } else { y = 0; }\n"
                  "observe(not (x % 3 == 1));\n{ x = x // 2; } [1/(y + 2)] { y = iid(bernoulli(1/3), x); }\n",
    "loop": "x: nat;\nc: nat;\nx = 1;\nwhile (x == 1) { { x = 0; } [1/2] { c = c + 1; } }\nc = c + x;\n",
    "nested inference": "def f(n: nat) -> nat { a: nat = geometric(1/2); observe(a < 5); return a + n; }\n"
                        "y: nat = unif(0, 2);\nd: dist = infer(f, y);\nx: nat = sample(d);\nz: nat = f(x);\n",
    "query block": "x: nat;\ny: nat;\ny = unif(1, 3);\nquery { x = unif(1, 3); observe(not (x == y)); }\nx = x + y;\n",
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("decision", ["iterate:iterations=4", "rational-function-enumeration"])
def test_the_states_of_a_loop_are_measures(engine, decision):
    result, session, states = _run(PROGRAMS["loop"], engine, {"0": decision})
    assert session.bound_kind in (Bound.LOWER, Bound.UPPER, Bound.EXACT)
    for state in [*result, *states]:
        assert state.unproven_reason is None and not function_of(state, "a test").is_non_negative().refuted


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", ["statements", "nested inference", "query block"])
def test_the_states_of_a_loop_free_run_are_measures_of_finite_mass(engine, name):
    result, session, states = _run(PROGRAMS[name], engine)
    assert session.bound_kind == Bound.EXACT
    for state in [*result, *states]:
        assert state.unproven_reason is None and not function_of(state, "a test").is_non_negative().refuted
        assert state.mass_knowledge is MassKnowledge.FINITE and not state.has_finite_mass().refuted


# -- the escape gives no guarantee -------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
def test_a_draw_from_an_unproven_generating_function_leaves_the_reason(engine):
    (dist, error), session, _ = _run(f"x: nat;\ny: nat;\nx = sample_pgf({UNPROVEN}, x);\ny = x + 1;\n", engine)
    assert session.bound_kind == Bound.UNKNOWN
    assert "is not proven to be a probability generating function" in dist.unproven_reason
    assert error.unproven_reason is None


@pytest.mark.parametrize("engine", ENGINES)
def test_an_invariant_of_undecided_sign_leaves_the_reason(engine):
    """The symmetric random walk from 1 with the invariant ``I + a*H``, ``H`` a solution of the homogeneous equation."""
    source = "n: nat;\nn = 1;\nwhile (n > 0) { { n = n - 1; } [1/2] { n = n + 1; } }\nn = n + 1;\n"
    invariant = "1 + 2*n/(1-n) + a*(n/(1-n)^2 + 1/2)"
    (dist, _), session, _ = _run(source, engine, {"0": _check(invariant)})
    assert session.bound_kind == Bound.UNKNOWN and "not proven non-negative" in dist.unproven_reason
    (dist, _), session, _ = _run(source, engine, {"0": _check("1 + 2*n/(1-n)")})
    assert session.bound_kind == Bound.UPPER and dist.unproven_reason is None


@pytest.mark.parametrize("engine", ENGINES)
def test_only_the_check_of_a_candidate_runs_a_loop_on_an_unproven_measure(engine, monkeypatch):
    """The inner loop runs on the state of the program, a measure, and on the outer candidate, which may be none."""
    source = ("x: nat;\ny: nat;\nx = 1;\nwhile (x == 1) {\n  y = 1;\n  while (y == 1) { { y = 0; } [1/2] { skip; } }\n"
              "  x = 0;\n}\n")
    seen = []
    original = while_handler.handle
    monkeypatch.setattr(while_handler, "handle",
                        lambda frame, loop, state: seen.append((frame.context.silent, state.dist.unproven_reason))
                        or original(frame, loop, state))
    (dist, _), session, _ = _run(source, engine, {"0": _check("x + 1"), "1": _check("x*(2*y + 1)")})
    assert session.bound_kind == Bound.EXACT and dist.unproven_reason is None
    assert {silent for silent, _ in seen} == {False, True}
    for silent, reason in seen:
        assert (reason is not None) == silent, seen


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("term", ["x*y*(1 - v)", "x*y*(v - 1)", "x*y^2*(1 - 2*v + v^2)"])
def test_nested_inference_on_a_candidate_whose_weights_cancel(engine, term):
    """A part of mass 0 is empty for a measure. In a candidate of any sign the weights of a part may cancel: its
    values of ``y`` are passed over by ``infer``, and the candidate must not get a guarantee for that."""
    source = ("def f(n: nat) -> nat { a: nat = bernoulli(1/2); return a + n; }\n"
              "def g(n: nat) -> nat { d: dist = infer(f, n); return sample(d); }\n"
              "x: nat;\ny: nat;\nv: nat;\nw: nat;\nx = 1;\nwhile (x == 1) { w = g(y); x = 0; }\n")
    (dist, _), session, _ = _run(source, engine, {"0": _check("x + 1/2 + 1/2*w")})
    assert session.bound_kind == Bound.EXACT and dist.unproven_reason is None
    skip_unless_installed(engine)
    session = AnalysisSession(parse_program(source), source=source, config=ForwardAnalysisConfig(engine=engine),
                              decisions={"0": _check(f"x + 1/2 + 1/2*w + {term}")}, capture_output=True)
    result = session.run().to_json()
    assert result["status"] == "error" or result["bounds"]["kind"] == Bound.UNKNOWN, result["bounds"]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_traced_check_of_a_candidate_keeps_functions(engine):
    """A frame runs a body on functions and gives functions back, also through a loop."""
    skip_unless_installed(engine)
    program = parse_program("x: nat;\ny: nat;\nwhile (y == 1) { { y = 0; } [1/2] { skip; } }\nx = x + 1;\n")
    config = ForwardAnalysisConfig(engine=engine)
    session = AnalysisSession(program, source="", config=config, decisions={"*": "iterate:iterations=2"},
                              capture_output=True)
    frame = frame_in(session, ProgramInfo(program))
    signed = ProgramState(config.factory.parse("1 - x*y", "x", "y"), config.factory.parse("0"))
    with session.sub_analysis("a candidate"):
        result = frame.run(program.instructions, signed)
    assert isinstance(result.dist, config.factory)
    assert result.dist.is_equal(config.factory.parse("x - 3/4*x^2", "x", "y")).proven
