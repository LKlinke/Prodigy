"""
The EVT certificate rests on the fixed point I = Φ(I) (#117). Parameter values from a solver are only
proposals: an invariant is certified only if it is a proven fixed point with these values substituted.
"""
from types import SimpleNamespace

import pytest
import sympy
from prodigy.language import parse_program

from prodigy.analysis.analyzer import analyzer_in, frame_in
from prodigy.analysis.context import ProgramState
from prodigy.analysis.session import compute_semantics
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loops.invariants.exact import invariant_synthesis, invariant_verification
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import SynthesisStrategies
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.loops.invariants.exact import strategies as exact_strategies
from prodigy.analysis.loop_strategies import Bound
from prodigy.analysis.session import AnalysisSession
from tests.distribution.engines import ENGINES, skip_unless_installed
from tests.programs import GEOMETRIC_LOOP, with_queries

GEOMETRIC = with_queries(GEOMETRIC_LOOP, "Ex[c]")


def analyse(decision, engine=ForwardAnalysisConfig.Engine.SYMPY):
    config = ForwardAnalysisConfig(engine=engine)
    session = AnalysisSession(parse_program(GEOMETRIC), source=GEOMETRIC, config=config,
                              decisions={"0": decision}, capture_output=True)
    return session.run().to_json()


def evt_invariant(invariant):
    return {"strategy": "evt_invariant", "params": {"invariant": invariant}}


@pytest.mark.parametrize("engine", ENGINES)
def test_exact_invariant_is_certified(engine):
    result = analyse(evt_invariant("(x + 1/2)/(1 - c/2)"), engine)
    assert result["status"] == "ok" and result["bounds"]["kind"] == Bound.EXACT


@pytest.mark.parametrize("engine", ENGINES)
def test_nearly_exact_invariant_is_refuted(engine):
    result = analyse(evt_invariant("(x + 1/2)/(1 - 50000000000000000001/100000000000000000000*c)"), engine)
    assert result["status"] == "error"
    assert result["error"]["verdict"] == "refuted"


# Refuted vs. not proven (#123)

@pytest.mark.parametrize("engine", ENGINES)
def test_wrong_rational_invariant_is_refuted(engine):
    result = analyse(evt_invariant("(x + 1/3)/(1 - c/2)"), engine)
    assert result["status"] == "error"
    assert result["error"]["verdict"] == "refuted"
    assert result["error"]["details"]["verdict"] == "refuted"
    assert result["error"]["details"]["difference"]
    assert result["loops"][0]["certificates"][0]["verdict"] == "refuted"


@pytest.mark.parametrize("engine", ENGINES)
def test_non_rational_difference_is_not_refuted(engine):
    # wrong (Φ(I) - I = 1 + c - exp(c)), but exact cancellation cannot show that exp(c) - 1 - c is nonzero
    result = analyse(evt_invariant("(x + 1/2)/(1 - c/2) + exp(c) - 1 - c"), engine)
    assert result["status"] == "error"
    assert result["error"]["verdict"] == "unknown"
    assert "not proven" in result["error"]["message"]


@pytest.mark.parametrize("engine, status, verdict", [
    (ForwardAnalysisConfig.Engine.SYMPY, "ok", None),
    (ForwardAnalysisConfig.Engine.GINAC, "error", "unknown"),
])
def test_correct_but_unproven_invariant_is_not_refuted(engine, status, verdict):
    # sin(c)^2 + cos(c)^2 - 1 = 0: SymPy's simplify proves it, GiNaC cannot
    result = analyse(evt_invariant("(x + 1/2)/(1 - c/2) + sin(c)^2 + cos(c)^2 - 1"), engine)
    assert result["status"] == status
    assert (result["error"] or {}).get("verdict") == verdict


@pytest.mark.parametrize("engine", ENGINES)
def test_template_without_solution_is_not_refuted(engine):
    # (x + a)/(1 - c/3) is wrong for every a, but the solver's search is incomplete
    result = analyse(evt_invariant("(x + a)/(1 - c/3)"), engine)
    assert result["status"] == "error"
    assert result["error"]["verdict"] == "unknown"


def test_solved_parameter_is_certified():
    result = analyse(evt_invariant("(x + a)/(1 - c/2)"))
    assert result["status"] == "ok" and result["bounds"]["kind"] == Bound.EXACT
    assert result["loops"][0]["certificates"][0]["solutions"] == [{"a": "1/2"}]


def test_wrong_solution_of_the_solver_is_not_certified(monkeypatch):
    a = sympy.Symbol("a")
    monkeypatch.setattr(invariant_verification.sympy, "solve",
                        lambda *args, **kwargs: [{a: sympy.Rational(1, 2) + sympy.Rational(1, 10 ** 20)}])
    result = analyse(evt_invariant("(x + a)/(1 - c/2)"))
    assert result["status"] == "error"


def wrong_solutions(_equation, numerator_unknowns, denominator_unknowns, *_args, **_kwargs):
    """Proposes a = 1/2 + 10^-20 for every template; the right value would be 1/2."""
    return [{p: sympy.Rational(1, 2) + sympy.Rational(1, 10 ** 20)
             for p in [*numerator_unknowns, *denominator_unknowns]}]


def one_template(_strategy, variables, factory, **_heuristics):
    """A synthesis strategy with the single template (x + a)/(1 - c/2) (the enumeration is endless)."""
    template = factory.from_expr("(x + a)/(1 - c/2)", *variables)
    return SimpleNamespace(name="one template",
                           template_heuristics=SimpleNamespace(generate=lambda: iter([template])),
                           positivity_heuristics=SimpleNamespace(is_positive=lambda _: True))


@pytest.mark.parametrize("engine", ENGINES)
def test_synthesised_parameter_is_certified(monkeypatch, engine):
    monkeypatch.setattr(exact_strategies.SynthesisStrategies, "make", one_template)
    result = analyse("evt_synthesis", engine)
    assert result["status"] == "ok" and result["bounds"]["kind"] == Bound.EXACT


@pytest.mark.parametrize("engine", ENGINES)
def test_wrong_solution_of_the_synthesis_solver_is_not_certified(monkeypatch, engine):
    monkeypatch.setattr(exact_strategies.SynthesisStrategies, "make", one_template)
    monkeypatch.setattr(invariant_synthesis, "solve_template", wrong_solutions)
    result = analyse("evt_synthesis", engine)
    assert result["status"] == "error"


@pytest.mark.parametrize("invariant, verdict", [
    ("(x + 1/3)/(1 - c/2)", "Verdict: refuted"),
    ("(x + 1/2)/(1 - c/2) + exp(c) - 1 - c", "Verdict: not proven"),
])
def test_cli_shows_the_verdict(tmp_path, invariant, verdict):
    from click.testing import CliRunner  # pylint: disable=import-outside-toplevel
    from prodigy.cli import cli  # pylint: disable=import-outside-toplevel
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    result = CliRunner().invoke(cli, ["analyze", str(program), "--loop", f"0=evt_invariant:invariant={invariant}"])
    assert verdict in result.output


# The CLI's `prodigy invariant_synthesis` runs the check and the synthesis in the frame of a session of its own
# (P5b of #512): the loop body runs in that session, with its configuration.

@pytest.mark.parametrize("engine", ENGINES)
def test_check_and_synthesis_run_in_the_given_session(engine, monkeypatch):
    skip_unless_installed(engine)
    config = ForwardAnalysisConfig(engine=engine)
    program = parse_program(GEOMETRIC)
    loop = program.instructions[1]
    start = config.factory.from_expr("x", "x", "c")   # after x = 1
    session = AnalysisSession.detached(config)
    seen = []
    original = AnalysisSession.on_instruction

    def on_instruction(self, instruction):
        seen.append(self)
        return original(self, instruction)

    monkeypatch.setattr(AnalysisSession, "on_instruction", on_instruction)
    frame = frame_in(session, ProgramInfo(program))
    assert frame.config is config

    invariant = config.factory.from_expr("(x + 1/2)/(1 - c/2)", "x", "c")
    terminating = invariant_verification.evt_invariant_check(frame, loop, start, invariant)[0]
    assert terminating.decide_equal(config.factory.from_expr("1/(2 - c)", "x", "c")) is True
    assert seen and all(context is session for context in seen)

    strategy = SynthesisStrategies.from_config(config, program.variables.keys())
    found = invariant_synthesis.synthesize_evt_invariants(
        frame, loop, start, strategy, invariant_synthesis.SynthesisRun(time_limit=60, template_time_limit=10))
    assert any(positive is True and candidate.decide_equal(invariant) is True for candidate, positive in found)
    assert all(context is session for context in seen)


def test_a_session_has_one_configuration():
    """The positional semantics still takes a configuration; another one than the session's is refused."""
    session = AnalysisSession.detached(ForwardAnalysisConfig())
    program = parse_program(GEOMETRIC)
    zero = session.config.factory.from_expr("0", "x", "c")
    other = ForwardAnalysisConfig(use_simplification=not session.config.use_simplification)
    with pytest.raises(ValueError, match="configuration"):
        analyzer_in(session)(program.instructions[:1], ProgramInfo(program), zero, zero, other)
    with pytest.raises(ValueError, match="configuration"):
        compute_semantics(program.instructions[:1], ProgramInfo(program), ProgramState(zero, zero), config=other,
                          session=session)
