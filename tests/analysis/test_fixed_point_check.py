"""
The occupation-invariant certificate rests on the fixed point I = Ψ(I) (#117). Parameter values from a solver are only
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
from prodigy.analysis.loops.api import CandidateKind
from prodigy.analysis.loops.invariants.exact import invariant_synthesis, invariant_verification
from prodigy.analysis.loops.invariants.exact.invariant_synthesis import RationalFunctionEnumeration
from prodigy.analysis.loops.invariants.exact.invariant_verification import UserInput
from prodigy.cli.proofs import _loop_task  # pylint: disable=protected-access  # the task of a CLI command
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.loop_strategies import Bound
from prodigy.analysis.session import AnalysisSession
from prodigy.distribution.gf.sympy.engine import SympyGF
from tests.distribution.engines import ENGINES, skip_unless_installed
from prodigy.distribution.measure import GFMeasure
from tests.measures import measure
from tests.programs import GEOMETRIC_LOOP, with_queries

GEOMETRIC = with_queries(GEOMETRIC_LOOP, "Ex[c]")


def analyse(decision, engine=ForwardAnalysisConfig.Engine.SYMPY):
    config = ForwardAnalysisConfig(engine=engine)
    session = AnalysisSession(parse_program(GEOMETRIC), source=GEOMETRIC, config=config,
                              decisions={"0": decision}, capture_output=True)
    return session.run().to_json()


def check_occupation_invariant(invariant):
    return {"strategy": "check-occupation-invariant", "params": {"invariant": invariant}}


@pytest.mark.parametrize("engine", ENGINES)
def test_exact_invariant_is_certified(engine):
    result = analyse(check_occupation_invariant("(x + 1/2)/(1 - c/2)"), engine)
    assert result["status"] == "ok" and result["bounds"]["kind"] == Bound.EXACT


@pytest.mark.parametrize("engine", ENGINES)
def test_nearly_exact_invariant_is_refuted(engine):
    result = analyse(check_occupation_invariant("(x + 1/2)/(1 - 50000000000000000001/100000000000000000000*c)"), engine)
    assert result["status"] == "error"
    assert result["error"]["verdict"] == "refuted"


# Refuted vs. not proven (#123)

@pytest.mark.parametrize("engine", ENGINES)
def test_wrong_rational_invariant_is_refuted(engine):
    result = analyse(check_occupation_invariant("(x + 1/3)/(1 - c/2)"), engine)
    assert result["status"] == "error"
    assert result["error"]["verdict"] == "refuted"
    assert result["error"]["details"]["verdict"] == "refuted"
    assert result["error"]["details"]["difference"]
    assert result["loops"][0]["certificates"][0]["verdict"] == "refuted"


@pytest.mark.parametrize("engine", ENGINES)
def test_non_rational_difference_is_not_refuted(engine):
    # wrong (Φ(I) - I = 1 + c - exp(c)), but exact cancellation cannot show that exp(c) - 1 - c is nonzero
    result = analyse(check_occupation_invariant("(x + 1/2)/(1 - c/2) + exp(c) - 1 - c"), engine)
    assert result["status"] == "error"
    assert result["error"]["verdict"] == "unknown"
    assert "not proven" in result["error"]["message"]


@pytest.mark.parametrize("engine, status, verdict", [
    (ForwardAnalysisConfig.Engine.SYMPY, "ok", None),
    (ForwardAnalysisConfig.Engine.GINAC, "error", "unknown"),
])
def test_correct_but_unproven_invariant_is_not_refuted(engine, status, verdict):
    # sin(c)^2 + cos(c)^2 - 1 = 0: SymPy's simplify proves it, GiNaC cannot
    result = analyse(check_occupation_invariant("(x + 1/2)/(1 - c/2) + sin(c)^2 + cos(c)^2 - 1"), engine)
    assert result["status"] == status
    assert (result["error"] or {}).get("verdict") == verdict


@pytest.mark.parametrize("engine", ENGINES)
def test_template_without_solution_is_not_refuted(engine):
    # (x + a)/(1 - c/3) is wrong for every a, but the solver's search is incomplete
    result = analyse(check_occupation_invariant("(x + a)/(1 - c/3)"), engine)
    assert result["status"] == "error"
    assert result["error"]["verdict"] == "unknown"


def test_solved_parameter_is_certified():
    result = analyse(check_occupation_invariant("(x + a)/(1 - c/2)"))
    assert result["status"] == "ok" and result["bounds"]["kind"] == Bound.EXACT
    assert result["loops"][0]["certificates"][0]["solutions"] == [{"a": "1/2"}]


def test_wrong_solution_of_the_solver_is_not_certified(monkeypatch):
    monkeypatch.setattr(SympyGF, "_parameter_solutions", lambda self, parameters: [{"a": "1/2 + 1/10^20"}])
    result = analyse(check_occupation_invariant("(x + a)/(1 - c/2)"))
    assert result["status"] == "error"


def test_ginac_proposes_parameters_of_a_linear_system():
    """GiNaC's solver (linear systems) proposes ``a = 1/2``; the exact fixed-point check certifies it."""
    skip_unless_installed(ForwardAnalysisConfig.Engine.GINAC)
    result = analyse(check_occupation_invariant("(x + a)/(1 - c/2)"), ForwardAnalysisConfig.Engine.GINAC)
    assert result["status"] == "ok" and result["bounds"]["kind"] == Bound.EXACT
    assert result["loops"][0]["certificates"][0]["solutions"] == [{"a": "1/2"}]


def test_ginac_says_why_it_proposes_nothing_for_a_nonlinear_system():
    """A system nonlinear in the parameters: no proposal, "not implemented" with the bindings' reason, and the
    verdict stays unknown."""
    skip_unless_installed(ForwardAnalysisConfig.Engine.GINAC)
    result = analyse(check_occupation_invariant("(x + a*a)/(1 - c/2)"), ForwardAnalysisConfig.Engine.GINAC)
    assert result["status"] == "error" and result["error"]["verdict"] == "unknown"
    assert "not implemented" in result["error"]["details"]["reason"]
    assert "prodigy-ginac-bindings#44" in result["error"]["details"]["reason"]


def wrong_solutions(_equation, numerator_unknowns, denominator_unknowns, *_args, **_kwargs):
    """Proposes a = 1/2 + 10^-20 for every template; the right value would be 1/2."""
    return [{p: sympy.Rational(1, 2) + sympy.Rational(1, 10 ** 20)
             for p in [*numerator_unknowns, *denominator_unknowns]}]


def one_template(_strategy, variables, factory, **_heuristics):
    """A synthesis strategy with the single template (x + a)/(1 - c/2) (the enumeration is endless)."""
    template = factory.parse("(x + a)/(1 - c/2)", *variables)
    return SimpleNamespace(name="one template",
                           template_heuristics=SimpleNamespace(generate=lambda: iter([template])),
                           positivity_heuristics=SimpleNamespace(is_positive=lambda _: True))


@pytest.mark.parametrize("engine", ENGINES)
def test_synthesised_parameter_is_certified(monkeypatch, engine):
    monkeypatch.setattr(invariant_synthesis.SynthesisStrategies, "make", one_template)
    result = analyse("rational-function-enumeration", engine)
    assert result["status"] == "ok" and result["bounds"]["kind"] == Bound.EXACT


@pytest.mark.parametrize("engine", ENGINES)
def test_wrong_solution_of_the_synthesis_solver_is_not_certified(monkeypatch, engine):
    monkeypatch.setattr(invariant_synthesis.SynthesisStrategies, "make", one_template)
    monkeypatch.setattr(invariant_synthesis, "solve_template", wrong_solutions)
    result = analyse("rational-function-enumeration", engine)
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
    result = CliRunner().invoke(cli, ["analyze", str(program), "--loop", f"0=check-occupation-invariant:invariant={invariant}"])
    assert verdict in result.output


# The CLI's `prodigy invariant_synthesis` runs the check and the synthesis in the frame of a session of its own
# (P5b of #512): the loop body runs in that session, with its configuration.

@pytest.mark.parametrize("engine", ENGINES)
def test_check_and_synthesis_run_in_the_given_session(engine, monkeypatch):
    skip_unless_installed(engine)
    config = ForwardAnalysisConfig(engine=engine)
    program = parse_program(GEOMETRIC)
    loop = program.instructions[1]
    start = config.factory.parse("x", "x", "c")   # after x = 1
    session = AnalysisSession.detached(config)
    seen = []
    original = AnalysisSession.on_instruction

    def on_instruction(self, instruction):
        seen.append(self)
        return original(self, instruction)

    monkeypatch.setattr(AnalysisSession, "on_instruction", on_instruction)
    frame = frame_in(session, ProgramInfo(program))
    assert frame.config is config

    invariant = config.factory.parse("(x + 1/2)/(1 - c/2)", "x", "c")
    state = ProgramState(measure(start), GFMeasure.empty(config.factory))
    task = _loop_task("check-occupation-invariant", {"invariant": str(invariant)}, frame, loop, state)
    [checked] = UserInput(task, None, param="invariant", kind=CandidateKind.SUPERINVARIANT)
    assert checked.value.is_equal(invariant).proven and checked.equation.proven
    assert seen and all(context is session for context in seen)

    task = _loop_task("rational-function-enumeration", {"time-limit": 60, "template-time-limit": 10}, frame, loop, state)
    found = list(RationalFunctionEnumeration(task, None))
    assert any(candidate.nonnegative is True and candidate.value.is_equal(invariant).proven for candidate in found)
    assert all(context is session for context in seen)


def test_a_session_has_one_configuration():
    """The positional semantics still takes a configuration; another one than the session's is refused."""
    session = AnalysisSession.detached(ForwardAnalysisConfig())
    program = parse_program(GEOMETRIC)
    zero = GFMeasure.empty(session.config.factory, "x", "c")
    other = ForwardAnalysisConfig(use_latex=not session.config.use_latex)
    with pytest.raises(ValueError, match="configuration"):
        analyzer_in(session)(program.instructions[:1], ProgramInfo(program), zero, zero, other)
    with pytest.raises(ValueError, match="configuration"):
        compute_semantics(program.instructions[:1], ProgramInfo(program), ProgramState(zero, zero), config=other,
                          session=session)
