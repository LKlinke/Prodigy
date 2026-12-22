"""The roles of a loop strategy (#552, #572): a candidate generator, a proof rule, a stopping policy and what is shown,
flattened into :class:`~prodigy.analysis.loops.api.LoopStrategy`; and the parts of the analysis that report through
the session instead of printing (#512)."""
import ast
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
from prodigy.language import parse_program

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loops.common import UnsupportedLoopError
from prodigy.analysis.loop_strategies import Candidate, CandidateKind, LoopStrategy, StrategyTexts, loop_strategies
from prodigy.analysis.loops import exploration, registry
from prodigy.analysis.loops.api import LoopTask, only
from prodigy.analysis.loops.invariants.exact import strategies as exact
from prodigy.analysis.loops.invariants.exact.invariant_verification import UserInput
from prodigy.analysis.loops.invariants.program_equivalence import UserProgram
from prodigy.analysis.session import AnalysisSession
from prodigy.distribution.gf.sympy.engine import SympyGF
from tests.programs import GEOMETRIC_LOOP, with_queries

GEOMETRIC = with_queries(GEOMETRIC_LOOP, "Pr[c == 0]")

STRATEGIES = {"auto", "iterate", "check-program-equivalence", "check-occupation-invariant",
              "rational-function-enumeration", "check-finite-occupation-subinvariant", "linear-program-search",
              "ask-language-model-for-superinvariant", "ask-language-model-for-subinvariant"}
"""The built-in strategies of design-measure.md §6.5; ``explore-occupation-times`` is the exploration mode."""


def analyse(source, decisions):
    session = AnalysisSession(parse_program(source), source=source, config=ForwardAnalysisConfig(), decisions=decisions,
                              capture_output=True)
    return session.run().to_json()


def test_the_strategies_have_their_new_names_and_no_old_name_is_registered():
    names = {strategy.name for strategy in loop_strategies()}
    assert STRATEGIES | {"explore-occupation-times"} <= names
    assert not {"invariant", "evt_invariant", "evt_synthesis", "ai_invariant", "unroll", "mass_threshold",
                "evt_subinvariant", "evt_sandwich", "evt_iterate"} & names


def _task(params, unconditioned=False, violated=False):
    """A stand-in for a loop task: what a strategy and the generator ``UserInput`` read of it."""
    log = []

    def param(name):
        log.append(f"param {name}")
        return params[name]

    task = SimpleNamespace(param=param, log=log, config=SimpleNamespace(factory=SympyGF),
                           prog_info=SimpleNamespace(program=parse_program("x: nat;")),
                           strategy=SimpleNamespace(requires_unconditioned=unconditioned,
                                                    texts=SimpleNamespace(title="Stand-in")),
                           error_prob=SimpleNamespace(is_literally_zero=lambda: not violated))
    task.require_unconditioned = lambda: LoopTask.require_unconditioned(task)
    return task


def test_user_input_yields_the_parameter_lazily_and_on_every_pass():
    task = _task({"subinvariant": "2 * x/4"})
    generator = UserInput(task, None, param="subinvariant", kind=CandidateKind.FINITE_SUBINVARIANT)
    assert task.log == []  # lazy: the parameter is read when the rule iterates
    # parsed by the generator; the text stays as the user wrote it
    expected = Candidate(CandidateKind.FINITE_SUBINVARIANT, SympyGF.parse("x/2", "x"), "2 * x/4", "UserInput")
    assert only(generator) == expected
    # an iterable, not an iterator: a second pass is not silently empty
    assert list(generator) == [expected]
    assert task.log == ["param subinvariant", "param subinvariant"]


def test_user_program_yields_the_parsed_program_with_its_text():
    source = "x: nat;\nx = 1;"
    candidate = only(UserProgram(_task({"invariant": source}), None, param="invariant"))
    assert (candidate.kind, candidate.text) == (CandidateKind.SECOND_ORDER_SUPERINVARIANT, source)
    assert candidate.value.instructions == parse_program(source).instructions
    with pytest.raises(ValueError, match="The invariant is not a valid .ppy program"):
        only(UserProgram(_task({"invariant": "x := 1;"}), None, param="invariant"))


def _strategy(**fields):
    texts = StrategyTexts(title="Stand-in", description="")
    return LoopStrategy(name="stand_in", texts=texts, soundness="lower", **fields)


def test_a_strategy_runs_stop_during_generator_rule_and_outcome_in_this_order():
    task = _task({"n": 3, "candidate": "x / 2"})

    def stop(t):
        t.log.append("stop")
        return t.param("n")

    def during(t, n):
        t.log.append(f"during {n}")
        return "shown"

    def generator(t, n):
        t.log.append(f"generator {n}")
        return UserInput(t, n, param="candidate", kind=CandidateKind.FINITE_SUBINVARIANT)

    def rule(t, candidates, n, shown):
        t.log.append(f"rule {n} {shown}")
        return [c.text for c in candidates]

    def outcome(t, values):
        t.log.append(f"outcome {values}")
        return "outcome"

    strategy = _strategy(generator=generator, rule=rule, stop=stop, during=during, outcome=outcome)
    assert strategy.run(task) == "outcome"
    assert task.log == ["stop", "param n", "during 3", "generator 3", "rule 3 shown", "param candidate",
                        "outcome ['x / 2']"]


def test_a_strategy_refuses_violation_mass_before_it_asks_for_parameters():
    task = _task({"n": 3}, unconditioned=True, violated=True)
    strategy = _strategy(rule=lambda *_: None, stop=lambda t: t.param("n"), requires_unconditioned=True)
    with pytest.raises(UnsupportedLoopError, match="Stand-in"):
        strategy.run(task)
    assert task.log == []


def test_the_rational_function_fit_proposes_a_fit_or_nothing():
    table = {(0, k): f"1/{2 ** (k + 1)}" for k in range(10)}
    table.update({(1, k): f"1/{2 ** k}" for k in range(10)})
    fit = exploration.RationalFunctionFit([table], ["x", "c"], [], SympyGF)
    proposed = list(fit)
    assert [(c.kind, c.generator) for c in proposed] == [(CandidateKind.SUPERINVARIANT, "RationalFunctionFit")]
    assert proposed[0].value.is_equal(SympyGF.parse(proposed[0].text, "x", "c")).proven  # parsed, with its text
    assert list(fit) == proposed  # re-iterable
    # a parametric table has no fit: the generator proposes nothing
    assert not list(exploration.RationalFunctionFit([{(0,): "p", (1,): "p^2"}], ["x"], [], SympyGF))


def test_the_enumeration_under_another_rule(monkeypatch):
    """A strategy is its parts: the enumeration with a recording rule around the pair on a fixed point gives the
    result of ``rational-function-enumeration``, and the candidates carry their generator and the scope of their
    proof."""
    seen = []

    def recording(task, candidates, choose, shown):
        proposed = list(candidates)
        seen.extend(proposed)
        return exact._chosen_fixed_point(task, proposed, choose, shown)  # pylint: disable=protected-access

    strategy = registry.get_loop_strategy("rational-function-enumeration")
    monkeypatch.setitem(registry._REGISTRY, "rational-function-enumeration",  # pylint: disable=protected-access
                        dataclasses.replace(strategy, rule=recording))
    result = analyse(GEOMETRIC, {"*": "rational-function-enumeration"})
    assert result["bounds"]["kind"] == "exact"
    assert seen and all(c.kind == CandidateKind.SUPERINVARIANT and c.generator == "RationalFunctionEnumeration"
                        for c in seen)
    assert seen[0].nonnegative is True


REPORTING = ["loops/ai.py", "loops/invariants/exact/invariant_synthesis.py",
             "loops/invariants/exact/invariant_verification.py", "loops/invariants/exact/strategies.py",
             "loops/invariants/program_equivalence.py", "loops/invariants/bounds/subinvariant.py"]


@pytest.mark.parametrize("module", REPORTING)
def test_the_strategies_do_not_print(module):
    """They report through the session (``AnalysisContext.report``), which decides where the text goes."""
    tree = ast.parse((Path(exploration.__file__).parent.parent / module).read_text(encoding="utf-8"))
    prints = [node.lineno for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print"]
    assert prints == []


def test_a_strategy_reports_through_the_session(monkeypatch):
    reported = []
    monkeypatch.setattr(AnalysisSession, "report", lambda self, text="", *, end="\n": reported.append(text))
    invariant = """x: nat;
c: nat;
x = 0;
"""
    result = analyse(GEOMETRIC, {"*": {"strategy": "check-program-equivalence", "params": {"invariant": invariant}}})
    assert result["error"]["details"]["verdict"] == "refuted"
    assert any("Verifying invariant" in text for text in reported)
