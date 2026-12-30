"""The loop strategies by what the user wants, the strategy ``auto`` and the exploration of
``explore-occupation-times`` (#324)."""
import dataclasses
from fractions import Fraction

import pytest
import sympy
from click.testing import CliRunner
from prodigy.language import parse_program

from prodigy.analysis.loops import exploration as occupation_exploration
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import ProgramState
from prodigy.analysis.loop_strategies import (STRATEGY_GROUPS, Bound, Delivers, LoopStrategy, StrategyTexts,
                                             exploration_modes, get_loop_strategy, loop_strategies, strategies_for,
                                             strategy_groups)
from prodigy.analysis.loops.rules.common import NON_NEGATIVE
from prodigy.analysis.session import AnalysisSession
from prodigy.cli import cli
from prodigy.distribution.values import Undecided
from tests.programs import BIASED_WALK, GEOMETRIC_LOOP, with_queries

GEOMETRIC = with_queries(GEOMETRIC_LOOP, "Pr[c == 0]")

OBSERVED = """x: nat;
c: nat;
y: nat;
x = 1;
{
    y = 1;
} [1/2] {
    y = 0;
}
observe(y == 0);
while (x == 1) {
    {
        x = 0;
    } [1/2] {
        c = c + 1;
    }
}
query Pr[c == 0];
"""

# terminates with probability 1/2 only: the synthesised invariant has infinite mass (upper bound)


def analyse(source, decisions):
    session = AnalysisSession(parse_program(source), source=source, config=ForwardAnalysisConfig(), decisions=decisions,
                              capture_output=True)
    return session.run().to_json()


def test_every_builtin_strategy_has_a_group_summary_and_outcome():
    groups = {key for key, _, _ in STRATEGY_GROUPS}
    by_group = {key: [s.name for s in members] for key, _, _, members in strategy_groups()}
    assert by_group == {
        "upper_bound": ["check-program-equivalence", "check-occupation-invariant", "rational-function-enumeration",
                        "ask-language-model-for-superinvariant"],
        "lower_bound": ["iterate", "check-finite-occupation-subinvariant", "ask-language-model-for-subinvariant"],
        "two_sided_bound": ["linear-program-search"],
    }
    # auto has no group, and the exploration mode is listed apart (design-measure.md §6.5)
    assert get_loop_strategy("auto").group is None
    assert [s.name for s in exploration_modes()] == ["explore-occupation-times"]
    for strategy in loop_strategies():
        assert strategy.group in groups or strategy.group is None or strategy.is_exploration, strategy.name
        assert strategy.texts.summary and strategy.texts.outcome, strategy.name
        assert "you provide" in strategy.texts.summary, strategy.name
        assert strategy.to_json()["menu_text"] == f"{strategy.texts.title}: {strategy.texts.summary}"
        assert strategy.to_json()["group"] == strategy.group


def test_loop_strategies_command_lists_the_groups():
    output = CliRunner().invoke(cli, ["strategies"]).output
    positions = [output.index(f"{title}: ") for _, title, _, _ in strategy_groups()]
    assert positions == sorted(positions)
    assert get_loop_strategy("explore-occupation-times").texts.summary in output


def test_auto_is_exact_when_the_synthesis_succeeds():
    result = analyse(GEOMETRIC, {"*": "auto"})
    loop = result["loops"][0]
    assert result["bounds"]["kind"] == "exact" and loop["strategy"] == "auto"
    assert loop["certificates"][0]["automatic"] == {"chosen": "rational-function-enumeration"}
    assert Fraction(result["queries"][0]["value"]) == Fraction(1, 2)


@pytest.mark.parametrize("source", [OBSERVED, BIASED_WALK])
def test_auto_falls_back_to_unrolling(source):
    """After an observe the synthesis cannot run; for the biased walk it only finds an upper bound. Both
    times auto unrolls, which gives a sound lower bound."""
    result = analyse(source, {"*": "auto:iterations=6"})
    loop = result["loops"][0]
    cert = loop["certificates"][0]
    assert cert["type"] == "iterate" and cert["automatic"]["chosen"] == "iterate" and cert["automatic"]["synthesis"]
    assert result["bounds"]["kind"] == "lower" and loop["kind"] == "lower"
    assert loop["messages"][0].startswith("Automatic: unrolled 6 iterations")


def test_sample_points():
    assert occupation_exploration.sample_points(0) == []
    assert occupation_exploration.sample_points(5) == [1, 2, 3, 4, 5]
    points = occupation_exploration.sample_points(100)
    assert len(points) == occupation_exploration.MAX_SAMPLES and points[0] == 1 and points[-1] == 100


def test_rational_guess_and_extrapolation():
    x, c = sympy.symbols("x c")
    table = {(0, k): f"1/{2 ** (k + 1)}" for k in range(10)}
    table.update({(1, k): f"1/{2 ** k}" for k in range(10)})
    guess = occupation_exploration.rational_guess(table, ["x", "c"])
    assert sympy.simplify(guess - (x + 1 / sympy.Integer(2)) / (1 - c / 2)) == 0
    # coefficients that converge geometrically in N are extrapolated exactly (Aitken)
    limits = occupation_exploration.extrapolate([{(0,): "7/4"}, {(0,): "15/8"}, {(0,): "31/16"}])
    assert limits == {(0,): 2}
    # parameters: no guess
    assert occupation_exploration.rational_guess({(0,): "p", (1,): "p^2"}, ["x"]) is None


def test_evt_iterate_shows_an_exploration_with_a_checkable_candidate():
    result = analyse(GEOMETRIC, {"*": "explore-occupation-times:iterations=12"})
    loop = result["loops"][0]
    cert = loop["certificates"][0]
    exploration = cert["exploration"]
    # still a sound lower bound: the terminating part of H_N
    assert result["bounds"]["kind"] == "lower" and loop["kind"] == "lower"
    assert any("not the output distribution" in m for m in loop["messages"])
    assert [i["n"] for i in exploration["iterates"]] == list(range(1, 13))
    assert exploration["variables"] == ["x", "c"]
    first = exploration["states"][0]
    assert first["state"] == {"x": 0, "c": 0} and len(first["values"]) == 12 and first["floats"][-1] == 0.5
    candidate = exploration["guess"]["candidate"]
    # the guess is only a proposal; Check occupation invariant proves this one exact
    checked = analyse(GEOMETRIC, {"*": {"strategy": "check-occupation-invariant", "params": {"invariant": candidate}}})
    assert checked["status"] == "ok" and checked["bounds"]["kind"] == "exact"


def test_the_enumeration_lists_certified_candidates_first(monkeypatch):
    """The default candidate 0 is a certified one, also if the search returns an uncertified one first (#337)."""
    from prodigy.analysis.loops.invariants.exact import invariant_synthesis  # pylint: disable=import-outside-toplevel
    real = invariant_synthesis._search  # pylint: disable=protected-access

    def uncertified_first(*args, **kwargs):
        [(invariant, bounds)] = real(*args, **kwargs)
        verdicts = {**bounds.upper.verdicts, NON_NEGATIVE: Undecided("not decided")}
        undecided = dataclasses.replace(bounds, upper=dataclasses.replace(bounds.upper, verdicts=verdicts))
        return [(invariant, undecided), (invariant, bounds)]

    monkeypatch.setattr(invariant_synthesis, "_search", uncertified_first)
    result = analyse(GEOMETRIC, {"*": "rational-function-enumeration"})
    candidates = result["loops"][0]["certificates"][0]["candidates"]
    assert [c["nonnegative"] for c in candidates] == [True, None]
    assert result["loops"][0]["certificates"][0]["chosen"] == 0
    assert result["bounds"]["kind"] == "exact"


def test_auto_keeps_the_upper_bound_of_an_infinite_mass_invariant(monkeypatch):
    """#336: iterating gives the lower bound, the invariant (an upper bound by upper_bound_by_superinvariant)
    tightens the queries right after the loop; the loop stays a lower bound, only the intervals shrink."""
    from prodigy.analysis.loops import auto  # pylint: disable=import-outside-toplevel
    real = auto.get_loop_strategy

    def fake(name):
        strategy = real(name)
        if name != "rational-function-enumeration":
            return strategy

        def outcome(task, fixed):  # the enumeration finds an invariant whose upper bound has mass 1/2 (the truth)
            found = strategy.outcome(task, fixed)
            assert found.guarantee.kind == "upper"
            found.state = ProgramState(task.config.factory.parse("1/2", "x"), found.state.error)
            return found

        return dataclasses.replace(strategy, outcome=outcome)

    monkeypatch.setattr(auto, "get_loop_strategy", fake)
    result = analyse(BIASED_WALK, {"*": "auto:iterations=6"})
    query = result["queries"][0]
    assert result["bounds"]["kind"] == "lower" and query["bound"] == "lower"
    assert Fraction(query["lower"]) == Fraction(107, 243) and Fraction(query["upper"]) == Fraction(1, 2)
    assert any("upper bound of the synthesised invariant" in m for m in result["loops"][0]["messages"])


def test_auto_without_upper_bound_keeps_the_mass_based_interval():
    """The upper bound of the invariant is only an addition: for a query it cannot bound, nothing changes."""
    source = BIASED_WALK.replace("query Pr[x == 0];", "query Ex[x];")
    query = analyse(source, {"*": "auto:iterations=6"})["queries"][0]
    assert query["upper"] is None or Fraction(query["upper"]) >= Fraction(query["lower"])


def _auto_with_failing_synthesis(monkeypatch, error):
    from prodigy.analysis.loops import auto  # pylint: disable=import-outside-toplevel

    real = auto.get_loop_strategy

    def failing(*_):
        raise error

    def patched(name):
        strategy = real(name)
        return dataclasses.replace(strategy, rule=failing) if name == "rational-function-enumeration" else strategy

    monkeypatch.setattr(auto, "get_loop_strategy", patched)
    result = analyse(GEOMETRIC, {"*": "auto"})
    return result["loops"][0] if "loops" in result else result


def test_auto_names_an_unexpected_synthesis_error_and_logs_it(monkeypatch, caplog):
    """#318: a bug inside the synthesis is not "no invariant found": it is logged with its traceback and
    named; the fallback (unrolling) is still only as exact as its own check, so nothing is proven."""
    loop = _auto_with_failing_synthesis(monkeypatch, RuntimeError("boom"))
    assert "unexpected error RuntimeError: boom" in str(loop)
    assert any(record.levelname == "ERROR" and record.exc_info and "boom" in str(record.exc_info[1]) for record in caplog.records)
    assert "iterate" in str(loop)  # the fallback ran, with its own guarantee


def test_auto_treats_expected_synthesis_errors_as_no_invariant(monkeypatch, caplog):
    loop = _auto_with_failing_synthesis(monkeypatch, NotImplementedError("not here"))
    assert "not here" in str(loop) and "unexpected" not in str(loop)
    assert not [record for record in caplog.records if record.levelname == "ERROR"]


# ---- the guarantees each strategy declares (T13) ------------------------------------------

def test_every_built_in_strategy_declares_what_it_delivers():
    for strategy in loop_strategies():
        assert strategy.delivers, strategy.name
        assert all(given.bound in (Bound.EXACT, Bound.LOWER, Bound.UPPER) for given in strategy.delivers)
        # the nominal soundness is one of the declared guarantees
        assert strategy.soundness in {given.bound for given in strategy.delivers}, strategy.name


def test_strategies_for_a_goal_in_menu_order():
    names = [strategy.name for strategy in loop_strategies()]
    for goal in (Bound.EXACT, Bound.LOWER, Bound.UPPER):
        found = [strategy.name for strategy in strategies_for(goal)]
        assert found == [name for name in names if name in found]
    assert {"iterate", "check-finite-occupation-subinvariant", "linear-program-search", "auto"} <= \
        {s.name for s in strategies_for(Bound.LOWER)}
    assert {"check-program-equivalence", "check-occupation-invariant", "linear-program-search"} <= \
        {s.name for s in strategies_for(Bound.UPPER)}
    # exact only under almost-sure termination
    assert "check-program-equivalence" not in {s.name for s in strategies_for(Bound.EXACT)}
    # the exploration mode is no strategy for any goal
    assert all("explore-occupation-times" not in {s.name for s in strategies_for(goal)}
               for goal in (Bound.EXACT, Bound.LOWER, Bound.UPPER))


def test_a_strategy_without_declaration_delivers_its_soundness():
    strategy = LoopStrategy(name="extension", texts=StrategyTexts(title="Extension", description=""),
                            soundness=Bound.LOWER, rule=lambda *_: None)
    assert strategy.guarantees == (Delivers(Bound.LOWER),)


def test_the_old_form_with_run_is_removed():
    """``LoopStrategy(run=…)`` was removed in v0.7.0 without a deprecation path (#572): a strategy is a generator,
    a rule, a stopping policy and a presentation."""
    with pytest.raises(TypeError, match="run"):
        LoopStrategy(name="extension", texts=StrategyTexts(title="Extension", description=""),  # type: ignore[call-arg]
                     soundness=Bound.LOWER, run=lambda task: None)
