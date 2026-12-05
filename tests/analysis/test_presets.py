"""The loop strategies as presets over candidate source × proof rule × stopping policy × presentation (#552), and
the parts of the analysis that report through the session instead of printing (#512)."""
import ast
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
from prodigy.language import parse_program

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loops.common import UnsupportedLoopError
from prodigy.analysis.loop_strategies import loop_strategies
from prodigy.analysis.loops import exploration, registry
from prodigy.analysis.loops.invariants.exact import strategies as exact
from prodigy.analysis.loops.presets import (EXTRAPOLATION, INVARIANT, PROGRAM, TEMPLATES, USER, Candidate, Preset,
                                            Presentation, one, only, user)
from prodigy.analysis.session import AnalysisSession
from tests.programs import GEOMETRIC_LOOP, with_queries

GEOMETRIC = with_queries(GEOMETRIC_LOOP, "Pr[c == 0]")

PRESETS = {"unroll", "mass_threshold", "evt_iterate", "invariant", "evt_invariant", "evt_synthesis",
           "evt_subinvariant", "ai_invariant"}


def analyse(source, decisions):
    session = AnalysisSession(parse_program(source), source=source, config=ForwardAnalysisConfig(), decisions=decisions,
                              capture_output=True)
    return session.run().to_json()


def test_the_ten_strategies_keep_their_names_and_the_presets_run_them():
    strategies = {strategy.name: strategy for strategy in loop_strategies()}
    assert PRESETS | {"auto", "evt_sandwich"} <= set(strategies)
    for name in PRESETS:
        assert isinstance(getattr(strategies[name].run, "__self__", None), Preset), name


def _task(params, unconditioned=False, violated=False):
    """A stand-in for a loop task: what a preset and the source ``user`` read of it."""
    log = []

    def param(name):
        log.append(f"param {name}")
        return params[name]

    return SimpleNamespace(param=param, log=log,
                           strategy=SimpleNamespace(requires_unconditioned=unconditioned,
                                                    texts=SimpleNamespace(title="Stand-in")),
                           error_prob=SimpleNamespace(is_literally_zero=lambda: not violated))


def test_the_source_user_proposes_the_parameter_once_and_lazily():
    task = _task({"invariant": "x := 1;"})
    candidates = user("invariant", PROGRAM)(task, None)
    assert task.log == []  # lazy: the parameter is read when the rule asks for the candidate
    assert only(candidates) == Candidate(PROGRAM, "x := 1;", USER)
    assert task.log == ["param invariant"] and next(candidates, None) is None


def test_a_preset_runs_stop_shown_source_rule_and_outcome_in_this_order():
    task = _task({"n": 3, "candidate": "c"})

    def stop(t):
        t.log.append("stop")
        return t.param("n")

    def during(t, n):
        t.log.append(f"during {n}")
        return "shown"

    def rule(t, candidates, n, shown):
        t.log.append(f"rule {n} {shown}")
        return [c.value for c in candidates]

    def outcome(t, values):
        t.log.append(f"outcome {values}")
        return "outcome"

    preset = Preset(source=user("candidate", INVARIANT), rule=rule, stop=stop, present=Presentation(outcome, during))
    assert preset.run(task) == "outcome"
    assert task.log == ["stop", "param n", "during 3", "rule 3 shown", "param candidate", "outcome ['c']"]


def test_a_preset_refuses_violation_mass_before_it_asks_for_parameters():
    task = _task({"n": 3}, unconditioned=True, violated=True)
    preset = Preset(source=None, rule=lambda *_: None, stop=lambda t: t.param("n"), present=Presentation(one))
    with pytest.raises(UnsupportedLoopError, match="Stand-in"):
        preset.run(task)
    assert task.log == []


def test_the_extrapolation_proposes_a_rational_fit_or_nothing():
    table = {(0, k): f"1/{2 ** (k + 1)}" for k in range(10)}
    table.update({(1, k): f"1/{2 ** k}" for k in range(10)})
    proposed = list(exploration.extrapolation([table], ["x", "c"], []))
    assert [(c.kind, c.origin) for c in proposed] == [(INVARIANT, EXTRAPOLATION)]
    # a parametric table has no fit: the source proposes nothing
    assert not list(exploration.extrapolation([{(0,): "p", (1,): "p^2"}], ["x"], []))


def test_the_templates_source_under_another_rule(monkeypatch):
    """A preset is its parts: the template source with a recording rule around the pair on a fixed point gives the
    result of ``evt_synthesis``, and the candidates carry their origin and the scope of their proof."""
    seen = []

    def recording(task, candidates, choose, shown):
        proposed = list(candidates)
        seen.extend(proposed)
        return exact._chosen_fixed_point(task, iter(proposed), choose, shown)  # pylint: disable=protected-access

    synthesis = exact.EVT_SYNTHESIS
    swapped = dataclasses.replace(synthesis, rule=recording)
    strategy = registry.get_loop_strategy("evt_synthesis")
    monkeypatch.setitem(registry._REGISTRY, "evt_synthesis",  # pylint: disable=protected-access
                        dataclasses.replace(strategy, run=swapped.run))
    result = analyse(GEOMETRIC, {"*": "evt_synthesis"})
    assert result["bounds"]["kind"] == "exact"
    assert seen and all(c.kind == INVARIANT and c.origin == TEMPLATES and c.scope_kind is not None for c in seen)
    assert seen[0].nonnegative is True


REPORTING = ["loops/ai.py", "loops/invariants/exact/invariant_synthesis.py",
             "loops/invariants/exact/invariant_verification.py", "loops/invariants/exact/strategies.py",
             "loops/invariants/park.py", "loops/invariants/bounds/subinvariant.py"]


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
    result = analyse(GEOMETRIC, {"*": {"strategy": "invariant", "params": {"invariant": invariant}}})
    assert result["error"]["details"]["verdict"] == "refuted"
    assert any("Verifying invariant" in text for text in reported)
