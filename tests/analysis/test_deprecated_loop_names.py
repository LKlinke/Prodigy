"""
The loop names of v0.7.0, part I (#572, ``docs/source/design-measure.md`` §6.2, §6.3, §7.3): every old module and
every old name of the rules and operators gives the same object with a ``DeprecationWarning`` until v0.8.0; the
helpers that the outcome type replaced raise an :class:`ImportError` that names the replacement; and the dissolved
``exact_fixed_point`` is a wrapper that applies the pair and warns.

A module warning is given once per process, so those cases run in a fresh interpreter.
"""
import importlib
import subprocess
import sys

import pytest

from prodigy.analysis.loops.invariants.exact import invariant_verification
from tests.distribution.engines import Engine
from prodigy.analysis.loops.rules import (common, lower_bound_by_finite_subinvariant as lower, lower_bound_by_iteration
                                          as iteration, operators, upper_bound_by_superinvariant as upper)
from prodigy.analysis.loops.rules.common import RuleOutcome
from prodigy.language import operations

RENAMED = [
    (iteration, "VisitingTimes", "OccupationTimes"),
    (iteration, "KleeneState", "IterationState"),
    (iteration, "kleene", "iterate_to_lower_bound"),
    (upper, "park", "upper_bound_by_superinvariant"),
    (upper, "park_program", "upper_bound_by_second_order_superinvariant"),
    (lower, "lower_induction", "lower_bound_by_finite_subinvariant"),
    (lower, "NONNEG", "NON_NEGATIVE"),
    (common, "KLEENE", "LOWER_BOUND_BY_ITERATION"),
    (common, "LOWER_INDUCTION", "LOWER_BOUND_BY_FINITE_SUBINVARIANT"),
    (common, "PARK", "UPPER_BOUND_BY_SUPERINVARIANT"),
    (operators, "evt_operator", "occupation_time_step"),
    (operators, "loop_step", "step_where_guard_holds"),
    (operations, "cav_phi", "second_order_step"),
]

REMOVED = [
    (common, "RuleResult", "RuleOutcome"),
    (common, "Evidence", "RuleOutcome"),
    (common, "Obligation", "RuleOutcome"),
    (common, "body_allows", "body_premise"),
    (common, "EXACT_FIXED_POINT", "upper_bound_by_superinvariant"),
    (common, "nonneg", "non_negative"),
    (iteration, "kleene_guarantee", "lower_bound_by_iteration"),
    (upper, "upper_bound", "RuleOutcome.if_proven"),
    (invariant_verification, "is_evt_fixed_point", "is_occupation_time_fixed_point"),
]


@pytest.mark.parametrize("module, old, new", RENAMED)
def test_old_names_warn_and_are_the_new_objects(module, old, new):
    with pytest.warns(DeprecationWarning, match=f"{old} was renamed to {new}.*removed in v0.8.0"):
        assert getattr(module, old) is getattr(module, new)


@pytest.mark.parametrize("module, old, replacement", REMOVED)
def test_removed_helpers_name_their_replacement(module, old, replacement):
    with pytest.raises(ImportError, match=f"{old} was removed in v0.7.0.*{replacement}"):
        getattr(module, old)


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-W", "error::DeprecationWarning:__main__", "-c", code],
                          capture_output=True, text=True, timeout=60, check=False)


@pytest.mark.parametrize("old, new", [
    ("kleene", "lower_bound_by_iteration"),
    ("park", "upper_bound_by_superinvariant"),
    ("lower_induction", "lower_bound_by_finite_subinvariant"),
])
def test_old_rule_modules_are_the_new_ones(old, new):
    package = "prodigy.analysis.loops.rules"
    code = ("import warnings, importlib\n"
            "with warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always', DeprecationWarning)\n"
            f"    old = importlib.import_module('{package}.{old}')\n"
            f"assert old is importlib.import_module('{package}.{new}')\n"
            f"assert any('{package}.{old} was renamed to {package}.{new}' in str(w.message) for w in caught), caught\n")
    result = _run(code)
    assert result.returncode == 0, result.stderr


def test_old_names_through_the_old_module_paths():
    """As old code imports them: the module path and the name are both old."""
    code = ("import warnings\n"
            "warnings.simplefilter('ignore', DeprecationWarning)\n"
            "from prodigy.analysis.loops.rules.kleene import kleene, VisitingTimes, Iteration\n"
            "from prodigy.analysis.loops.rules.park import park, park_program\n"
            "from prodigy.analysis.loops.rules.lower_induction import lower_induction, SUBINVARIANCE\n"
            "from prodigy.analysis.loops.rules import lower_bound_by_iteration as i, upper_bound_by_superinvariant as u\n"
            "assert kleene is i.iterate_to_lower_bound and VisitingTimes is i.OccupationTimes\n"
            "assert park is u.upper_bound_by_superinvariant\n")
    result = _run(code)
    assert result.returncode == 0, result.stderr


def test_the_exact_fixed_point_module_warns_and_wraps_the_pair():
    code = ("import warnings\n"
            "with warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always', DeprecationWarning)\n"
            "    from prodigy.analysis.loops.rules.exact_fixed_point import EQUAL, FixedPoint, exact_fixed_point\n"
            "assert any('exact_fixed_point was dissolved' in str(w.message) for w in caught), caught\n"
            "from prodigy.analysis.loops.rules.common import FIXED_POINT\n"
            "assert EQUAL is FIXED_POINT\n")
    result = _run(code)
    assert result.returncode == 0, result.stderr


def test_the_exact_fixed_point_wrapper_gives_the_pair(recwarn):
    # pylint: disable=import-outside-toplevel
    from tests.analysis.test_loop_rules import Geometric
    from prodigy.analysis.loops.invariants.exact.fixed_point import bounds_of_fixed_point
    from prodigy.analysis.loops.rules.operators import exit_part
    from prodigy.distribution.values import Proven
    exact_fixed_point = importlib.import_module("prodigy.analysis.loops.rules.exact_fixed_point")
    loop = Geometric(Engine.SYMPY, "1/3", 2)
    invariant = loop.invariant()
    result = exit_part(invariant, loop.loop.cond)
    candidate = exact_fixed_point.FixedPoint(invariant, result, Proven("equal"), "exact")
    with pytest.warns(DeprecationWarning, match="exact_fixed_point is deprecated"):
        outcome = exact_fixed_point.exact_fixed_point(loop.frame, loop.loop, candidate)
    pair = bounds_of_fixed_point(loop.frame, loop.loop, invariant, result, Proven("equal"), "exact")
    assert isinstance(outcome, RuleOutcome) and outcome.guarantee == pair.guarantee
    assert outcome.values["messages"] == [pair.message]
    del recwarn


def test_the_transformer_wrapper_warns_and_is_the_second_order_step():
    # pylint: disable=import-outside-toplevel
    from tests.analysis.test_loop_rules import _invariant, _second_order_frame
    frame, loop = _second_order_frame(Engine.SYMPY)
    invariant = _invariant("1/2")
    with pytest.warns(DeprecationWarning, match="transformer is deprecated"):
        old = operators.transformer(frame.program, loop, invariant)
    assert str(old) == str(operations.second_order_step(operators.loop_program(frame.program, loop), invariant))
