"""
The exact fixed point was dissolved into the pair ``upper_bound_by_superinvariant`` and
``lower_bound_by_finite_subinvariant`` on the same candidate (#572, ``docs/source/design-measure.md`` §6.2, §7.3).
The pair must give the guarantee and the message of the former rule ``exact_fixed_point`` in every row of its table:
the equation proven, refuted or undecided; the body analysed exactly, over- or under-approximated (or without a
guarantee); the sign proven, refuted or undecided; the mass finite, infinite or undecided; with or without a reason
for the series identity; and, for a formal loop body, the exit part converging at 1 or not (#393).

:func:`_former_rule` is the decision of v0.6 (``rules/exact_fixed_point._guarantee`` and the check of #393), with
its messages under the rename map of #572; the test compares the pair with it row by row.
"""
import itertools
from typing import Optional, Tuple

import pytest

from prodigy.analysis.loops.api import Bound
from prodigy.analysis.loops.invariants.exact import fixed_point
from prodigy.analysis.loops.rules.common import SharedPremises
from prodigy.analysis.loops.rules.operators import OccupationStep
from prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant import lower_bound_of_fixed_point
from prodigy.analysis.loops.rules.upper_bound_by_superinvariant import upper_bound_of_fixed_point
from prodigy.distribution.gf.sympy.engine import SympyGF
from prodigy.distribution.values import NegativeCoefficient, Proven, Refuted, Undecided
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.measures import measure

FORMAL = "formal loop body"
INVARIANT = SympyGF("(x + 1/2)/(1 - c/2)", "x", "c")
GUARD = parse_ppy_expr("x == 1")
RESULT = str(INVARIANT.outside(GUARD))


def _former_rule(equation: Optional[bool], scope: str, positive: Optional[bool], finite: Optional[bool],
                 series: Optional[str], converges: bool) -> Tuple[str, str]:
    """The guarantee and the message of ``exact_fixed_point`` before v0.7.0."""
    if equation is not True:
        return Bound.UNKNOWN, "The fixed-point equation is not proven: why; no guarantee."
    if scope not in (Bound.EXACT, Bound.UPPER):
        return Bound.UNKNOWN, fixed_point.UNDER_APPROXIMATED
    if positive is not True:
        return Bound.UNKNOWN, fixed_point.NEGATIVE if positive is False else fixed_point.SIGN_UNDECIDED
    if series is None and finite is not True:
        return Bound.UNKNOWN, fixed_point.NO_SERIES_IDENTITY
    if scope != Bound.EXACT:
        kind, message = Bound.UPPER, fixed_point.OVER_APPROXIMATED
    else:
        kind = Bound.EXACT if finite is True else Bound.UPPER
        message = fixed_point.BY_MASS[finite]
    if kind == Bound.UPPER and series == FORMAL and not converges:
        return Bound.UNKNOWN, (f"I = G + ⟦body⟧(⟨I⟩_B) holds for the power series of I (formal loop body), but the "
                               f"series of the terminating part {RESULT} is not proven to converge at 1, where "
                               "queries and the rest of the program evaluate it; its closed form need not be the sum "
                               "of the series there. No guarantee.")
    return kind, message


def _verdict(value: Optional[bool]):
    if value is True:
        return Proven("why")
    if value is False:
        return Refuted("why", NegativeCoefficient("I", {"x": 0}, "-1"))
    return Undecided("why")


def _rules(equation, scope, positive, finite, series):
    """The outcomes of the two rules: on the measure if the sign is ``positive``, else without one."""
    if not positive:
        return fixed_point.without_a_measure(_verdict(positive), _verdict(equation), scope)
    invariant = measure(INVARIANT)
    premises = SharedPremises(invariant, OccupationStep(invariant, invariant.zero(), scope), _verdict(finite), None,
                              series)
    return (upper_bound_of_fixed_point(_verdict(equation), premises, GUARD),
            lower_bound_of_fixed_point(_verdict(equation), premises, GUARD))


def _rows():
    for equation, scope, positive, finite, series, converges in itertools.product(
            (True, False, None), Bound.ALL, (True, False, None), (True, False, None),
            (None, "finite mass", "converges on the open unit polydisc", FORMAL), (True, False)):
        # what SharedPremises.decide can produce: the mass and the series only for a proven sign, finite mass is
        # the first reason for the series identity, and the convergence of the exit part matters only for FORMAL
        if positive is not True and (finite is not None or series is not None):
            continue
        if (finite is True) != (series == "finite mass"):
            continue
        if series != FORMAL and not converges:
            continue
        yield equation, scope, positive, finite, series, converges


@pytest.mark.parametrize("equation, scope, positive, finite, series, converges", list(_rows()))
def test_the_pair_gives_the_guarantee_of_the_former_rule(monkeypatch, equation, scope, positive, finite, series,
                                                         converges):
    monkeypatch.setattr("prodigy.analysis.loops.rules.upper_bound_by_superinvariant.exit_part_converges",
                        lambda *_: converges)
    upper, lower = _rules(equation, scope, positive, finite, series)
    guarantee, message = fixed_point.combine(upper, lower)
    assert (guarantee.kind, message) == _former_rule(equation, scope, positive, finite, series, converges)
    # equal bounds are exact: the lower rule concludes exactly where the pair does
    assert (lower.guarantee.kind == Bound.EXACT) == (guarantee.kind == Bound.EXACT)


def test_the_table_has_every_row():
    rows = list(_rows())
    assert len(rows) == len(set(rows)) and len(rows) == 3 * 4 * (2 + 1 * (1 + 1 + 1 + 2 + 2 + 2))
