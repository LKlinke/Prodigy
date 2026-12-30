"""
-----------------------------------------
Conditioning a bound on the observations
-----------------------------------------

The state of the analysis is a pair (U, ε_U) of a measure and the mass of the runs that violated an ``observe``.
Conditioning turns it into U/(1 − ε_U), with ε_U for its mass as well. Let (μ, ε) be the pair of the exact semantics.
The exact result is defined if ε < 1, and ``|μ| + ε ≤ 1``, because the input is a sub-probability distribution and no
statement creates mass. Which direction does the division keep?

* **Lower bound** (μ_N ⪯ μ, ε_N ≤ ε): always. ``1/(1 − t)`` increases on [0, 1) and ε_N ≤ ε < 1, so
  ``μ_N/(1 − ε_N) ⪯ μ/(1 − ε)``. The residual mass and the upper track have proofs of their own
  (:mod:`prodigy.analysis.result`, :mod:`prodigy.analysis.upper_track`).
* **Upper bound** (μ ⪯ U, ε ≤ ε_U): if ε_U < 1, again because ``1/(1 − t)`` increases on [0, 1). If ε_U ≥ 1, the
  divisor is zero or negative and the quotient bounds nothing, although both parts of the pair are correct bounds: a
  superinvariant may overestimate the mass that leaves the loop, and an ``observe`` after the loop then removes more
  than 1.

:func:`upper_bound_premise` decides the condition on an upper bound. Two criteria prove it:

* ε_U is a number below 1 (:func:`~prodigy.analysis.loops.rules.common.below_one`, the comparison of the premise
  ``VIOLATION`` of the loop rules);
* ``|U| + ε_U ≤ 1``. Then ``1 − ε_U ≥ |U|``, which is positive wherever U is not zero; and where U is zero, so is μ, and
  0 is bounded by every measure. This covers parameters: with an ``observe`` that fails with probability 1 − p, a bound
  that creates no mass has ``|U| + ε_U = p + (1 − p) = 1`` for all their values. The bound of a second-order
  superinvariant creates none, since the invariant is a program itself.

With parameters that remain in the masses, neither comparison is decided and there is no guarantee: ``3p/2`` is below 1
for some values of p only.

**Several loops and several observations.** The premise is about the pair at the moment of the division, however it
was computed. Statements are positive linear maps of pairs, so (μ, ε) ⪯ (U, ε_U) holds after any sequence of
``observe`` and loops with upper bounds, and the violation masses add up in ε_U. After a division the pair is
(U/(1 − ε_U), 0), again an upper bound of the exact pair (μ/(1 − ε), 0), so later queries and the end of the program
start from a correct pair. If the premise is not proven, everything after it has no guarantee.
"""
from __future__ import annotations

from typing import Optional

from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.rules.common import below_one, finite_mass
from prodigy.analysis.values import is_non_finite, total
from prodigy.distribution.measure import Measure
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import NotRepresentable
from prodigy.distribution.values import Proven, Undecided, Verdict
from prodigy.language import Expr, NatLitExpr
from prodigy.language.numeric import compare

NO_BOUND = "The upper bound cannot be conditioned on the observations"


class BoundTooCoarseError(VerificationError):
    """An approximated state cannot be conditioned: the violation mass computed for it leaves nothing to divide by. The
    program and its input are not at fault, the approximation is."""


def _mass(measure: Measure) -> Optional[Expr]:
    """The mass of a part of an upper bound, if it is known. With parameters no engine proves it finite; then it is the
    value of the closed form at 1. The rules give an upper bound only if that value is the sum of the weights (finite
    mass, or the premise that the exit part converges at 1), the statements after the loop keep this, and the violation
    mass and every query are computed from such values as well."""
    finite, mass = finite_mass(measure)
    if mass is None and measure.parameters and not finite.refuted:
        try:
            mass = measure.mass()
        except (ArithmeticError, NotImplementedError, ValueError):
            return None
    return None if mass is None or isinstance(mass, NotRepresentable) or is_non_finite(mass) else mass


def upper_bound_premise(bound: Measure, violation: Measure) -> Verdict[object]:
    """Whether ``bound``/(1 − ``violation``) is an upper bound of the conditioned state, for an upper bound of the pair
    (module docstring): proven, or undecided with the reason. Raises :class:`BoundTooCoarseError` if ``violation`` is
    proven to be at least 1: then the quotient is no measure."""
    if violation.is_literally_zero():
        return Proven("no run violates an observation")
    mass = _mass(violation)
    if mass is None:
        return Undecided("the violation mass is not proven finite")
    verdict = below_one(mass, "the bound of the violation mass")
    if verdict.proven:
        return verdict
    if compare(mass, NatLitExpr(1)) in (0, 1):
        raise BoundTooCoarseError(
            f"{NO_BOUND}: the runs that violate one are only bounded by the mass {print_result(mass).text}, which is "
            "not below 1. The bound of a loop is too coarse; the program and its input may be fine. A tighter "
            "invariant or another loop strategy (e.g. iterate, for a lower bound) can give a result.")
    rest = _mass(bound)
    whole = None if rest is None else total([rest, mass])
    if whole is not None and not isinstance(whole, NotRepresentable) and compare(whole, NatLitExpr(1)) in (-1, 0):
        return Proven(f"the bound and the violation mass together have the mass {print_result(whole).text}")
    return verdict
