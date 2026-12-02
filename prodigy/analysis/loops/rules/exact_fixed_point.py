"""
The rule ``exact_fixed_point`` (``docs/source/loop-rules.md`` §4): an exact result from a fixed point of Ψ.

**Theorem.** If I = Ψ_g(I), I ⪰ 0 and ``|I| < ∞``, then ⟨I⟩_¬G = ⟦while (G) { B }⟧(g): Park's lemma gives ⪯ (I is a
pre-fixed point), lower induction gives ⪰ (I is a post-fixed point of finite mass). Without finite mass only Park
remains, an upper bound, which needs the series identity (#276): the equation is decided on closed forms, the lemma
needs it for power series.

**Obligations.** ``equal(I, Ψ(I))``, which the caller decides with ``decide_equal`` (the check of a given candidate
and the synthesis both need Ψ(I) itself, to solve for parameters), then ``nonneg(I)``, ``finite_mass(I)`` and, without
finite mass, the series identity. With a formal loop body as the reason for the series identity, the terminating part
must also converge at 1, where queries evaluate it (#393).

**Guarantee.** Exact with an exactly analysed body and finite mass; an upper bound (Park,
:func:`~prodigy.analysis.loops.rules.park.upper_bound`'s conditions) with an over-approximated body or a mass that is
infinite or undecided; no guarantee otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.loops.rules.common import (EXACT_FIXED_POINT, PARK, Evidence, Obligation, RuleResult,
                                                 body_allows, exit_part_converges, finite_mass, nonneg,
                                                 series_identity)
from prodigy.distribution import Distribution

EQUAL = "equal(I, Ψ(I))"

_UNDER_APPROXIMATED = "Loops inside the body were under-approximated while checking the invariant; no guarantee."
_SIGN = {
    False: "The invariant has negative coefficients, so Park's lemma does not apply.",
    None: "Non-negativity of the invariant's coefficients could not be established; no guarantee.",
}
_NO_SERIES_IDENTITY = (
    "I = G + ⟦body⟧(⟨I⟩_B) holds for the closed form of I, but this does not prove it for the power series: the "
    "series of I diverges inside the unit polydisc (or this could not be decided), and the loop body evaluates I "
    "there, e.g. by marginalising a variable. I may be no fixed point of the program's semantics; no guarantee.")
_OVER_APPROXIMATED = ("Upper bound (Park's lemma): loops inside the body were over-approximated while checking the "
                      "invariant, so exactness cannot be certified.")
_BY_MASS: Dict[Optional[bool], Tuple[str, str]] = {
    True: (Bound.EXACT, "Exact: I is a non-negative fixed point of Ψ_G with finite mass. Park's lemma gives ⪯, the "
                        "finite-mass (lower induction) rule gives ⪰."),
    False: (Bound.UPPER, "Upper bound only: I has infinite mass and may be a spurious fixed point (Park's lemma gives "
                         "the result ⪯ ⟨I⟩_¬B)."),
    None: (Bound.UPPER, "Upper bound (Park's lemma); finiteness of the mass of I could not be decided, so exactness is "
                        "not certified."),
}


def _guarantee(scope_kind: str, positive: Optional[bool], finite: Optional[bool],
               series: Optional[str]) -> Tuple[str, str]:
    """The guarantee for a fixed point I of Ψ and its message.

    ``scope_kind`` says how the body was analysed while checking I: exactly, or with inner loops over-approximated
    (then Ψ' ⪰ Ψ, so I = Ψ'(I) ⪰ Ψ(I) and Park still applies, but the finite-mass rule for the other direction does
    not). ``series`` names the reason why the equation, checked on closed forms, also holds for the power series of
    I, or is None if there is none; finite mass is such a reason. Without one, Park's lemma does not apply."""
    if not body_allows(PARK, scope_kind):
        return Bound.UNKNOWN, _UNDER_APPROXIMATED
    if positive is not True:
        return Bound.UNKNOWN, _SIGN[positive]
    if series is None and finite is not True:
        return Bound.UNKNOWN, _NO_SERIES_IDENTITY
    if not body_allows(EXACT_FIXED_POINT, scope_kind):
        return Bound.UPPER, _OVER_APPROXIMATED
    return _BY_MASS[finite]


@dataclass(frozen=True)
class FixedPoint:
    """A candidate fixed point I of Ψ: ``invariant``, its terminating part ``result`` = ⟨I⟩_¬G, the obligation
    ``equal(I, Ψ(I))`` as the caller decided it, and the guarantee ``scope_kind`` with which the body was analysed
    while deciding it."""
    invariant: Distribution
    result: Distribution
    equality: Obligation
    scope_kind: str


def exact_fixed_point(frame: Frame, loop: WhileInstr, candidate: FixedPoint) -> RuleResult:
    """The rule for a candidate fixed point. The frame's configuration selects the positivity rule of the synthesis
    strategy for ``nonneg(I)``.

    ``evidence.data`` holds ``nonnegative``, ``finite_mass``, ``mass`` and ``series_identity``; ``evidence.messages``
    explains the guarantee."""
    invariant, result, equality = candidate.invariant, candidate.result, candidate.equality
    variables = [str(v) for v in frame.program.program.variables.keys()]
    config = frame.config
    evidence = Evidence()
    evidence.obligations.append(equality)
    positive = evidence.add("nonneg(I)", nonneg(config, variables, invariant))
    finite, mass = finite_mass(str(invariant), variables) if positive else (None, None)
    series = series_identity(invariant, variables, loop, finite) if positive else None
    evidence.add("finite_mass(I)", finite)
    evidence.add("series identity", series is not None, series or "no criterion applies")
    evidence.data.update(nonnegative=positive, finite_mass=finite, mass=mass, series_identity=series)
    if equality.verdict is not True:
        evidence.messages.append(f"The fixed-point equation is not proven: {equality.reason}; no guarantee.")
        return RuleResult(Guarantee(Bound.UNKNOWN), evidence)
    kind, message = _guarantee(candidate.scope_kind, positive, finite, series)
    if kind == Bound.UPPER and series == "formal loop body" and not exit_part_converges(result, variables):
        # (B) holds for a series of any radius: Park bounds the coefficients of ⟨I⟩_¬B, but queries and the rest of
        # the program evaluate it at 1, where its series may diverge (#393)
        kind = Bound.UNKNOWN
        message = ("I = G + ⟦body⟧(⟨I⟩_B) holds for the power series of I (formal loop body), but the series of the "
                   f"terminating part {result} is not proven to converge at 1, where queries and the rest of the "
                   "program evaluate it; its closed form need not be the sum of the series there. No guarantee.")
    evidence.messages.append(message)
    return RuleResult(Guarantee(kind), evidence)
