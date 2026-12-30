"""
A fixed point of the occupation-time step and its two rules (``docs/source/design-measure.md`` §6.2, §7.3): the
strategies ``check-occupation-invariant`` and ``rational-function-enumeration`` apply
``upper_bound_by_superinvariant`` and ``lower_bound_by_finite_subinvariant`` to the same candidate I and put both
bounds into their result.

**Why the pair gives an exact result.** A fixed point I = Ψ(I) is a superinvariant (Ψ(I) ⪯ I) and, with finite
mass, a finite subinvariant (I ⪯ Ψ(I)): if I ⪰ 0, the upper rule gives ⟦while⟧(g) ⪯ ⟨I⟩_¬G (with the series
identity, #276), and the lower rule gives ⟨I⟩_¬G ⪯ ⟦while⟧(g) with the residual
``|Ψ(I)| − |I|``, which is 0 by the equation. Equal bounds are exact. With an over-approximated
body, or a mass that is infinite or undecided, only the upper bound remains; with an under-approximated body there
is none (each rule's premise on the body).

**``observe`` in the body.** Then the loop adds violation mass, and the pair bounds it as well, by the violation mass
V(I) of the candidate: exactly if the result is exact, from above otherwise
(:meth:`~prodigy.analysis.loops.rules.common.SharedPremises.violation_premise`). The strategies put it into the state
after the loop, on which the output is conditioned.

**The measure first.** :func:`bounds_of_fixed_point` converts the candidate to a measure, which decides
``non_negative(I)``. Then the body runs once:

* on the measure, if there is one (:class:`~prodigy.analysis.loops.rules.common.SharedPremises`). The equation, the
  guarantee of the body and the violation mass are those of this run, and both rules read them. This run proves the
  equation or refutes it;
* else on the formula (:func:`~prodigy.analysis.loops.invariants.exact.candidate.step_of_candidate`). No rule applies
  then (:func:`without_a_measure`), but the equation of the formula may still refute the candidate, and it tells a
  fixed point whose sign is refuted from a function that is no fixed point.

The generators check their proposals with this function, too, and hand the outcome on with the candidate
(:attr:`~prodigy.analysis.loops.api.Candidate.bounds`), so that neither the sign nor the body is analysed twice.
:func:`combine` explains the combined guarantee in the order of the premises, the message the strategies show.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.loops.invariants.exact.candidate import CandidateStep, candidate_measure, step_of_candidate
from prodigy.analysis.loops.rules.common import (BODY, FINITE_MASS, FIXED_POINT, LOWER_BOUND_BY_FINITE_SUBINVARIANT,
                                                 NON_NEGATIVE, SERIES_IDENTITY, UPPER_BOUND_BY_SUPERINVARIANT,
                                                 VIOLATION, RuleOutcome, SharedPremises, body_premise,
                                                 refuted_for_the_step, three_valued)
from prodigy.analysis.loops.rules import lower_bound_by_finite_subinvariant as lower_rule
from prodigy.analysis.loops.rules import upper_bound_by_superinvariant as upper_rule
from prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant import lower_bound_of_fixed_point
from prodigy.analysis.loops.rules.upper_bound_by_superinvariant import (EXIT_PART_CONVERGES,
                                                                        upper_bound_of_fixed_point)
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import Measure, function_of
from prodigy.distribution.values import NegativeCoefficient, Refuted, Undecided, Verdict

UNDER_APPROXIMATED = "Loops inside the body were under-approximated while checking the invariant; no guarantee."
NEGATIVE = f"The invariant has negative coefficients, so {UPPER_BOUND_BY_SUPERINVARIANT} does not apply."
SIGN_UNDECIDED = "Non-negativity of the invariant's coefficients could not be established; no guarantee."
NO_SERIES_IDENTITY = (
    "I = G + ⟦body⟧(⟨I⟩_B) holds for the closed form of I, but this does not prove it for the power series: the "
    "series of I diverges inside the unit polydisc (or this could not be decided), and the loop body evaluates I "
    "there, e.g. by marginalising a variable. I may be no fixed point of the program's semantics; no guarantee.")
OVER_APPROXIMATED = (f"Upper bound ({UPPER_BOUND_BY_SUPERINVARIANT}): loops inside the body were over-approximated "
                     "while checking the invariant, so exactness cannot be certified.")
BY_MASS: Dict[Optional[bool], str] = {
    True: "Exact: I is a non-negative fixed point of occupation_time_step with finite mass. "
          f"{UPPER_BOUND_BY_SUPERINVARIANT} gives ⪯, {LOWER_BOUND_BY_FINITE_SUBINVARIANT} gives ⪰.",
    False: "Upper bound only: I has infinite mass and may be a spurious fixed point "
           f"({UPPER_BOUND_BY_SUPERINVARIANT} gives the result ⪯ ⟨I⟩_¬B).",
    None: f"Upper bound ({UPPER_BOUND_BY_SUPERINVARIANT}); finiteness of the mass of I could not be decided, so "
          "exactness is not certified.",
}


@dataclass(frozen=True)
class FixedPointBounds:
    """The two rules applied to a candidate fixed point I: ``upper`` and ``lower``, their combined ``guarantee``
    (exact if the lower bound is exact, else the upper rule's), the ``message`` that explains it, and the ``result``
    ⟨I⟩_¬G, ``None`` if I is not proven to be a measure. ``violation`` is the violation mass that the loop adds, with
    the same guarantee; ``None`` if the body has no ``observe``, or if there is no guarantee. ``step`` is the run of the
    body that the equation was decided on."""
    upper: RuleOutcome
    lower: RuleOutcome
    guarantee: Guarantee
    message: str
    result: Optional[Measure]
    violation: Optional[Measure]
    step: CandidateStep

    @property
    def equation(self) -> Verdict[object]:
        """Whether I = Ψ(I)."""
        return self.upper.verdicts[FIXED_POINT]

    @property
    def nonnegative(self) -> Optional[bool]:
        """Whether the coefficients of I are proven non-negative (``False``: refuted, ``None``: undecided)."""
        return three_valued(self.upper.verdicts[NON_NEGATIVE])


def bounds_of_fixed_point(frame: Frame, loop: WhileInstr, distribution: Measure, invariant: GeneratingFunction
                          ) -> FixedPointBounds:
    """Checks the candidate ``invariant`` (I), with no parameters left to solve for, for ``loop`` on the input
    ``distribution``: both rules on the measure I, or without a measure the equation of the formula (module docstring).
    The frame's configuration selects the positivity rule of the synthesis strategy for ``non_negative(I)``."""
    measure = candidate_measure(frame.config, [str(v) for v in frame.program.program.variables], invariant)
    if isinstance(measure, Measure):
        premises = SharedPremises.decide(frame, loop, distribution, measure)
        step = CandidateStep(invariant, function_of(premises.step.image, "the difference of I and its step"),
                             premises.step.body)
        equation = refuted_for_the_step(measure.is_equal(premises.step.image), step.body, (Bound.EXACT,))
        upper = upper_bound_of_fixed_point(equation, premises, loop.cond)
        lower = lower_bound_of_fixed_point(equation, premises, loop.cond)
    else:
        step = step_of_candidate(frame, loop, distribution, invariant)
        upper, lower = without_a_measure(measure, step.equation(), step.body)
    guarantee, message = combine(upper, lower)
    return FixedPointBounds(upper, lower, guarantee, message, upper.values["result"],
                            upper.values["violation"] if guarantee.kind != Bound.UNKNOWN else None, step)


def without_a_measure(sign: Union[Refuted[NegativeCoefficient], Undecided], equation: Verdict[object], body: str
                      ) -> Tuple[RuleOutcome, RuleOutcome]:
    """The outcomes of the upper and the lower rule for a candidate I that is not proven to be a measure, for the reason
    ``sign``: no guarantee, with the ``equation`` of its formula and the guarantee ``body`` of that run."""
    unknown, undecided = Guarantee(Bound.UNKNOWN), Undecided("not decided: I is not proven non-negative")
    upper = RuleOutcome(
        unknown, {NON_NEGATIVE: sign, FIXED_POINT: equation, SERIES_IDENTITY: Undecided("no criterion applies"),
                  BODY: body_premise(body, upper_rule.SOUND_BODIES)},
        {"result": None, "violation": None, "nonnegative": three_valued(sign), "finite_mass": None, "mass": None,
         "series_identity": None})
    lower = RuleOutcome(
        unknown, {FIXED_POINT: equation, NON_NEGATIVE: sign, FINITE_MASS: undecided,
                  BODY: body_premise(body, lower_rule.SOUND_BODIES)}, {"exit_part": None, "mass": None})
    return upper, lower


def combine(upper: RuleOutcome, lower: RuleOutcome) -> Tuple[Guarantee, str]:
    """The guarantee of the pair and its message: the first premise of the upper rule that is not proven, in the
    order equation, body, sign, series identity, the convergence of the exit part (#393) and the violation mass,
    explains why there is no guarantee; otherwise the lower rule says whether the upper bound is exact."""
    verdicts = upper.verdicts
    equation = verdicts[FIXED_POINT]
    if not equation.proven:
        return Guarantee(Bound.UNKNOWN), f"The fixed-point equation is not proven: {equation.reason}; no guarantee."
    if not verdicts[BODY].proven:
        return Guarantee(Bound.UNKNOWN), UNDER_APPROXIMATED
    if not verdicts[NON_NEGATIVE].proven:
        return Guarantee(Bound.UNKNOWN), NEGATIVE if verdicts[NON_NEGATIVE].refuted else SIGN_UNDECIDED
    if not verdicts[SERIES_IDENTITY].proven:
        return Guarantee(Bound.UNKNOWN), NO_SERIES_IDENTITY
    if EXIT_PART_CONVERGES in verdicts and not verdicts[EXIT_PART_CONVERGES].proven:
        return Guarantee(Bound.UNKNOWN), (
            "I = G + ⟦body⟧(⟨I⟩_B) holds for the power series of I (formal loop body), but "
            f"{verdicts[EXIT_PART_CONVERGES].reason}. No guarantee.")
    if VIOLATION in verdicts and not verdicts[VIOLATION].proven:
        return Guarantee(Bound.UNKNOWN), (
            "The loop body has an observe, and the output is conditioned on the mass that violates it, but "
            f"{verdicts[VIOLATION].reason}. No guarantee.")
    assert upper.failed is None, upper.verdicts
    if lower.guarantee.kind == Bound.EXACT:
        return lower.guarantee, BY_MASS[True]
    if not lower.verdicts[BODY].proven:
        return upper.guarantee, OVER_APPROXIMATED
    finite = upper.values["finite_mass"]
    return upper.guarantee, BY_MASS[None if finite is True else finite]
