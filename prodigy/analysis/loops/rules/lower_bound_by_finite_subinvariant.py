r"""
The rule ``lower_bound_by_finite_subinvariant`` (``docs/source/loop-rules.md`` §4): a lower bound from a finite
subinvariant of the occupation-time step (lower induction).

For a loop ``while (G) { B }`` with input distribution ``g`` and the occupation-time step
``Psi_g(nu) = g + [[B]](<nu>_G)`` (:func:`~prodigy.analysis.loops.rules.operators.occupation_time_step`)::

    if   nu >= 0,   nu <= Psi_g(nu)  (coefficient-wise)   and   |nu| = nu(1, ..., 1) < inf,
    then <nu>_{not G} <= [[while (G) { B }]](g)   and   |[[loop]](g)| - |<nu>_{not G}| <= |Psi_g(nu)| - |nu|.

No termination assumption is needed. The premises are ``non_negative(nu)`` (nu is a measure),
``less_or_equal(nu, occupation_time_step(nu))`` (Psi_g(nu) dominates nu) and ``finite_mass(nu)``, questions to the
measures (:func:`~prodigy.analysis.loops.rules.common.sign_premise`,
:meth:`~prodigy.distribution.measure.Measure.remainder`,
:meth:`~prodigy.distribution.measure.Measure.has_finite_mass`); the result may be inconclusive.

**The missing mass.** The guarantee is a lower bound that misses at most the *gap* ``|Psi_g(nu)| - |nu|``, the mass of
the remainder of ``Psi_g(nu)`` without nu, and is exact if that is 0. The lower bound ``L = <nu>_{not G}`` also misses
at most ``|g| - |L|``, because a loop creates no mass, but this is never the better bound::

    (|Psi_g(nu)| - |nu|) - (|g| - |L|)  =  |[[B]](<nu>_G)| - (|nu| - |L|)  =  |[[B]](<nu>_G)| - |<nu>_G|  <=  0.

The first equation is the definition of Psi_g, with ``|g|`` and ``|nu|`` finite; the inequality holds because no
statement creates mass: a deterministic one moves the weight of a state to one state, the probabilities of a choice, a
sampling statement or a call add up to at most 1 (for all admissible values of the parameters), and ``abort`` and a
failed ``observe`` drop it. (A draw from a function that is not proven to be a distribution may create mass; such a run
has no guarantee.) So ``|g| - |L|`` is used only if the mass of the remainder is not proven finite, or if the body was
under-approximated.

**Premise on the body.** The body has no loop of its own (``language/fragments``), but it may call a function with a
loop, and then it is analysed only as precisely as the strategy of that loop allows. So the step runs in a
sub-analysis, whose guarantee decides:

* exact: Psi' = Psi, as above;
* under-approximated, Psi' ⪯ Psi: ``nu <= Psi'(nu) <= Psi(nu)``, so L is still a lower bound. But
  ``|Psi'(nu)| - |nu|`` underestimates the missing mass, because it leaves out what Psi' misses. The residual is then
  ``|g| - |L|``, which does not refer to the body;
* over-approximated, Psi' ⪰ Psi, or no guarantee: ``nu <= Psi'(nu)`` says nothing about Psi, and the premise is
  undecided.

Conversely, ``nu <= Psi'(nu)`` may fail for an under-approximated body although nu is a subinvariant; this refutes
nu only with an exactly analysed or over-approximated body. :func:`lower_bound_of_fixed_point` checks the guarantee
with which the body was analysed when the equation was decided.

**A fixed point** (:func:`lower_bound_of_fixed_point`): for a candidate whose equation I = Psi(I) is proven, the
order premise is the equation, and the residual ``|Psi(I)| - |I|`` is 0 by it: with ``non_negative(I)`` and
``finite_mass(I)`` the result ⟨I⟩_¬G is exact. Together with ``upper_bound_by_superinvariant`` this is what was the
exact fixed point (``docs/source/design-measure.md`` §6.2).

**``observe`` in the body** (in the body itself or in a function it calls). ``nu`` alone does not tell the mass that
an observation removes from the mass that is still inside the loop, so :func:`lower_bound_by_finite_subinvariant` does
not apply (:func:`~prodigy.analysis.loops.rules.common.require_no_observe_in_body`). A fixed point does: its violation
mass V(I) is that of the loop, V(lfp Psi)
(:meth:`~prodigy.analysis.loops.rules.common.SharedPremises.violation_premise` has the proof). So the pair on a fixed
point is exact for the output and the violation mass together, if V(I) could be computed (the premise
:data:`~prodigy.analysis.loops.rules.common.VIOLATION`).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from prodigy.language import Expr, Program, RealLitExpr, WhileInstr
from prodigy.language.fragments import LOOP_FREE_BODY, check
from prodigy.language.normal_form import is_zero

from prodigy.analysis.context import Frame
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.values import is_non_finite
from prodigy.analysis.loops.rules.common import (BODY, FINITE_MASS as FINITE_MASS_I, FIXED_POINT, NON_NEGATIVE as
                                                 NON_NEGATIVE_I, Premises, RuleOutcome, SharedPremises, body_premise,
                                                 finite_mass, missing_mass, negative_coefficient,
                                                 refuted_for_the_step, require_no_observe_in_body, sign_premise)
from prodigy.analysis.loops.rules.operators import exit_part, occupation_time_step
from prodigy.distribution.measure import Measure, sign_verdict
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import NotRepresentable, Result
from prodigy.distribution.values import Undecided, Verdict
from prodigy.util.logger import log_setup

Details = Dict[str, Any]
"""A JSON-like record for the result (heterogeneous values: ``Any`` is correct here)."""

NON_NEGATIVE = "non_negative(nu)"
SUBINVARIANCE = "less_or_equal(nu, occupation_time_step(nu))"
FINITE_MASS = "finite_mass(nu)"

SOUND_BODIES = (Bound.EXACT,)
"""The guarantees of the body with which a fixed point is exact (module docstring)."""

SOUND_BODIES_OF_SUBINVARIANT = (Bound.EXACT, Bound.LOWER)
"""The guarantees of the body with which a subinvariant gives a lower bound (module docstring)."""

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def _residual(distribution: Measure, lower: Measure, gap: Optional[Expr]) -> Expr:
    """The mass that the lower bound misses at most (module docstring): ``gap``, ``|Psi_g(nu)| - |nu|``, if it is known,
    else ``|g| - |<nu>_{not G}|``, and ``∞`` if neither is."""
    if gap is not None:
        return gap
    missing = missing_mass(distribution, lower)
    return missing if missing is not None else RealLitExpr.infinity()


def _expression(mass: Optional[Result]) -> Optional[Expr]:
    """A finite mass as an expression; ``None`` if it is not known or not representable."""
    return None if mass is None or isinstance(mass, NotRepresentable) or is_non_finite(mass) else mass


def require_covered_body(program: Program, loop: WhileInstr) -> None:
    """Raises if the rule does not cover the body of ``loop`` in ``program``: it must have no loop of its own, and no
    ``observe``, also not in a function it calls."""
    check(LOOP_FREE_BODY, loop.body)
    require_no_observe_in_body(program, loop)


def lower_bound_by_finite_subinvariant(frame: Frame, loop: WhileInstr, distribution: Measure,
                                       nu: Measure) -> RuleOutcome:
    """The rule for the candidate subinvariant ``nu`` of the loop on ``distribution`` (g).

    ``values`` holds the coefficient that refuted the order (``negative``), ``image`` (Psi(nu)) if it is not
    proven to dominate nu, and for a proven candidate ``mass``, ``exit_part`` (<nu>_{not G}, the lower bound),
    ``gap`` (``|Psi(nu)| - |nu|``, or None if its mass is not proven finite or the body was not analysed exactly) and
    ``exit_mass`` (results). The premises are decided in order, and the first that is not proven ends the check, with
    no guarantee."""
    require_covered_body(frame.program.program, loop)
    with frame.context.sub_analysis("finite occupation subinvariant check") as scope:
        image = occupation_time_step(frame, loop, distribution, nu, distribution.zero())
        growth = image.remainder(nu)
    if not isinstance(growth, Measure):
        order = refuted_for_the_step(growth, scope.kind, (Bound.EXACT, Bound.UPPER))
        return RuleOutcome(Guarantee(Bound.UNKNOWN), {NON_NEGATIVE: sign_premise(nu), SUBINVARIANCE: order},
                           {"negative": negative_coefficient(order), "image": image})
    logger.debug("occupation_time_step(nu) - nu = %s", growth)
    finite, mass_text = _finite_mass_of_nu(nu)
    verdicts: Premises = {NON_NEGATIVE: sign_premise(nu), SUBINVARIANCE: sign_verdict(growth), FINITE_MASS: finite}
    if finite.proven:
        verdicts[BODY] = body_premise(scope.kind, SOUND_BODIES_OF_SUBINVARIANT)
    values: Details = {"negative": {}, "mass": mass_text}

    def offered() -> Guarantee:
        lower = exit_part(nu, loop.cond)
        gap = _expression(finite_mass(growth)[1]) if scope.kind == Bound.EXACT else None
        values.update(exit_part=lower, gap=gap, exit_mass=finite_mass(lower)[1])
        residual = _residual(distribution, lower, gap)
        # |Psi(nu)| = |nu|: nu is a fixed point of finite mass, so the result is exact; or all of |g| has left the loop
        return Guarantee(Bound.EXACT) if is_zero(residual) else Guarantee(Bound.LOWER, residual)

    return RuleOutcome.if_proven(verdicts, offered, values)


def _finite_mass_of_nu(nu: Measure) -> Tuple[Verdict[object], str]:
    """The premise ``finite_mass(nu)`` and what the certificate says about the mass: ``|nu|``, or why it is not
    known."""
    verdict, mass = finite_mass(nu)
    if mass is None:
        return (Undecided(verdict.reason) if verdict.proven else verdict), verdict.reason
    text = print_result(mass).text or ""
    return verdict.with_reason(f"|nu| = {text}"), text


def lower_bound_of_fixed_point(equation: Verdict[object], premises: SharedPremises, guard: Expr) -> RuleOutcome:
    """The rule for a candidate I whose fixed-point equation is ``equation`` (module docstring), with the premises
    it shares with ``upper_bound_by_superinvariant`` decided once (``premises``), for a loop with the guard
    ``guard``. The premises are the equation, ``non_negative(I)``, ``finite_mass(I)``, the violation mass if the body
    has an ``observe``, and the body; the guarantee is exact, and ``values`` holds ``exit_part`` and ``mass``."""
    verdicts: Premises = {FIXED_POINT: equation, NON_NEGATIVE_I: premises.non_negative,
                          FINITE_MASS_I: premises.finite_mass,
                          **premises.violation_premise(fixed_point=equation.proven),
                          BODY: body_premise(premises.scope_kind, SOUND_BODIES)}
    return RuleOutcome.if_proven(verdicts, Guarantee(Bound.EXACT),
                                 {"exit_part": exit_part(premises.invariant, guard), "mass": premises.mass})
