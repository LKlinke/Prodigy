r"""
The rule ``lower_bound_by_finite_subinvariant`` (``docs/source/loop-rules.md`` §4): a lower bound from a finite
subinvariant of the occupation-time step (lower induction).

For a loop ``while (G) { B }`` with input distribution ``g`` and the occupation-time step
``Psi_g(nu) = g + [[B]](<nu>_G)`` (:func:`~prodigy.analysis.loops.rules.operators.occupation_time_step`)::

    if   nu >= 0,   nu <= Psi_g(nu)  (coefficient-wise)   and   |nu| = nu(1, ..., 1) < inf,
    then <nu>_{not G} <= [[while (G) { B }]](g)   and   |[[loop]](g)| - |<nu>_{not G}| <= |Psi_g(nu)| - |nu|.

No termination assumption is needed. The premises are ``non_negative(nu)`` (nu is a measure),
``less_or_equal(nu, occupation_time_step(nu))`` (Psi_g(nu) dominates nu) and ``finite_mass(nu)``, questions to the
measures (:meth:`~prodigy.distribution.measure.GFMeasure.from_function`,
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
has no guarantee.) So ``|g| - |L|`` is used only if the mass of the remainder is not proven finite.

**Premise on the body.** Only an exactly analysed body: an under-approximated Psi' ⪯ Psi keeps ``nu <= Psi(nu)``,
but ``|Psi'(nu)| - |nu|`` underestimates the missing mass, so the residual would be unsound; an over-approximated
one breaks ``nu <= Psi(nu)`` itself. :func:`lower_bound_by_finite_subinvariant` requires a loop-free body
(``bounds/fragment``), which is analysed exactly; :func:`lower_bound_of_fixed_point` checks the guarantee with which
the body was analysed.

**A fixed point** (:func:`lower_bound_of_fixed_point`): for a candidate whose equation I = Psi(I) is proven, the
order premise is the equation, and the residual ``|Psi(I)| - |I|`` is 0 by it: with ``non_negative(I)`` and
``finite_mass(I)`` the result ⟨I⟩_¬G is exact. Together with ``upper_bound_by_superinvariant`` this is what was the
exact fixed point (``docs/source/design-measure.md`` §6.2).

The rule does not apply to a body with ``observe``
(:func:`~prodigy.analysis.loops.rules.common.require_no_observe_in_body`).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from prodigy.language import Expr, RealLitExpr, WhileInstr
from prodigy.language.fragments import LOOP_FREE_BODY, check
from prodigy.language.normal_form import is_zero

from prodigy.analysis.context import Frame
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.values import is_non_finite
from prodigy.analysis.loops.rules.common import (BODY, FINITE_MASS as FINITE_MASS_I, FIXED_POINT, NON_NEGATIVE as
                                                 NON_NEGATIVE_I, Premises, RuleOutcome, SharedPremises, body_premise,
                                                 finite_mass, missing_mass, negative_coefficient,
                                                 require_no_observe_in_body)
from prodigy.analysis.loops.rules.operators import exit_part, occupation_time_step
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import GFMeasure, Measure, sign_verdict
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import NotRepresentable, Result
from prodigy.distribution.values import Proven, Undecided, Verdict
from prodigy.util.logger import log_setup

Details = Dict[str, Any]
"""A JSON-like record for the result (heterogeneous values: ``Any`` is correct here)."""

NON_NEGATIVE = "non_negative(nu)"
SUBINVARIANCE = "less_or_equal(nu, occupation_time_step(nu))"
FINITE_MASS = "finite_mass(nu)"

SOUND_BODIES = (Bound.EXACT,)
"""The guarantees of the body with which the rule stays sound (module docstring)."""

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


def lower_bound_by_finite_subinvariant(frame: Frame, loop: WhileInstr, distribution: Measure,
                                       invariant: GeneratingFunction) -> RuleOutcome:
    """The rule for the candidate subinvariant ``invariant`` (nu) of the loop on ``distribution`` (g).

    ``values`` holds the coefficient that refuted a sign premise (``negative``), ``image`` (Psi(nu)) if it is not
    proven to dominate nu, and for a proven candidate ``mass``, ``exit_part`` (<nu>_{not G}, the lower bound),
    ``gap`` (``|Psi(nu)| - |nu|``, or None if its mass is not proven finite) and ``exit_mass`` (results). The premises
    are decided in order, and the first that is not proven ends the check, with no guarantee."""
    check(LOOP_FREE_BODY, loop.body)
    require_no_observe_in_body(loop)
    nu = GFMeasure.from_function(invariant)
    if not isinstance(nu, Measure):
        return RuleOutcome(Guarantee(Bound.UNKNOWN), {NON_NEGATIVE: nu}, {"negative": negative_coefficient(nu)})
    image = occupation_time_step(frame, loop, distribution, nu, distribution.zero())
    growth = image.remainder(nu)
    if not isinstance(growth, Measure):
        return RuleOutcome(Guarantee(Bound.UNKNOWN), {NON_NEGATIVE: sign_verdict(nu), SUBINVARIANCE: growth},
                           {"negative": negative_coefficient(growth), "image": image})
    logger.debug("occupation_time_step(nu) - nu = %s", growth)
    finite, mass_text = _finite_mass_of_nu(nu)
    verdicts: Premises = {NON_NEGATIVE: sign_verdict(nu), SUBINVARIANCE: sign_verdict(growth), FINITE_MASS: finite}
    if finite.proven:
        verdicts[BODY] = Proven("the body is loop-free, so it is analysed exactly")
    values: Details = {"negative": {}, "mass": mass_text}

    def offered() -> Guarantee:
        lower = exit_part(nu, loop.cond)
        gap = _expression(finite_mass(growth)[1])
        values.update(exit_part=lower, gap=gap, exit_mass=finite_mass(lower)[1])
        residual = _residual(distribution, lower, gap)
        # |Psi(nu)| = |nu|: nu is the measure of occupation times itself, so the result is exact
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
    ``guard``. The premises are the equation, ``non_negative(I)``, ``finite_mass(I)`` and the body; the guarantee is
    exact, and ``values`` holds ``exit_part`` (``None`` if I is not proven to be a measure) and ``mass``."""
    result = exit_part(premises.measure, guard) if premises.measure is not None else None
    verdicts: Premises = {FIXED_POINT: equation, NON_NEGATIVE_I: premises.non_negative,
                          FINITE_MASS_I: premises.finite_mass, BODY: body_premise(premises.scope_kind, SOUND_BODIES)}
    return RuleOutcome.if_proven(verdicts, Guarantee(Bound.EXACT), {"exit_part": result, "mass": premises.mass})
