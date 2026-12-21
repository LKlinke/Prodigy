r"""
The rule ``lower_bound_by_finite_subinvariant`` (``docs/source/loop-rules.md`` §4): a lower bound from a finite
subinvariant of the occupation-time step (lower induction).

For a loop ``while (G) { B }`` with input distribution ``g`` and the occupation-time step
``Psi_g(nu) = g + [[B]](<nu>_G)`` (:func:`~prodigy.analysis.loops.rules.operators.occupation_time_step`)::

    if   nu >= 0,   nu <= Psi_g(nu)  (coefficient-wise)   and   |nu| = nu(1, ..., 1) < inf,
    then <nu>_{not G} <= [[while (G) { B }]](g)   and   |[[loop]](g)| - |<nu>_{not G}| <= |Psi_g(nu)| - |nu|.

No termination assumption is needed. The premises are ``non_negative(nu)``,
``less_or_equal(nu, occupation_time_step(nu))`` (the coefficient-wise sign of the difference) and
``finite_mass(nu)``, obligations on the measures (:meth:`~prodigy.distribution.Distribution.is_non_negative`,
:meth:`~prodigy.distribution.Distribution.is_less_or_equal`,
:meth:`~prodigy.distribution.Distribution.has_finite_mass`);
the result may be inconclusive. The guarantee is a lower bound whose missing mass is at most
``min(|Psi_g(nu)| - |nu|, |g| - |<nu>_{not G}|)``, exact if that is 0. The rule computes nothing itself: the two
masses are the masses of the measures ``Psi_g(nu) - nu`` (once its mass is proven finite) and ``g - <nu>_{not G}``,
and which one is smaller is the obligation :meth:`~prodigy.distribution.Distribution.has_mass_at_most`; where it is
undecided, the residual is ``min(…)`` of both, an expression of the language (each of the two bounds alone is
sound).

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
from typing import Any, Dict, Optional

from prodigy.language import Expr, RealLitExpr, WhileInstr
from prodigy.language.ast import MathCallExpr, MathFunction
from prodigy.language.fragments import LOOP_FREE_BODY, check
from prodigy.language.normal_form import is_zero

from prodigy.analysis.context import Frame
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.values import is_non_finite
from prodigy.analysis.loops.rules.common import (BODY, FINITE_MASS as FINITE_MASS_I, FIXED_POINT, NON_NEGATIVE as
                                                 NON_NEGATIVE_I, Premises, RuleOutcome, SharedPremises, body_premise,
                                                 finite_mass, missing_mass, require_no_observe_in_body)
from prodigy.analysis.loops.rules.operators import exit_part, occupation_time_step
from prodigy.distribution.distribution import Distribution
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import NotRepresentable, Result
from prodigy.distribution.values import Proven, Refuted, Undecided, Verdict
from prodigy.util.logger import log_setup

Details = Dict[str, Any]
"""A JSON-like record for the result (heterogeneous values: ``Any`` is correct here)."""

NON_NEGATIVE = "non_negative(nu)"
SUBINVARIANCE = "less_or_equal(nu, occupation_time_step(nu))"
FINITE_MASS = "finite_mass(nu)"

SOUND_BODIES = (Bound.EXACT,)
"""The guarantees of the body with which the rule stays sound (module docstring)."""

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def _record_negative(verdict: Verdict[object], negative: Details) -> None:
    """Records in ``negative`` the first negative coefficient of a refuted sign premise (``coefficient``, and the
    state ``at`` as a mapping from variables to values), if the rule that refuted it found one."""
    witness = verdict.witness if isinstance(verdict, Refuted) else None
    state = getattr(witness, "state", None)
    if state is not None:
        negative.update(coefficient=getattr(witness, "coefficient"), at=state)


def _residual(distribution: Distribution, lower: Distribution, difference: Distribution,
              gap: Optional[Expr]) -> Expr:
    """``min(|g| - |<nu>_{not G}|, |Psi_g(nu)| - |nu|)``, the mass the lower bound misses at most (``gap`` is the
    second, if its mass is proven finite): the smaller of the two where
    :meth:`~prodigy.distribution.Distribution.has_mass_at_most` decides it, else ``min`` of both; ``∞`` if neither is
    known."""
    missing = missing_mass(distribution, lower)
    if gap is None or missing is None:
        return gap if gap is not None else missing if missing is not None else RealLitExpr.infinity()
    smaller = difference.has_mass_at_most(distribution - lower)
    if smaller.proven:
        return gap
    if smaller.refuted:
        return missing
    return MathCallExpr(MathFunction.MIN, [missing, gap])


def _expression(mass: Optional[Result]) -> Optional[Expr]:
    """A finite mass as an expression; ``None`` if it is not known or not representable."""
    return None if mass is None or isinstance(mass, NotRepresentable) or is_non_finite(mass) else mass


def lower_bound_by_finite_subinvariant(frame: Frame, loop: WhileInstr, distribution: Distribution,
                                       invariant: Distribution) -> RuleOutcome:
    """The rule for the candidate subinvariant ``invariant`` (nu) of the loop on ``distribution`` (g).

    ``values`` holds ``difference`` (Psi(nu) - nu), the coefficient that refuted a sign premise (``negative``), and
    for a proven candidate ``mass``, ``exit_part`` (<nu>_{not G}, the lower bound), ``gap`` (``|Psi(nu)| - |nu|``, or
    None if its mass is not proven finite) and ``exit_mass`` (results). The premises are decided in order, and the
    first that is not proven ends the check, with no guarantee."""
    check(LOOP_FREE_BODY, loop.body)
    require_no_observe_in_body(loop)
    image = occupation_time_step(frame, loop, distribution, invariant)
    difference = image - invariant
    logger.debug("occupation_time_step(nu) - nu = %s", difference)
    values: Details = {"difference": str(difference), "negative": {}}
    verdicts = _premises(values, invariant, image)

    def offered() -> Guarantee:
        lower = exit_part(invariant, loop.cond)
        gap = _expression(finite_mass(difference)[1])  # Psi(nu) - nu is non-negative by the premise
        values.update(exit_part=lower, gap=gap, exit_mass=finite_mass(lower)[1])
        residual = _residual(distribution, lower, difference, gap)
        # |Psi(nu)| = |nu|: nu is the measure of occupation times itself, so the result is exact
        return Guarantee(Bound.EXACT) if is_zero(residual) else Guarantee(Bound.LOWER, residual)

    return RuleOutcome.if_proven(verdicts, offered, values)


def _premises(values: Details, invariant: Distribution, image: Distribution) -> Premises:
    """Decides the premises in order until one is not proven; records ``|nu|`` in ``values``. The body is loop-free
    (checked by the caller), so it is analysed exactly."""
    verdicts: Premises = {}
    for name, decide in ((NON_NEGATIVE, invariant.is_non_negative),
                         (SUBINVARIANCE, lambda: invariant.is_less_or_equal(image))):
        verdicts[name] = decide()
        _record_negative(verdicts[name], values["negative"])
        if not verdicts[name].proven:
            return verdicts
    verdict, mass = finite_mass(invariant)
    if verdict.proven and mass is None:
        verdict = Undecided(verdict.reason)
    if verdict.proven:
        verdict = verdict.with_reason(f"|nu| = {print_result(mass).text}")
    verdicts[FINITE_MASS] = verdict
    values["mass"] = print_result(mass).text if mass is not None else verdict.reason
    if verdict.proven:
        verdicts[BODY] = Proven("the body is loop-free, so it is analysed exactly")
    return verdicts


def lower_bound_of_fixed_point(equation: Verdict[object], premises: SharedPremises,
                               result: Distribution) -> RuleOutcome:
    """The rule for a candidate I whose fixed-point equation is ``equation`` (module docstring), with the premises
    it shares with ``upper_bound_by_superinvariant`` decided once (``premises``) and its exit part ``result``. The
    premises are the equation, ``non_negative(I)``, ``finite_mass(I)`` and the body; the guarantee is exact, and
    ``values`` holds ``exit_part`` and ``mass``."""
    verdicts: Premises = {FIXED_POINT: equation, NON_NEGATIVE_I: premises.non_negative,
                          FINITE_MASS_I: premises.finite_mass, BODY: body_premise(premises.scope_kind, SOUND_BODIES)}
    return RuleOutcome.if_proven(verdicts, Guarantee(Bound.EXACT), {"exit_part": result, "mass": premises.mass})
