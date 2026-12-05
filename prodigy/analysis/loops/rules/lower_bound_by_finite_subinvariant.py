r"""
The rule ``lower_bound_by_finite_subinvariant`` (``docs/source/loop-rules.md`` §4): a lower bound from a finite
subinvariant of the occupation-time step (lower induction).

For a loop ``while (G) { B }`` with input distribution ``g`` and the occupation-time step
``Psi_g(nu) = g + [[B]](<nu>_G)`` (:func:`~prodigy.analysis.loops.rules.operators.occupation_time_step`)::

    if   nu >= 0,   nu <= Psi_g(nu)  (coefficient-wise)   and   |nu| = nu(1, ..., 1) < inf,
    then <nu>_{not G} <= [[while (G) { B }]](g)   and   |[[loop]](g)| - |<nu>_{not G}| <= |Psi_g(nu)| - |nu|.

No termination assumption is needed. The premises are ``non_negative(nu)``,
``less_or_equal(nu, occupation_time_step(nu))`` (the coefficient-wise sign of the difference) and
``finite_mass(nu)``, decided by the chains of :mod:`prodigy.distribution.gf.rules.obligations`; the result may be
inconclusive. The guarantee is a lower bound whose missing mass is at most
``min(|Psi_g(nu)| - |nu|, |g| - |<nu>_{not G}|)``, exact if that is 0.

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
from fractions import Fraction
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import sympy

from prodigy.language import WhileInstr
from prodigy.language.fragments import LOOP_FREE_BODY, check

from prodigy.analysis.context import Frame
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.loops.common import _mass as _distribution_mass
from prodigy.analysis.loops.invariants.bounds.egcalc import GFCalculus
from prodigy.analysis.loops.rules.common import (BODY, FINITE_MASS as FINITE_MASS_I, FIXED_POINT, NON_NEGATIVE as
                                                 NON_NEGATIVE_I, Premises, RuleOutcome, SharedPremises, as_exact,
                                                 body_premise, require_no_observe_in_body)
from prodigy.analysis.loops.rules.operators import exit_part, occupation_time_step
from prodigy.distribution.distribution import Distribution, NonFiniteMarginalError
from prodigy.distribution.gf.rules import obligations
from prodigy.distribution.product_form import to_product_form
from prodigy.distribution.values import Proven, Refuted, Undecided, Verdict
from prodigy.util.deprecation import module_getattr
from prodigy.util.logger import log_setup

Details = Dict[str, Any]
"""A JSON-like record for the result (heterogeneous values: ``Any`` is correct here)."""

NON_NEGATIVE = "non_negative(nu)"
SUBINVARIANCE = "less_or_equal(nu, occupation_time_step(nu))"
FINITE_MASS = "finite_mass(nu)"

SOUND_BODIES = (Bound.EXACT,)
"""The guarantees of the body with which the rule stays sound (module docstring)."""

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def decide_nonneg(expr_str: str, variables: Sequence[str], negative: Optional[Details] = None) -> Verdict[object]:
    """Coefficient-wise non-negativity (:func:`prodigy.distribution.gf.rules.obligations.decide_nonneg`).

    ``negative``, if given, receives the first negative coefficient found (``coefficient``, and the state ``at``
    as a mapping from variables to values), if the rule that refuted it computed one."""
    verdict = obligations.decide_nonneg(expr_str, variables)
    if negative is not None and isinstance(verdict, Refuted) and verdict.witness.state is not None:
        negative.update(coefficient=verdict.witness.coefficient, at=verdict.witness.state)
    return verdict


def _mass(expr_str: str, variables: Sequence[str]) -> Tuple[Verdict[object], Union[Fraction, float, None]]:
    """``|nu|`` for a ``nu`` with non-negative coefficients
    (:func:`prodigy.distribution.gf.rules.obligations.decide_finite_mass`): the verdict of ``finite_mass``, and the
    mass (a fraction, or a float for an irrational value) if it is finite."""
    verdict, value = obligations.decide_finite_mass(expr_str, variables)
    if verdict.proven and value is None:
        return Undecided(verdict.reason), None
    if not verdict.proven or value is None:
        return verdict, None
    mass = Fraction(str(value)) if value.is_rational else float(value)
    return verdict.with_reason(f"|nu| = {mass}"), mass


def exact_mass(expr_str: str, variables: Sequence[str]) -> Optional[Union[Fraction, float]]:
    """The mass of a generating function in product form, or ``None``."""
    form = to_product_form(expr_str, variables)
    if form is None:
        return None
    numer, den = form
    return GFCalculus(list(variables), den).mass(numer)


def _residual(distribution: Distribution, lower: Distribution, gap: Any) -> sympy.Expr:
    """``min(|g| - |<nu>_{not G}|, |Psi_g(nu)| - |nu|)``, the mass the lower bound misses at most. Outside an
    analysis a mass that is not proven to be the sum of its series counts as unknown: only the gap bounds it then."""
    try:
        residual = _distribution_mass(distribution) - _distribution_mass(lower)
    except NonFiniteMarginalError:
        residual = sympy.oo
    gap = as_exact(gap)
    return residual if gap is None else sympy.Min(residual, gap)


def lower_bound_by_finite_subinvariant(frame: Frame, loop: WhileInstr, distribution: Distribution,
                                       invariant: Distribution) -> RuleOutcome:
    """The rule for the candidate subinvariant ``invariant`` (nu) of the loop on ``distribution`` (g).

    ``values`` holds ``difference`` (Psi(nu) - nu), the coefficient that refuted a sign premise (``negative``), and
    for a proven candidate ``mass``, ``exit_part`` (<nu>_{not G}, the lower bound), ``gap`` (``|Psi(nu)| - |nu|``, or
    None if not computed exactly) and ``exit_mass``. The premises are decided in order, and the first that is not
    proven ends the check, with no guarantee."""
    check(LOOP_FREE_BODY, loop.body)
    require_no_observe_in_body(loop)
    variables = [str(v) for v in frame.program.program.variables.keys()]
    difference = occupation_time_step(frame, loop, distribution, invariant) - invariant
    logger.debug("occupation_time_step(nu) - nu = %s", difference)
    values: Details = {"difference": str(difference), "negative": {}}
    verdicts = _premises(values, invariant, difference, variables)

    def offered() -> Guarantee:
        lower = exit_part(invariant, loop.cond)
        gap = exact_mass(str(difference), variables)
        values.update(exit_part=lower, gap=gap, exit_mass=exact_mass(str(lower), variables))
        residual = _residual(distribution, lower, gap)
        # |Psi(nu)| = |nu|: nu is the measure of occupation times itself, so the result is exact
        return Guarantee(Bound.EXACT) if residual == 0 else Guarantee(Bound.LOWER, residual)

    return RuleOutcome.if_proven(verdicts, offered, values)


def _premises(values: Details, invariant: Distribution, difference: Distribution, variables: Sequence[str]) -> Premises:
    """Decides the premises in order until one is not proven; records ``|nu|`` in ``values``. The body is loop-free
    (checked by the caller), so it is analysed exactly."""
    verdicts: Premises = {}
    for name, expression in ((NON_NEGATIVE, str(invariant)), (SUBINVARIANCE, str(difference))):
        verdicts[name] = decide_nonneg(expression, variables, values["negative"])
        if not verdicts[name].proven:
            return verdicts
    verdicts[FINITE_MASS], mass = _mass(str(invariant), variables)
    values["mass"] = mass if mass is not None else verdicts[FINITE_MASS].reason
    if verdicts[FINITE_MASS].proven:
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


__getattr__ = module_getattr(__name__, {
    "lower_induction": "lower_bound_by_finite_subinvariant",
    "NONNEG": "NON_NEGATIVE",
}, since="v0.7.0", until="v0.8.0")
