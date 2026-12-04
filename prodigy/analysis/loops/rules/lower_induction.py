# pylint: disable=invalid-name
# Names follow the mathematics (nu, Phi).
r"""
The rule ``lower_induction`` (``docs/source/loop-rules.md`` §4): a lower bound from an EVT sub-invariant.

For a loop ``while (G) { B }`` with input distribution ``g`` and ``Phi_g(nu) = g + [[B]](<nu>_G)``
(:func:`~prodigy.analysis.loops.rules.operators.evt_operator`)::

    if   nu >= 0,   nu <= Phi_g(nu)  (coefficient-wise)   and   |nu| = nu(1, ..., 1) < inf,
    then <nu>_{not G} <= [[while (G) { B }]](g)   and   |[[loop]](g)| - |<nu>_{not G}| <= |Phi_g(nu)| - |nu|.

No termination assumption is needed. The obligations are ``nonneg(nu)``, ``leq(nu, Phi_g(nu))`` (the coefficient-wise
sign of the difference) and ``finite_mass(nu)``, decided by the chains of
:mod:`prodigy.distribution.pgf.rules.obligations`; the result may be inconclusive. The guarantee is a lower bound whose
missing mass is at most ``min(|Phi_g(nu)| - |nu|, |g| - |<nu>_{not G}|)``, exact if that is 0.

The rule does not apply to a body with ``observe``
(:func:`~prodigy.analysis.loops.rules.common.require_no_observe_in_body`) or outside the fragment of the sub-invariant
checks (``bounds/fragment``: no nested loops, so the body is analysed exactly).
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
from prodigy.analysis.loops.rules.common import (Evidence, RuleResult, as_exact, require_no_observe_in_body,
                                                three_valued)
from prodigy.analysis.loops.rules.operators import evt_operator, exit_part
from prodigy.distribution.distribution import Distribution, NonFiniteMarginalError
from prodigy.distribution.pgf.rules import obligations
from prodigy.distribution.product_form import to_product_form
from prodigy.distribution.values import Refuted
from prodigy.util.logger import log_setup

Details = Dict[str, Any]
"""A JSON-like record for the result (heterogeneous values: ``Any`` is correct here)."""

NONNEG = "nonneg(nu)"
SUBINVARIANCE = "leq(nu, Phi(nu))"
FINITE_MASS = "finite_mass(nu)"

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def decide_nonneg(expr_str: str, variables: Sequence[str], negative: Optional[Details] = None
                  ) -> Tuple[Optional[bool], str]:
    """Coefficient-wise nonnegativity (:func:`prodigy.distribution.pgf.rules.obligations.decide_nonneg`): the
    verdict and how it was reached.

    ``negative``, if given, receives the first negative coefficient found (``coefficient``, and the state ``at``
    as a mapping from variables to values), if the rule that refuted it computed one."""
    verdict = obligations.decide_nonneg(expr_str, variables)
    if negative is not None and isinstance(verdict, Refuted) and verdict.witness.state is not None:
        negative.update(coefficient=verdict.witness.coefficient, at=verdict.witness.state)
    return three_valued(verdict), verdict.reason


def _mass(expr_str: str, variables: Sequence[str]) -> Tuple[Optional[bool], Union[Fraction, float, str]]:
    """``|nu|`` for a ``nu`` with non-negative coefficients
    (:func:`prodigy.distribution.pgf.rules.obligations.decide_finite_mass`): the verdict of ``finite_mass``, and the
    mass (a fraction, or a float for an irrational value) if it is finite, else the reason."""
    verdict, value = obligations.decide_finite_mass(expr_str, variables)
    if not verdict.proven or value is None:
        return (False if verdict.refuted else None), verdict.reason
    return True, Fraction(str(value)) if value.is_rational else float(value)


def exact_mass(expr_str: str, variables: Sequence[str]) -> Optional[Union[Fraction, float]]:
    """The mass of a generating function in product form, or ``None``."""
    form = to_product_form(expr_str, variables)
    if form is None:
        return None
    numer, den = form
    return GFCalculus(list(variables), den).mass(numer)


def _residual(distribution: Distribution, lower: Distribution, gap: Any) -> sympy.Expr:
    """``min(|g| - |<nu>_{not G}|, |Phi_g(nu)| - |nu|)``, the mass the lower bound misses at most. Outside an
    analysis a mass that is not proven to be the sum of its series counts as unknown: only the gap bounds it then."""
    try:
        residual = _distribution_mass(distribution) - _distribution_mass(lower)
    except NonFiniteMarginalError:
        residual = sympy.oo
    gap = as_exact(gap)
    return residual if gap is None else sympy.Min(residual, gap)


def lower_induction(frame: Frame, loop: WhileInstr, distribution: Distribution, invariant: Distribution) -> RuleResult:
    """Lower induction for the candidate sub-invariant ``invariant`` (nu) of the loop on ``distribution`` (g).

    ``evidence.data`` holds ``exit_part`` (<nu>_{not G}, the lower bound), ``difference`` (Phi(nu) - nu), the
    coefficient that refuted a sign condition (``negative``), and for a proven candidate ``mass``, ``gap``
    (``|Phi(nu)| - |nu|``, or None if not computed exactly) and ``exit_mass``. The obligations are decided in order
    and the first that is not proven ends the check, with no guarantee."""
    check(LOOP_FREE_BODY, loop.body)
    require_no_observe_in_body(loop)
    variables = [str(v) for v in frame.program.program.variables.keys()]
    difference = evt_operator(frame, loop, distribution, invariant) - invariant
    logger.debug("Phi(nu) - nu = %s", difference)
    evidence = Evidence(data={"difference": str(difference), "negative": {}})
    if not _proven(evidence, invariant, difference, variables):
        return RuleResult(Guarantee(Bound.UNKNOWN), evidence)
    lower = exit_part(invariant, loop.cond)
    gap = exact_mass(str(difference), variables)
    evidence.data.update(exit_part=lower, gap=gap, exit_mass=exact_mass(str(lower), variables))
    residual = _residual(distribution, lower, gap)
    # |Phi(nu)| = |nu|: nu is the occupation measure itself, so the result is exact
    return RuleResult(Guarantee(Bound.EXACT if residual == 0 else Bound.LOWER, residual), evidence)


def _proven(evidence: Evidence, invariant: Distribution, difference: Distribution, variables: Sequence[str]) -> bool:
    """Decides the obligations in order until one is not proven; records them and ``|nu|`` in ``evidence``."""
    for name, expression in ((NONNEG, str(invariant)), (SUBINVARIANCE, str(difference))):
        verdict, how = decide_nonneg(expression, variables, evidence.data["negative"])
        if evidence.add(name, verdict, how) is not True:
            return False
    finite, mass = _mass(str(invariant), variables)
    evidence.data["mass"] = mass
    return evidence.add(FINITE_MASS, finite, mass if isinstance(mass, str) else f"|nu| = {mass}") is True
