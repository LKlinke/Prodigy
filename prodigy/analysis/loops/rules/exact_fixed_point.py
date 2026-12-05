"""
Deprecated: the rule ``exact_fixed_point`` was dissolved in v0.7.0 (#572, ``docs/source/design-measure.md`` §6.2,
decision 25). A fixed point I = Ψ(I) is a superinvariant and, with finite mass, a finite subinvariant: the strategies
apply ``upper_bound_by_superinvariant`` and ``lower_bound_by_finite_subinvariant`` to the same candidate
(:func:`~prodigy.analysis.loops.invariants.exact.fixed_point.bounds_of_fixed_point`). :func:`exact_fixed_point`
stays as a wrapper that applies the pair and warns; this module is removed in v0.8.0.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame
from prodigy.analysis.loops.rules.common import FIXED_POINT, RuleOutcome  # pylint: disable=unused-import
from prodigy.distribution import Distribution
from prodigy.distribution.values import Verdict
from prodigy.util.deprecation import module_getattr

warnings.warn("prodigy.analysis.loops.rules.exact_fixed_point was dissolved in v0.7.0 into "
              "upper_bound_by_superinvariant and lower_bound_by_finite_subinvariant; the module is removed in v0.8.0",
              DeprecationWarning, stacklevel=2)


@dataclass(frozen=True)
class FixedPoint:
    """Deprecated until v0.8.0: a candidate fixed point I of Ψ, ``invariant``, its terminating part ``result`` =
    ⟨I⟩_¬G, the verdict of ``equal(I, occupation_time_step(I))`` as the caller decided it, and the guarantee
    ``scope_kind`` with which the body was analysed while deciding it."""
    invariant: Distribution
    result: Distribution
    equality: Verdict[object]
    scope_kind: str


def exact_fixed_point(frame: Frame, loop: WhileInstr, candidate: FixedPoint) -> RuleOutcome:
    """Deprecated until v0.8.0: both rules on the candidate fixed point. The outcome's guarantee is the pair's, its
    verdicts are the upper rule's, and its values are the upper rule's with ``messages``, the explanation."""
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.loops.invariants.exact.fixed_point import bounds_of_fixed_point
    warnings.warn("exact_fixed_point is deprecated and removed in v0.8.0: apply upper_bound_by_superinvariant and "
                  "lower_bound_by_finite_subinvariant to the candidate (bounds_of_fixed_point)",
                  DeprecationWarning, stacklevel=2)
    bounds = bounds_of_fixed_point(frame, loop, candidate.invariant, candidate.result, candidate.equality,
                                   candidate.scope_kind)
    return RuleOutcome(bounds.guarantee, bounds.upper.verdicts, {**bounds.upper.values, "messages": [bounds.message]})


__getattr__ = module_getattr(__name__, {"EQUAL": "FIXED_POINT"}, since="v0.7.0", until="v0.8.0")
