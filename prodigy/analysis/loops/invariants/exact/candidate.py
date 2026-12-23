"""
A candidate for an occupation invariant as a generating function: what is decided on its formula before a proof rule
applies. It may have parameters to solve for, and coefficients of any sign. Its fixed-point equation can refute it
although its sign is not known, and is decided first, because it is cheap; :func:`candidate_measure` then makes it a
measure, on which the rules work (:mod:`prodigy.analysis.loops.rules.common`).
"""
from __future__ import annotations

from typing import Optional, Sequence

from prodigy.language import WhileInstr

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import Frame
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import SynthesisStrategies
from prodigy.analysis.loops.rules.operators import occupation_time_step
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import Conversion, GFMeasure, Measure, function_of
from prodigy.distribution.values import PositivityRule, Undecided, Verdict


def step_of_candidate(frame: Frame, loop: WhileInstr, distribution: Measure, invariant: GeneratingFunction
                      ) -> GeneratingFunction:
    """Ψ(I) on the input ``distribution`` of the loop for a candidate I that is not known to be a measure: to solve for
    its parameters, and to refute it by its equation although its sign is not proven."""
    start = function_of(distribution, "the check of a generating function as an invariant")
    return occupation_time_step(frame, loop, start, invariant, start.zero())


def is_occupation_time_fixed_point(frame: Frame, loop: WhileInstr, distribution: Measure,
                                   invariant: GeneratingFunction, image: Optional[GeneratingFunction] = None
                                   ) -> Verdict[object]:
    """The premise I = Ψ(I) for ``invariant``: proven, refuted with a witness, or undecided
    (:meth:`~prodigy.distribution.Distribution.is_equal`). ``image`` is Ψ(I) if the caller computed it already (to
    solve for parameters); otherwise it is computed here. Parameter values found by a solver are only proposals; an
    invariant with these values substituted has to pass this check."""
    if image is None:
        image = step_of_candidate(frame, loop, distribution, invariant)
    return invariant.is_equal(image)


def candidate_measure(config: ForwardAnalysisConfig, variables: Sequence[str], invariant: GeneratingFunction
                      ) -> Conversion:
    """The candidate I as a measure, or why it is none: the premise ``non_negative(I)``, decided by the conversion
    (:meth:`~prodigy.distribution.measure.GFMeasure.from_function`) with the positivity rule of the synthesis strategy
    as the last rule of its chain. This runs a proof and may take time."""
    try:
        rule: Optional[PositivityRule] = SynthesisStrategies.from_config(config, variables).positivity_heuristics
    except Exception:  # pylint: disable=broad-except
        rule = None
    try:
        return GFMeasure.from_function(invariant, rule)
    except Exception as exc:  # pylint: disable=broad-except
        return Undecided(f"the sign could not be decided: {exc}")
