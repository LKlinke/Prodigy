"""
A candidate for an occupation invariant as a generating function: what may be said about its formula before it is proven
to be a measure. It may have parameters to solve for, and coefficients of any sign.

**One exception to "statements run on measures".** To find the parameters of a template, and to refute a candidate that
is not proven to be a measure, the loop body has to run on the formula. :func:`step_of_candidate` is the only function
that does this, and it is used for these two purposes only: a candidate without parameters to solve is converted to a
measure first, and then the rules run the body on the measure
(:func:`~prodigy.analysis.loops.invariants.exact.fixed_point.bounds_of_fixed_point`). It runs the body on ⟨I⟩_guard as
if I were a measure (:func:`~prodigy.distribution.measure.as_unproven_measure`) and gives a generating function back,
so what comes out proposes or refutes and never proves:

* *A proposal* needs no justification: the rules check each instance. A solution of I = Ψ(I) is one.
* *A refutation* holds whatever the sign of I is, if the body was analysed exactly. The computation reads only the
  formula of I. Either I is no measure, and then it is not the occupation times of the loop, or it is one, and then
  this was a run on a measure and I ≠ Ψ(I), while the occupation times satisfy the equation
  (:meth:`CandidateStep.equation`).
* *A guarantee* comes from the rules only. They take the measure that :func:`candidate_measure` proves I to be and run
  the body themselves (:mod:`prodigy.analysis.loops.invariants.exact.fixed_point`).

Whether this exception shows a missing concept (a template is no measure, but a family of formulas) is tracked in #635.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from prodigy.language import WhileInstr

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import Frame
from prodigy.analysis.loops.api import Bound
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import SynthesisStrategies
from prodigy.analysis.loops.rules.common import refuted_for_the_step
from prodigy.analysis.loops.rules.operators import occupation_time_step
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import Conversion, GFMeasure, Measure, as_unproven_measure, function_of
from prodigy.distribution.values import PositivityRule, Undecided, Verdict


@dataclass(frozen=True)
class CandidateStep:
    """The occupation-time step of a candidate I, computed on its formula as if I were a measure."""

    candidate: GeneratingFunction
    image: GeneratingFunction
    """Ψ(I)."""
    body: str
    """The guarantee with which the body was analysed, a :class:`~prodigy.analysis.loops.api.Bound`."""

    def equation(self) -> Verdict[object]:
        """Whether I = Ψ(I) (:meth:`~prodigy.distribution.Distribution.is_equal`). ``Refuted`` refutes I as the
        occupation times of the loop (module docstring), so it needs an exactly analysed body; a difference to an
        approximated step leaves the equation undecided. ``Proven`` is about the formula, and no premise of a rule."""
        return refuted_for_the_step(self.candidate.is_equal(self.image), self.body, (Bound.EXACT,))

    def difference(self) -> str:
        """Ψ(I) − I, for a message."""
        return str(self.image - self.candidate)


def step_of_candidate(frame: Frame, loop: WhileInstr, distribution: Measure, invariant: GeneratingFunction
                      ) -> CandidateStep:
    """Ψ(I) on the input ``distribution`` of the loop for a candidate I that is not known to be a measure: the one place
    where a generating function goes through a loop body (module docstring)."""
    assumed = as_unproven_measure(invariant, "a candidate for a loop invariant is not known to be a measure")
    step = occupation_time_step(frame, loop, distribution, assumed)
    return CandidateStep(invariant, function_of(step.image, "the check of a generating function as an invariant"),
                         step.body)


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
