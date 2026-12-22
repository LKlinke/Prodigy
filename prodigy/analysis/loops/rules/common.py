"""
What the proof rules for loops share (``docs/source/loop-rules.md`` §4): the outcome of a rule, the premises that a
superinvariant and a finite subinvariant share, the series identity and the two conditions on ``observe``.

**The outcome.** A rule returns :class:`RuleOutcome`: a :class:`~prodigy.analysis.loops.api.Guarantee`, its premises
as an ordered mapping from their names to their :data:`~prodigy.distribution.Verdict`, and the values it computed on
the way (an exit part, a mass, a gap, a witness) for the result and the certificate. A rule does not raise because
something is not proven; it returns ``Guarantee(UNKNOWN)``, and :attr:`RuleOutcome.failed` names the premise that is
not proven. It raises only if it does not apply to the loop (``observe``, a fragment it does not cover).

**The approximated body.** A rule runs the occupation-time step in a ``sub_analysis``. Inner loops may then be
approximated, and the scope's kind says how. Whether the body was analysed precisely enough is a premise of each rule
(named :data:`BODY`), justified in the rule's docstring: an over-approximated body keeps the upper rules sound and
breaks the lower ones, an under-approximated body the opposite for the iteration.

**``observe``.** There are two conditions. Before the loop (:func:`require_unconditioned`): the occupation-time step
is defined on the violation-free part, so the occupation-time rules need no violation mass on entry;
``LoopStrategy.requires_unconditioned`` is the GUI's flag for it. In the body (:func:`require_no_observe_in_body`):
``lower_bound_by_finite_subinvariant`` does not separate conditioning from non-termination.
``lower_bound_by_iteration`` needs neither, since it carries the violation mass.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, TypeVar, Union

from prodigy.language import Expr, WhileInstr
from prodigy.language.fragments import WITHOUT_OBSERVE, outside

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.api import Bound, Guarantee, LoopTask
from prodigy.analysis.values import is_non_finite
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import SynthesisStrategies
from prodigy.analysis.loops.invariants.exact.series_identity import formal_loop
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.errors import NonFiniteMarginalError
from prodigy.distribution.measure import Conversion, GFMeasure, Measure, sign_verdict
from prodigy.distribution.result import NotRepresentable, Result
from prodigy.distribution.values import (NegativeCoefficient, PositivityRule, Proven, Refuted, Undecided,
                                         Verdict)

LOWER_BOUND_BY_ITERATION = "lower_bound_by_iteration"
LOWER_BOUND_BY_FINITE_SUBINVARIANT = "lower_bound_by_finite_subinvariant"
UPPER_BOUND_BY_SUPERINVARIANT = "upper_bound_by_superinvariant"
UPPER_BOUND_BY_SECOND_ORDER_SUPERINVARIANT = "upper_bound_by_second_order_superinvariant"

BODY = "body"
"""The premise of every rule that the loop body was analysed precisely enough for it."""
NON_NEGATIVE = "non_negative(I)"
FINITE_MASS = "finite_mass(I)"
SERIES_IDENTITY = "series identity"
FIXED_POINT = "equal(I, occupation_time_step(I))"
"""The fixed-point equation of a candidate I, decided by
:func:`~prodigy.analysis.loops.rules.operators.is_occupation_time_fixed_point`."""

Premises = Dict[str, Verdict[object]]
"""The premises of a rule in the order it decided them, by name."""
Values = Dict[str, Any]
"""What a rule computed on the way, for the result and a JSON certificate (heterogeneous values: ``Any`` is correct
here)."""


@dataclass(frozen=True)
class RuleOutcome:
    """The guarantee a rule proves for a candidate, the premises it decided (proven, refuted with a witness, or
    undecided, each with its reason) and the values it computed."""
    guarantee: Guarantee
    verdicts: Premises
    values: Values

    @staticmethod
    def if_proven(verdicts: Premises, offered: Union[Guarantee, Callable[[], Guarantee]],
                  values: Optional[Values] = None) -> RuleOutcome:
        """The outcome of a rule that concludes ``offered`` from ``verdicts``: the offered guarantee if every
        premise is proven, else ``Guarantee(UNKNOWN)``. ``offered`` may be a function, called only if every premise
        is proven (a residual that is costly to compute)."""
        if any(not verdict.proven for verdict in verdicts.values()):
            return RuleOutcome(Guarantee(Bound.UNKNOWN), verdicts, dict(values or {}))
        return RuleOutcome(offered() if callable(offered) else offered, verdicts, dict(values or {}))

    @property
    def failed(self) -> Optional[str]:
        """The name of the first premise that is not proven, or ``None``."""
        return next((name for name, verdict in self.verdicts.items() if not verdict.proven), None)

    @property
    def reason(self) -> str:
        """Why there is no guarantee: the first premise that is not proven and its reason; empty if all are."""
        name = self.failed
        if name is None:
            return ""
        verdict = self.verdicts[name]
        status = "refuted" if verdict.refuted else "not proven"
        return f"{name} is {status}" + (f": {verdict.reason}" if verdict.reason else "")


def body_premise(scope_kind: str, sound: Tuple[str, ...]) -> Verdict[object]:
    """The premise :data:`BODY` of a rule that stays sound when the body was analysed with one of the guarantees
    ``sound``: proven if ``scope_kind`` is one of them, else undecided (an approximated body refutes nothing)."""
    reason = f"the body was analysed with the guarantee {scope_kind}"
    return Proven(reason) if scope_kind in sound else Undecided(reason)


def require_unconditioned(task: LoopTask) -> None:
    """The condition on ``observe`` *before* the loop: the occupation-time step is defined on the violation-free
    part, so the occupation-time rules need the violation mass on entry to be zero."""
    task.require_unconditioned()


def require_no_observe_in_body(loop: WhileInstr) -> None:
    """The condition on ``observe`` *in the body*, for ``lower_bound_by_finite_subinvariant``: the mass a
    subinvariant misses is mass that has not terminated yet, and an ``observe`` in the body would hide
    conditioned-away mass in it as well."""
    if outside(WITHOUT_OBSERVE, loop.body) is not None:
        raise VerificationError("observe in the loop body is not supported by lower_bound_by_finite_subinvariant: "
                                "conditioning has to be distinguished from non-termination, which this mode does not "
                                "do yet.")


_W = TypeVar("_W")


def three_valued(verdict: Verdict[_W]) -> Optional[bool]:
    """A verdict as the ``Optional[bool]`` of a JSON certificate (True proven, False refuted, None undecided)."""
    return True if verdict.proven else False if verdict.refuted else None


def negative_coefficient(verdict: Verdict[_W]) -> Dict[str, Any]:
    """The first negative coefficient of a refuted sign premise for the ``details`` of an error (``coefficient``, and
    the state ``at`` as a mapping from variables to values); empty if the rule that refuted it found none."""
    witness = verdict.witness if isinstance(verdict, Refuted) else None
    if not isinstance(witness, NegativeCoefficient) or witness.state is None:
        return {}
    return {"coefficient": witness.coefficient, "at": witness.state}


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


def finite_mass(measure: Measure) -> Tuple[Verdict[object], Optional[Result]]:
    """The premise ``finite_mass`` of a measure (:meth:`~prodigy.distribution.measure.Measure.has_finite_mass`), and its
    mass (:meth:`~prodigy.distribution.measure.Measure.mass`) if the premise is proven; undecided when this cannot be
    decided (parameters, other forms)."""
    try:
        verdict = measure.has_finite_mass()
        return verdict, measure.mass() if verdict.proven else None
    except Exception as exc:  # pylint: disable=broad-except
        return Undecided(f"the mass could not be computed: {exc}"), None


def missing_mass(entered: Measure, part: Measure) -> Optional[Expr]:
    """``|entered| - |part|``, the mass of ``entered`` that ``part`` does not account for
    (:meth:`~prodigy.distribution.measure.Measure.mass_difference`); ``None`` if the mass of ``entered`` is not a finite
    number (then the difference says nothing) or the difference cannot be computed."""
    try:
        mass = entered.mass()
        if isinstance(mass, NotRepresentable) or is_non_finite(mass):
            return None
        missing = entered.mass_difference(part)
    except NonFiniteMarginalError:
        return None
    return None if isinstance(missing, NotRepresentable) or is_non_finite(missing) else missing


def series_identity(invariant: Measure, variables: Sequence[str], loop: WhileInstr,
                    finite: Verdict[object]) -> Optional[str]:
    """Why the premise Ψ(I) ⪯ I (or its equation), decided on closed forms, also holds for the weights of the measure I,
    or None (#276; the criteria and their proofs are in
    :mod:`prodigy.analysis.loops.invariants.exact.series_identity`).

    The premise is about the representation, not about the measure: a closed form can satisfy the equation although its
    series diverges, and then it says nothing about the weights. A measure that is not held as a generating function has
    no closed form, its premises are decided on the weights, and this holds by itself.
    ``upper_bound_by_superinvariant`` needs it for every candidate whose series may diverge; finite mass is one
    reason."""
    if finite.proven:
        return "finite mass"
    function = invariant.generating_function
    if function is None:
        return "no closed form"
    if function.converges_on_unit_polydisc().proven:
        return "converges on the open unit polydisc"
    if formal_loop(loop, variables):
        return "formal loop body"
    return None


FORMAL_LOOP_BODY = "formal loop body"
"""The reason of the series identity that bounds only the coefficients of the exit part (#393)."""


def exit_part_converges(result: Measure) -> bool:
    """Whether the closed form of the terminating part ⟨I⟩_¬G gives the values of its
    series where queries evaluate it, at 1: with finite mass, or converging on the open unit polydisc (by Abel's
    theorem, a finite value of the closed form at 1 is then the sum of the series). With a formal loop body as the
    reason for the series identity, a superinvariant bounds the coefficients of ⟨I⟩_¬G, but not its value at 1
    (#393). Without a closed form there is nothing to prove, as in :func:`series_identity`."""
    function = result.generating_function
    try:
        return function is None or result.has_finite_mass().proven or function.converges_on_unit_polydisc().proven
    except Exception:  # pylint: disable=broad-except  # only a proof counts
        return False


@dataclass(frozen=True)
class SharedPremises:
    """The premises that ``upper_bound_by_superinvariant`` and ``lower_bound_by_finite_subinvariant`` share for a
    candidate I, decided once (``docs/source/design-measure.md`` §7.3): ``non_negative(I)``, i.e. I as a measure,
    ``finite_mass(I)`` with ``|I|``, the series identity, and the guarantee ``scope_kind`` with which the body was
    analysed. The rules take the measure from here (:attr:`measure`), so a bound cannot be built from an I whose sign is
    not proven."""
    candidate: Conversion
    finite_mass: Verdict[object]
    mass: Optional[Result]
    series_identity: Optional[str]
    scope_kind: str

    @staticmethod
    def decide(candidate: Conversion, variables: Sequence[str], loop: WhileInstr, scope_kind: str) -> SharedPremises:
        """Decides the premises on the answer of :func:`candidate_measure`: the mass and the series identity only for a
        measure."""
        if not isinstance(candidate, Measure):
            undecided = Undecided("not decided: I is not proven non-negative")
            return SharedPremises(candidate, undecided, None, None, scope_kind)
        finite, mass = finite_mass(candidate)
        return SharedPremises(candidate, finite, mass, series_identity(candidate, variables, loop, finite), scope_kind)

    @property
    def measure(self) -> Optional[Measure]:
        """The candidate I as a measure, or ``None`` if it is not proven to be one."""
        return self.candidate if isinstance(self.candidate, Measure) else None

    @property
    def non_negative(self) -> Verdict[object]:
        """The premise ``non_negative(I)``: the proof of the measure, or why I is none."""
        return sign_verdict(self.candidate)

    @property
    def series_verdict(self) -> Verdict[object]:
        """The series identity as a premise: proven with its criterion, else undecided."""
        if self.series_identity is not None:
            return Proven(self.series_identity)
        return Undecided("no criterion applies")
