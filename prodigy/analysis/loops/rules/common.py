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
from fractions import Fraction
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, TypeVar, Union

import sympy

from prodigy.language import WhileInstr
from prodigy.language.fragments import WITHOUT_OBSERVE, outside

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.api import Bound, Guarantee, LoopTask
from prodigy.analysis.loops.common import InvariantLike, UnsupportedLoopError
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import SynthesisStrategies
from prodigy.analysis.loops.invariants.exact.series_identity import formal_loop
from prodigy.distribution import Distribution
from prodigy.distribution.gf.rules.obligations import ClosedForm, decide_finite_mass, decide_nonneg
from prodigy.distribution.gf.rules.unit_polydisc import converges_on_unit_polydisc
from prodigy.distribution.values import PositivityRule, Proven, Undecided, Verdict
from prodigy.util.deprecation import module_getattr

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
    if not task.error_prob.is_literally_zero():
        raise UnsupportedLoopError(
            "Currently occupation-time reasoning does not support conditioning: the strategy "
            f"'{task.strategy.texts.title}' cannot be used after an observe statement.")


def require_no_observe_in_body(loop: WhileInstr) -> None:
    """The condition on ``observe`` *in the body*, for ``lower_bound_by_finite_subinvariant``: the mass a
    subinvariant misses is mass that has not terminated yet, and an ``observe`` in the body would hide
    conditioned-away mass in it as well."""
    if outside(WITHOUT_OBSERVE, loop.body) is not None:
        raise VerificationError("observe in the loop body is not supported by lower_bound_by_finite_subinvariant: "
                                "conditioning has to be distinguished from non-termination, which this mode does not "
                                "do yet.")


def as_exact(value: Any) -> Any:
    """A mass from the lower-bound package (a fraction, a float or ``inf``) as SymPy; ``None`` for ``inf`` and for
    ``None``."""
    if value is None or value == float("inf"):
        return None
    if isinstance(value, Fraction):
        return sympy.Rational(value.numerator, value.denominator)
    return sympy.nsimplify(value)


_W = TypeVar("_W")


def three_valued(verdict: Verdict[_W]) -> Optional[bool]:
    """A verdict as the ``Optional[bool]`` of a JSON certificate (True proven, False refuted, None undecided)."""
    return True if verdict.proven else False if verdict.refuted else None


def finite_mass_verdict(invariant: InvariantLike, variables: Sequence[str]
                        ) -> Tuple[Verdict[object], Optional[sympy.Expr]]:
    """The premise ``finite_mass(I)`` for a generating function I with non-negative coefficients
    (:func:`~prodigy.distribution.gf.rules.obligations.decide_finite_mass`): the verdict and ``|I|`` if it is
    finite; undecided when this cannot be decided (parameters, other forms)."""
    try:
        verdict, mass = decide_finite_mass(ClosedForm.of(invariant), variables)
    except Exception as exc:  # pylint: disable=broad-except
        return Undecided(f"the mass could not be computed: {exc}"), None
    return verdict, mass


def finite_mass(invariant: InvariantLike, variables: Sequence[str]) -> Tuple[Optional[bool], Optional[sympy.Expr]]:
    """:func:`finite_mass_verdict` as the ``Optional[bool]`` of a certificate, with ``|I|`` if it is finite."""
    verdict, mass = finite_mass_verdict(invariant, variables)
    return three_valued(verdict), mass


def non_negative(config: ForwardAnalysisConfig, variables: Sequence[str], invariant: InvariantLike
                 ) -> Verdict[object]:
    """The premise ``non_negative(I)``: the chain of
    :func:`~prodigy.distribution.gf.rules.obligations.decide_nonneg`, with the positivity rule of the synthesis
    strategy as its last rule."""
    try:
        rule: Optional[PositivityRule] = SynthesisStrategies.from_config(config, variables).positivity_heuristics
    except Exception:  # pylint: disable=broad-except
        rule = None
    try:
        return decide_nonneg(ClosedForm.of(invariant), [str(v) for v in variables], rule=rule)
    except Exception as exc:  # pylint: disable=broad-except
        return Undecided(f"the sign could not be decided: {exc}")


def series_identity(invariant: Distribution, variables: Sequence[str], loop: WhileInstr,
                    finite: Optional[bool]) -> Optional[str]:
    """Why the fixed-point equation of the non-negative closed form I also holds for its power series, or None
    (#276; the criteria and their proofs are in :mod:`prodigy.analysis.loops.invariants.exact.series_identity`).
    ``upper_bound_by_superinvariant`` needs it for every candidate whose series may diverge; finite mass is one
    reason."""
    if finite is True:
        return "finite mass"
    if converges_on_unit_polydisc(str(invariant), variables) is True:
        return "converges on the open unit polydisc"
    if formal_loop(loop, variables):
        return "formal loop body"
    return None


FORMAL_LOOP_BODY = "formal loop body"
"""The reason of the series identity that bounds only the coefficients of the exit part (#393)."""


def exit_part_converges(result: Distribution, variables: Sequence[str]) -> bool:
    """Whether the closed form of the terminating part ⟨I⟩_¬G (non-negative coefficients) gives the values of its
    series where queries evaluate it, at 1: with finite mass, or converging on the open unit polydisc (by Abel's
    theorem, a finite value of the closed form at 1 is then the sum of the series). With a formal loop body as the
    reason for the series identity, a superinvariant bounds the coefficients of ⟨I⟩_¬G, but not its value at 1
    (#393)."""
    return finite_mass(str(result), list(variables))[0] is True \
        or converges_on_unit_polydisc(str(result), variables) is True


@dataclass(frozen=True)
class SharedPremises:
    """The premises that ``upper_bound_by_superinvariant`` and ``lower_bound_by_finite_subinvariant`` share for a
    candidate I, decided once (``docs/source/design-measure.md`` §7.3): ``non_negative(I)``, ``finite_mass(I)`` with
    ``|I|``, the series identity, and the guarantee ``scope_kind`` with which the body was analysed."""
    non_negative: Verdict[object]
    finite_mass: Verdict[object]
    mass: Optional[sympy.Expr]
    series_identity: Optional[str]
    scope_kind: str

    @staticmethod
    def decide(config: ForwardAnalysisConfig, variables: Sequence[str], loop: WhileInstr, invariant: Distribution,
               scope_kind: str) -> SharedPremises:
        """Decides the premises in order; the mass and the series identity only for a proven non-negative I."""
        positive = non_negative(config, variables, invariant)
        if not positive.proven:
            undecided = Undecided("not decided: I is not proven non-negative")
            return SharedPremises(positive, undecided, None, None, scope_kind)
        finite, mass = finite_mass_verdict(str(invariant), variables)
        return SharedPremises(positive, finite, mass, series_identity(invariant, variables, loop,
                                                                      three_valued(finite)), scope_kind)

    @property
    def series_verdict(self) -> Verdict[object]:
        """The series identity as a premise: proven with its criterion, else undecided."""
        if self.series_identity is not None:
            return Proven(self.series_identity)
        return Undecided("no criterion applies")


_REMOVED = "was removed in v0.7.0 (#572)"
__getattr__ = module_getattr(__name__, {
    "KLEENE": "LOWER_BOUND_BY_ITERATION",
    "LOWER_INDUCTION": "LOWER_BOUND_BY_FINITE_SUBINVARIANT",
    "PARK": "UPPER_BOUND_BY_SUPERINVARIANT",
}, since="v0.7.0", until="v0.8.0", removed={
    "EXACT_FIXED_POINT": f"EXACT_FIXED_POINT {_REMOVED}: the exact fixed point is the pair of "
                         "upper_bound_by_superinvariant and lower_bound_by_finite_subinvariant",
    "RuleResult": f"RuleResult {_REMOVED}: rules return RuleOutcome(guarantee, verdicts, values)",
    "Evidence": f"Evidence {_REMOVED}: RuleOutcome.verdicts and RuleOutcome.values",
    "Obligation": f"Obligation {_REMOVED}: the premises are Verdicts in RuleOutcome.verdicts",
    "body_allows": f"body_allows {_REMOVED}: the body is a premise of each rule (body_premise)",
    "nonneg": f"nonneg {_REMOVED}: non_negative returns the Verdict",
})
