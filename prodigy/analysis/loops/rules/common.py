"""
What the proof rules for loops share (``docs/source/loop-rules.md`` §4): the outcome of a rule, the premises that a
superinvariant and a finite subinvariant share, the series identity and the two conditions on ``observe``.

**Measures only.** A rule takes measures and asks them questions (``is_less_or_equal``, ``remainder``,
``has_finite_mass``, …); how a measure answers, e.g. by the sign of a difference of generating functions, is a matter of
its representation (:mod:`prodigy.distribution.measure`). A candidate that is a generating function is converted by the
strategy that applies the rule, and what is decided on its formula before (its equation, its parameters) is in
:mod:`prodigy.analysis.loops.invariants.exact.candidate`.

**The outcome.** A rule returns :class:`RuleOutcome`: a :class:`~prodigy.analysis.loops.api.Guarantee`, its premises
as an ordered mapping from their names to their :data:`~prodigy.distribution.Verdict`, and the values it computed on
the way (an exit part, a mass, a gap, a witness) for the result and the certificate. A rule does not raise because
something is not proven; it returns ``Guarantee(UNKNOWN)``, and :attr:`RuleOutcome.failed` names the premise that is
not proven. It raises only if it does not apply to the loop (``observe``, a fragment it does not cover).

**The approximated body.** A rule runs the occupation-time step in a ``sub_analysis``. Inner loops may then be
approximated, and the scope's kind says how. Whether the body was analysed precisely enough is a premise of each rule
(named :data:`BODY`), justified in the rule's docstring: an over-approximated body keeps the upper rules sound and
breaks the lower ones, an under-approximated body the opposite for the iteration. A refutation is about the
approximated step as well: it holds for the step itself only in one direction (:func:`refuted_for_the_step`).

**``observe``.** There are two conditions. Before the loop (:func:`require_unconditioned`): the occupation-time step
is defined on the violation-free part, so the occupation-time rules need no violation mass on entry;
``LoopStrategy.requires_unconditioned`` is the GUI's flag for it. In the body, directly or in a function it calls
(:func:`observe_in_body`): the loop itself adds violation mass, and a rule that concludes something about the
output must say how much, because the output is conditioned on it.

* ``upper_bound_by_superinvariant`` and the pair on a fixed point take it from the candidate I
  (:attr:`SharedPremises.violation`): the violation mass of the loop is V(lfp Ψ), V the violation step
  (:func:`~prodigy.analysis.loops.rules.operators.violation_step`). V is monotone, so lfp Ψ ⪯ I gives V(lfp Ψ) ⪯ V(I).
  With μ ⪯ U for the output and ε ≤ ε_U < 1 for the violation mass, the conditioned output is bounded as well,
  μ/(1 − ε) ⪯ U/(1 − ε_U); that ε_U is below 1 is the premise :data:`VIOLATION`.
* ``lower_bound_by_finite_subinvariant`` does not separate conditioning from non-termination and refuses such a body
  (:func:`require_no_observe_in_body`).
* ``lower_bound_by_iteration`` needs no condition in its exit-part form, which carries the violation mass. The
  iterates of Ψ do not carry it; there it is part of the residual, the mass that has not left the loop.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, TypeVar, Union

from prodigy.language import Expr, NatLitExpr, Program, WhileInstr
from prodigy.language.checks import executed_functions
from prodigy.language.fragments import WITHOUT_OBSERVE, outside
from prodigy.language.numeric import compare

from prodigy.analysis.context import Frame
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.api import Bound, Guarantee, LoopTask
from prodigy.analysis.values import is_non_finite
from prodigy.analysis.loops.invariants.exact.series_identity import formal_loop
from prodigy.analysis.loops.rules.operators import violation_step
from prodigy.distribution.errors import NonFiniteMarginalError, known_convergent_series
from prodigy.distribution.measure import Measure
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import NotRepresentable, Result
from prodigy.distribution.values import NegativeCoefficient, Proven, Refuted, Undecided, Verdict

LOWER_BOUND_BY_ITERATION = "lower_bound_by_iteration"
LOWER_BOUND_BY_FINITE_SUBINVARIANT = "lower_bound_by_finite_subinvariant"
UPPER_BOUND_BY_SUPERINVARIANT = "upper_bound_by_superinvariant"
UPPER_BOUND_BY_SECOND_ORDER_SUPERINVARIANT = "upper_bound_by_second_order_superinvariant"

BODY = "body"
"""The premise of every rule that the loop body was analysed precisely enough for it."""
_W = TypeVar("_W")

NON_NEGATIVE = "non_negative(I)"
FINITE_MASS = "finite_mass(I)"
SERIES_IDENTITY = "series identity"
VIOLATION = "violation mass bounded by I"
"""The premise of the rules on a superinvariant for a body with ``observe`` (module docstring); a body without one
does not have it."""
FIXED_POINT = "equal(I, occupation_time_step(I))"
"""The fixed-point equation of a candidate I, decided by
:func:`~prodigy.analysis.loops.invariants.exact.candidate.is_occupation_time_fixed_point`."""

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


def refuted_for_the_step(verdict: Verdict[_W], scope_kind: str, sound: Tuple[str, ...]) -> Verdict[_W]:
    """``verdict`` on a premise about Ψ that was decided with the body analysed with the guarantee ``scope_kind``: a
    refutation stays one only if that is one of ``sound``. With an approximated body the premise is refuted for
    another step Ψ', and may hold for Ψ; the witness is one for Ψ' only."""
    if verdict.refuted and scope_kind not in sound:
        return Undecided(f"it fails for the approximated body ({scope_kind}), which does not refute it: "
                         f"{verdict.reason}")
    return verdict


def require_unconditioned(task: LoopTask) -> None:
    """The condition on ``observe`` *before* the loop: the occupation-time step is defined on the violation-free
    part, so the occupation-time rules need the violation mass on entry to be zero."""
    task.require_unconditioned()


def observe_in_body(program: Program, loop: WhileInstr) -> Optional[str]:
    """Where a run of the body of ``loop`` can meet an ``observe``: in the body itself, or in a function whose body
    runs as part of it (:func:`~prodigy.language.checks.executed_functions`); ``None`` if nowhere."""
    if outside(WITHOUT_OBSERVE, loop.body) is not None:
        return "the loop body"
    for name in executed_functions(program, loop.body):
        if outside(WITHOUT_OBSERVE, program.functions[name].instructions) is not None:
            return f"the function {name}, which the loop body calls,"
    return None


def require_no_observe_in_body(program: Program, loop: WhileInstr) -> None:
    """The condition on ``observe`` *in the body*, for ``lower_bound_by_finite_subinvariant``: the mass a
    subinvariant misses is mass that has not terminated yet, and an ``observe`` in the body or in a function that it
    calls would hide conditioned-away mass in it as well."""
    where = observe_in_body(program, loop)
    if where is not None:
        raise VerificationError(f"observe in {where} is not supported by lower_bound_by_finite_subinvariant: "
                                "conditioning has to be distinguished from non-termination, which this mode does not "
                                "do yet.")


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


def sign_premise(measure: Measure) -> Verdict[object]:
    """The premise ``non_negative`` of a measure: the proof of the conversion that it comes from, if there is one.
    Undecided for a measure that is not proven to be one
    (:attr:`~prodigy.distribution.measure.Measure.unproven_reason`), so a rule never gives a guarantee for it."""
    if measure.unproven_reason is not None:
        return Undecided(measure.unproven_reason)
    return Proven("a measure has non-negative weights") if measure.proof is None else measure.proof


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
    """Why the premise Ψ(I) ⪯ I (or its equation), decided on the representation of the measure I, also holds for its
    weights, or None (#276; the criteria and their proofs are in
    :mod:`prodigy.analysis.loops.invariants.exact.series_identity`). A closed form can satisfy the equation although its
    series diverges, and then it says nothing about the weights
    (:meth:`~prodigy.distribution.measure.Measure.representation_converges`).
    ``upper_bound_by_superinvariant`` needs it for every candidate; finite mass is one reason."""
    if finite.proven:
        return "finite mass"
    converges = invariant.representation_converges()
    if converges.proven:
        return converges.reason
    if formal_loop(loop, variables):
        return "formal loop body"
    return None


FORMAL_LOOP_BODY = "formal loop body"
"""The reason of the series identity that bounds only the coefficients of the exit part (#393)."""


def exit_part_converges(result: Measure) -> bool:
    """Whether the values that queries compute from the terminating part ⟨I⟩_¬G are sums of its weights: with finite
    mass, or if its representation converges (then a finite value at 1 is the sum of the series, by Abel's theorem).
    With a formal loop body as the reason for the series identity, a superinvariant bounds the weights of ⟨I⟩_¬G, but
    not its value at 1 (#393)."""
    try:
        return result.has_finite_mass().proven or result.representation_converges().proven
    except Exception:  # pylint: disable=broad-except  # only a proof counts
        return False


@dataclass(frozen=True)
class SharedPremises:
    """The premises that ``upper_bound_by_superinvariant`` and ``lower_bound_by_finite_subinvariant`` share for a
    measure I, decided once (``docs/source/design-measure.md`` §7.3): ``finite_mass(I)`` with ``|I|``, the series
    identity, the guarantee ``scope_kind`` with which the body was analysed, and the violation mass V(I)."""
    invariant: Measure
    finite_mass: Verdict[object]
    mass: Optional[Result]
    series_identity: Optional[str]
    scope_kind: str
    violation: Union[None, Measure, Undecided] = None
    """V(I), the mass that violates an ``observe`` of the body when it runs on ⟨I⟩_G, or why it could not be computed;
    ``None`` if the body has no ``observe`` (:func:`observe_in_body`). It is computed on closed forms like Ψ(I), so it
    needs the series identity as well: a body with ``observe`` is no formal one, so I has finite mass or converges on
    the open unit polydisc, and a finite value of V(I) at 1 is the sum of its weights."""

    @staticmethod
    def decide(frame: Frame, invariant: Measure, loop: WhileInstr, scope_kind: str) -> SharedPremises:
        """Decides the mass and the series identity of the measure ``invariant`` for ``loop`` in ``frame``, and
        computes its violation mass if the body has an ``observe``."""
        program = frame.program.program
        finite, mass = finite_mass(invariant)
        identity = series_identity(invariant, [str(v) for v in program.variables], loop, finite)
        premises = SharedPremises(invariant, finite, mass, identity, scope_kind)
        return premises if observe_in_body(program, loop) is None else _with_violation(premises, frame, loop)

    def violation_premise(self, fixed_point: bool) -> Premises:
        """The premise :data:`VIOLATION` for a superinvariant I, empty for a body without ``observe``: V(I) is proven
        below 1, or it is the violation mass of the loop itself.

        The latter holds for a fixed point I = Ψ(I) (``fixed_point``) with finite mass and an exactly analysed body.
        D = I − lfp Ψ ⪰ 0 has finite mass and satisfies D = ⟦B⟧(⟨D⟩_G). The body creates no mass and loses V(D), so
        ``|D| ≤ |⟨D⟩_G| − |V(D)| ≤ |D| − |V(D)|``; hence V(D) = 0, and V(I) = V(lfp Ψ) by linearity."""
        if self.violation is None:
            return {}
        if isinstance(self.violation, Undecided):
            return {VIOLATION: self.violation}
        if fixed_point and self.finite_mass.proven and self.scope_kind == Bound.EXACT:
            return {VIOLATION: Proven("the violation mass of a fixed point with finite mass is that of the loop")}
        finite, mass = finite_mass(self.violation)
        if mass is None or isinstance(mass, NotRepresentable):
            return {VIOLATION: Undecided(f"the violation mass of I is not proven finite ({finite.reason})")}
        shown = print_result(mass).text
        if compare(mass, NatLitExpr(1)) == -1:
            return {VIOLATION: Proven(f"the violation mass of I is {shown}")}
        return {VIOLATION: Undecided(f"the violation mass of I is {shown}, not proven below 1")}

    @property
    def non_negative(self) -> Verdict[object]:
        """The premise ``non_negative(I)`` (:func:`sign_premise`)."""
        return sign_premise(self.invariant)

    @property
    def series_verdict(self) -> Verdict[object]:
        """The series identity as a premise: proven with its criterion, else undecided."""
        if self.series_identity is not None:
            return Proven(self.series_identity)
        return Undecided("no criterion applies")


def _with_violation(premises: SharedPremises, frame: Frame, loop: WhileInstr) -> SharedPremises:
    """``premises`` with the violation mass V(I). The body runs once more, now on the measure; the guarantee of this
    run counts as well."""
    try:
        # with finite mass every part of I is a sum that converges at 1; otherwise each step needs a proof (#393)
        with frame.context.sub_analysis("violation mass of an occupation invariant") as scope, \
                known_convergent_series(premises.finite_mass.proven):
            violation = violation_step(frame, loop, premises.invariant)
    except Exception as exc:  # pylint: disable=broad-except  # no violation mass, no guarantee
        return replace(premises, violation=Undecided(f"the violation mass of I could not be computed: {exc}"))
    return replace(premises, violation=violation, scope_kind=Bound.combine(premises.scope_kind, scope.kind))
