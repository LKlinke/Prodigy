"""
What the proof rules for loops share (``docs/source/loop-rules.md`` §4): the result of a rule, the approximated
body, the obligations on generating functions, the series identity and the two conditions on ``observe``.

**The result.** A rule returns :class:`RuleResult`: a :class:`~prodigy.analysis.loops.api.Guarantee` and the
:class:`Evidence` for it, the obligations with their verdicts and reasons. A rule does not raise because something
is not proven; it returns ``Guarantee(UNKNOWN)`` and names the obligation that failed. It raises only if it does not
apply to the loop (``observe``, a fragment it does not cover).

**The approximated body.** A rule runs the operator in a ``sub_analysis``. Inner loops may then be approximated, and
the scope's kind says how. An over-approximated body (Ψ' ⪰ Ψ) keeps the upper rules sound and breaks the lower ones;
an under-approximated body (Ψ' ⪯ Ψ) does the opposite. :func:`body_allows` is that table, in one place.

**``observe``.** There are two conditions. Before the loop (:func:`require_unconditioned`): Ψ is defined on the
violation-free part, so the EVT rules need no violation mass on entry; ``LoopStrategy.requires_unconditioned`` is
the GUI's flag for it. In the body (:func:`require_no_observe_in_body`): lower induction does not separate
conditioning from non-termination. ``kleene`` needs neither, since it carries the violation mass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sympy

from prodigy.language import ObserveInstr, WhileInstr

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.api import Bound, Guarantee, LoopTask
from prodigy.analysis.loops.common import InvariantLike, UnsupportedLoopError
from prodigy.analysis.loops.invariants.bounds.fragment import contains
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import SynthesisStrategies
from prodigy.analysis.loops.invariants.exact.series_identity import formal_loop
from prodigy.distribution import Distribution
from prodigy.distribution.equality import sympify_distribution
from prodigy.distribution.pgf.rules.obligations import ClosedForm, decide_finite_mass, decide_nonneg
from prodigy.distribution.pgf.rules.unit_polydisc import converges_on_unit_polydisc
from prodigy.distribution.values import PositivityRule

KLEENE = "kleene"
PARK = "park"
LOWER_INDUCTION = "lower_induction"
EXACT_FIXED_POINT = "exact_fixed_point"


@dataclass(frozen=True)
class Obligation:
    """One obligation of a rule and its three-valued verdict: ``True`` proven, ``False`` refuted (with a witness in
    the rule's data), ``None`` undecided. ``reason`` says how the verdict was reached."""
    name: str
    verdict: Optional[bool]
    reason: str = ""


@dataclass
class Evidence:
    """Why a rule gives its guarantee: the obligations in the order the rule decided them, the messages for the
    user, and ``data``, the values the rule computed on the way (a mass, a gap, a witness) for the certificate."""
    obligations: List[Obligation] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)
    data: Dict[str, Any] = field(default_factory=dict)
    """Heterogeneous values for a JSON certificate (``Any`` is correct here)."""

    def add(self, name: str, verdict: Optional[bool], reason: str = "") -> Optional[bool]:
        """Records an obligation and returns its verdict."""
        self.obligations.append(Obligation(name, verdict, reason))
        return verdict

    @property
    def failed(self) -> Optional[Obligation]:
        """The first obligation that is not proven, or ``None``."""
        return next((o for o in self.obligations if o.verdict is not True), None)


@dataclass
class RuleResult:
    """The guarantee a rule proves for a candidate, and its evidence."""
    guarantee: Guarantee
    evidence: Evidence


_SOUND_BODIES = {
    PARK: (Bound.EXACT, Bound.UPPER),
    EXACT_FIXED_POINT: (Bound.EXACT,),
    LOWER_INDUCTION: (Bound.EXACT, Bound.LOWER),
    KLEENE: (Bound.EXACT, Bound.LOWER),
}


def body_allows(rule: str, scope_kind: str) -> bool:
    """Whether ``rule`` stays sound when the body was analysed with the guarantee ``scope_kind``.

    An over-approximated body Ψ' ⪰ Ψ with Ψ'(I) ⪯ I gives Ψ(I) ⪯ I, so Park still applies; a lower bound from Ψ'
    (iterates, a sub-invariant) need not be one of Ψ. An under-approximated body Ψ' ⪯ Ψ is the mirror image. The
    exact fixed point needs both directions, so it needs an exact body; with an over-approximated one it falls back
    to Park."""
    return scope_kind in _SOUND_BODIES[rule]


def require_unconditioned(task: LoopTask) -> None:
    """The condition on ``observe`` *before* the loop: the EVT operator Ψ is defined on the violation-free part, so
    the EVT rules need the violation mass on entry to be zero."""
    if not task.error_prob.is_zero_dist():
        raise UnsupportedLoopError(
            "Currently EVT reasoning does not support conditioning: the strategy "
            f"'{task.strategy.title}' cannot be used after an observe statement.")


def require_no_observe_in_body(loop: WhileInstr) -> None:
    """The condition on ``observe`` *in the body*, for lower induction: the mass a sub-invariant misses is mass that
    has not terminated yet, and an ``observe`` in the body would hide conditioned-away mass in it as well."""
    if contains(loop.body, ObserveInstr):
        raise VerificationError("observe in the loop body is not supported by lower induction: conditioning has to be "
                                "distinguished from non-termination, which this mode does not do yet.")


def as_exact(value: Any) -> Any:
    """A mass from the lower-bound package (a fraction, a float or ``inf``) as SymPy; ``None`` for ``inf`` and for
    ``None``."""
    if value is None or value == float("inf"):
        return None
    if isinstance(value, Fraction):
        return sympy.Rational(value.numerator, value.denominator)
    return sympy.nsimplify(value)


def closed_form(invariant: InvariantLike) -> ClosedForm:
    """``invariant`` as the obligations read it; a distribution as its text and the engine's own expression, in
    which the variables are symbols also when they are named like a function (``sum``, #321)."""
    if isinstance(invariant, Distribution):
        return ClosedForm.of(str(invariant), sympify_distribution(invariant))
    return ClosedForm.of(invariant)


def finite_mass(invariant: InvariantLike, variables: Sequence[str]) -> Tuple[Optional[bool], Optional[sympy.Expr]]:
    """The obligation ``finite_mass(I)`` for a generating function I with non-negative coefficients
    (:func:`~prodigy.distribution.pgf.rules.obligations.decide_finite_mass`): the verdict and ``|I|`` if it is
    finite; (None, None) when this cannot be decided (parameters, other forms)."""
    try:
        verdict, mass = decide_finite_mass(closed_form(invariant), variables)
    except Exception:  # pylint: disable=broad-except
        return None, None
    return verdict.value, mass


def nonneg(config: ForwardAnalysisConfig, variables: Sequence[str], invariant: InvariantLike) -> Optional[bool]:
    """The obligation ``nonneg(I)``: the chain of :func:`~prodigy.distribution.pgf.rules.obligations.decide_nonneg`,
    with the positivity rule of the synthesis strategy as its last rule."""
    try:
        rule: Optional[PositivityRule] = SynthesisStrategies.from_config(config, variables).positivity_heuristics
    except Exception:  # pylint: disable=broad-except
        rule = None
    try:
        return decide_nonneg(closed_form(invariant), [str(v) for v in variables], rule=rule).value
    except Exception:  # pylint: disable=broad-except
        return None


def series_identity(invariant: Distribution, variables: Sequence[str], loop: WhileInstr,
                    finite: Optional[bool]) -> Optional[str]:
    """Why the fixed-point equation of the non-negative closed form I also holds for its power series, or None
    (#276; the criteria and their proofs are in :mod:`prodigy.analysis.loops.invariants.exact.series_identity`).
    Park's lemma needs it for every candidate whose series may diverge; finite mass is one reason."""
    if finite is True:
        return "finite mass"
    if converges_on_unit_polydisc(str(invariant), variables) is True:
        return "converges on the open unit polydisc"
    if formal_loop(loop, variables):
        return "formal loop body"
    return None


def exit_part_converges(result: Distribution, variables: Sequence[str]) -> bool:
    """Whether the closed form of the terminating part ⟨I⟩_¬B (non-negative coefficients) gives the values of its
    series where queries evaluate it, at 1: with finite mass, or converging on the open unit polydisc (by Abel's
    theorem, a finite value of the closed form at 1 is then the sum of the series). With a formal loop body as the
    reason for the series identity, Park bounds the coefficients of ⟨I⟩_¬B, but not its value at 1 (#393)."""
    return finite_mass(str(result), list(variables))[0] is True \
        or converges_on_unit_polydisc(str(result), variables) is True
