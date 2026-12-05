"""
The rule ``kleene`` (``docs/source/loop-rules.md`` §4): the Kleene iteration of the EVT operator Ψ_g from 0.

**Theorem.** ⟨Ψ_g^N(0)⟩_¬G ⪯ ⟦while (G) { B }⟧(g) for every N, and the mass that is still inside the loop bounds what
is missing. No side conditions: also with ``observe`` in the body, since the violation mass is carried along.

**Guarantee.** A lower bound whose residual is the mass inside the loop; exact if that part is provably 0, or if an
iteration reaches a fixed point (:func:`_fixed_point`, #508). If inner loops of the body were over-approximated, the
iterates are no lower bound, and the result has no guarantee (:func:`~prodigy.analysis.loops.rules.common.body_allows`).

The iteration has two representations of the same iterates (:mod:`~prodigy.analysis.loops.rules.operators`):

* :class:`Iteration` (**I**), the exit-part form: the part inside the loop, the part that has left it and the
  violation mass. ``unroll`` and ``mass_threshold`` use it with their stopping policies (N steps; a captured mass);
* :class:`VisitingTimes`, Ψ_g^N(0) itself, the expected visiting times that ``evt_iterate`` shows.

:func:`iterate` is the one loop over both; the strategies choose the stopping policy and the presentation
(:class:`Hooks`), and the guarantee comes from :func:`kleene_guarantee`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, Optional, Protocol, TypeVar

import sympy

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.loops.common import _mass
from prodigy.analysis.loops.rules.common import KLEENE, Evidence, RuleResult, body_allows
from prodigy.analysis.loops.rules.operators import evt_operator, exit_part, loop_step
from prodigy.distribution import Distribution
from prodigy.distribution.distribution import NonFiniteMarginalError


def _finite_mass(dist: Distribution) -> Optional[sympy.Expr]:
    """The mass of ``dist`` if it is proven to be a finite number, otherwise ``None``."""
    try:
        mass = _mass(dist)
    except NonFiniteMarginalError:
        return None
    return mass if mass.is_number and mass.is_finite else None


def remaining_mass(inside: Distribution) -> sympy.Expr:
    """The mass still inside the loop, the residual of the lower bound. A distribution whose marginal is not finite
    (the test distribution of the second-order check has infinite mass by design, #403; SymPy computes ``oo``
    there) gives ``oo``: an unbounded residual keeps the lower bound sound."""
    try:
        return _mass(inside)
    except NonFiniteMarginalError:
        return sympy.oo


def _fixed_point(sat_part: Distribution, error_before: Distribution, iterated_sat: Distribution,
                 iterated_non_sat: Distribution, error_after: Distribution) -> bool:
    """
    Whether one iteration of the body maps the mass inside the loop, ``sat_part``, to itself: nothing leaves the
    loop (``iterated_non_sat`` is provably zero), the part that stays is ``sat_part`` again, and no mass is lost to
    an observation (the violation mass is unchanged). Then the unrolling is exact as it stands, and the mass of
    ``sat_part`` stays inside the loop forever (#508).

    The stop is only an early exit, so it asks the engine's own comparison (``is_equal(…, engine_only=True)``, cheap
    and incomplete; the ``==`` of every engine before v0.7.0): "not shown equal" is sound here, the unrolling just
    continues. The full ``is_equal`` would run a SymPy cancellation in every step that is not a fixed point, which
    made the unrolling on GiNaC several times slower (a regression of #575).

    Soundness. ``is_zero`` and ``is_equal`` are proven only with a proof, on both engines. The analysis of the body
    is a function of its input, so the next iteration has the same input as this one and, by induction, every later
    iteration adds zero to the exit part and zero to the violation mass: the current exit part and violation mass
    are the limit of the unrolling. The violation mass must be compared as well: a body may keep the mass inside
    the loop but lose some to ``observe`` in every iteration (on the infinite-mass test distribution of the
    second-order check, ``while (true) { if (x == 0) { observe(false); } else { x = x - 1; } }`` maps the uniform
    weight on all ``x`` to itself). The mass of ``sat_part`` must also be a proven finite number. Then the argument
    holds also if the body itself is only approximated (an inner loop with a bound): a lower bound L of the body's
    exact semantics T that keeps all of the finite mass (L(s) = s, nothing exits, nothing violated) leaves T no mass
    to add, so T(s) = L(s) on this input; an upper bound U with U(s) = s and nothing exiting gives T no exit mass in
    any later iteration. The guarantee of the body itself is booked by its own loops (``Bound.combine``).
    """
    if not (iterated_non_sat.is_zero().proven and iterated_sat.is_equal(sat_part, engine_only=True).proven
            and error_after.is_equal(error_before, engine_only=True).proven):
        return False
    return _finite_mass(sat_part) is not None


@dataclass
class Iteration:
    """The Kleene iteration in exit-part form (**I**): after ``iterations`` steps, ``inside`` is the part of the state
    still in the loop, ``terminated`` the sum of the parts that have left it, and ``error`` the violation mass.
    ``fixpoint`` is set when a step reaches a fixed point (:func:`_fixed_point`); the state is then the limit."""

    inside: Distribution
    terminated: Distribution
    error: Distribution
    iterations: int = 0
    fixpoint: bool = False

    @staticmethod
    def start(loop: WhileInstr, state: ProgramState) -> "Iteration":
        """The iteration before the first step: the input split by the guard."""
        inside = state.dist.filter(loop.cond)
        return Iteration(inside, state.dist - inside, state.error)

    @property
    def captured(self) -> Distribution:
        """What has left the loop or was conditioned away."""
        return self.terminated + self.error

    def step(self, frame: Frame, loop: WhileInstr) -> None:
        """One step: the body on the part inside the loop. A step that reaches a fixed point leaves the state as it
        is and sets :attr:`fixpoint`."""
        stays, exits, error_after = loop_step(frame, loop, self.inside, self.error)
        self.iterations += 1
        if _fixed_point(self.inside, self.error, stays, exits, error_after):
            self.fixpoint = True
            return
        self.error = error_after
        self.terminated += exits
        self.inside = stays


    @property
    def finished(self) -> bool:
        """Whether later steps add nothing: a fixed point, or no mass inside the loop."""
        return self.fixpoint or self.inside.is_zero().proven


@dataclass
class VisitingTimes:
    """The Kleene iteration as Ψ_g^N(0) itself, the expected visiting times of the loop head within N iterations."""

    start: Distribution
    """The input g."""
    current: Distribution
    no_violation: Optional[Distribution] = None
    """The zero violation mass of the entry, passed to :func:`~prodigy.analysis.loops.rules.operators.evt_operator`."""
    iterations: int = 0
    fixpoint: bool = False
    """Not detected in this form: the iterates are shown, and the iteration runs its N steps."""

    @staticmethod
    def zero(start: Distribution, no_violation: Optional[Distribution] = None) -> "VisitingTimes":
        """Ψ_g^0(0) = 0, for the input g = ``start`` with the violation mass ``no_violation`` (zero)."""
        return VisitingTimes(start, start * 0, no_violation)

    @property
    def finished(self) -> bool:
        """Never before the stopping policy says so: the iterates are what is shown."""
        return False

    def step(self, frame: Frame, loop: WhileInstr) -> None:
        """One application of Ψ_g."""
        self.current = evt_operator(frame, loop, self.start, self.current, self.no_violation)
        self.iterations += 1

    def terminated(self, loop: WhileInstr) -> Distribution:
        """⟨Ψ_g^N(0)⟩_¬G, the lower bound."""
        return exit_part(self.current, loop.cond)


class KleeneState(Protocol):
    """A representation of the iterates: :class:`Iteration` or :class:`VisitingTimes`."""
    iterations: int
    fixpoint: bool

    @property
    def finished(self) -> bool:
        """Whether later steps add nothing."""

    def step(self, frame: Frame, loop: WhileInstr) -> None:
        """One step of the iteration."""


S = TypeVar("S", bound=KleeneState)


def _nothing(_: KleeneState) -> None:
    pass


@dataclass(frozen=True)
class Hooks(Generic[S]):
    """The presentation of an iteration: what is shown before and after each step (progress, the iterate for the
    step trace)."""
    before_step: Callable[[S], None] = _nothing
    after_step: Callable[[S], None] = _nothing


def iterate(frame: Frame, loop: WhileInstr, state: S, stop: Callable[[S], bool], hooks: "Hooks[S]") -> None:
    """The Kleene iteration, the one loop of the strategies that iterate: steps until the stopping policy ``stop``
    says so (N steps, a captured mass, a cap) or the state is finished. ``hooks.after_step`` is not called after the
    step that reaches a fixed point, which leaves the state unchanged."""
    while not stop(state) and not state.finished:
        hooks.before_step(state)
        state.step(frame, loop)
        if state.fixpoint:
            break
        hooks.after_step(state)


def kleene(frame: Frame, loop: WhileInstr, iteration: Iteration, stop: Callable[[Iteration], bool],
           hooks: Optional["Hooks[Iteration]"] = None) -> RuleResult:
    """:func:`iterate` in exit-part form, then the guarantee for ``iteration.terminated`` (with ``iteration.error``):
    the body runs in the loop's frame, so it is analysed exactly up to the guarantees its own loops book."""
    iterate(frame, loop, iteration, stop, hooks or Hooks())
    return kleene_guarantee(Bound.EXACT, remaining_mass(iteration.inside), iteration.fixpoint)


def kleene_guarantee(scope_kind: str, remaining: sympy.Expr, fixpoint: bool = False) -> RuleResult:
    """The guarantee of the rule for an iterate whose part inside the loop has the mass ``remaining`` (or that is a
    fixed point), with the body analysed with the guarantee ``scope_kind``."""
    evidence = Evidence(data={"remaining": remaining, "fixpoint": fixpoint})
    if not body_allows(KLEENE, scope_kind):
        evidence.add("body", False, "loops inside the body were over-approximated")
        return RuleResult(Guarantee(Bound.UNKNOWN), evidence)
    evidence.add("body", True)
    if fixpoint:
        evidence.add("exact", True, "fixed point")
        return RuleResult(Guarantee(Bound.EXACT), evidence)
    if remaining == 0:
        evidence.add("exact", True, "the part inside the loop has mass 0")
        return RuleResult(Guarantee(Bound.EXACT), evidence)
    evidence.add("exact", None, f"mass {remaining} is still inside the loop")
    return RuleResult(Guarantee(Bound.LOWER, remaining), evidence)
