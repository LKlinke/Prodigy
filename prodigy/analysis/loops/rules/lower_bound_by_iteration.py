"""
The rule ``lower_bound_by_iteration`` (``docs/source/loop-rules.md`` §4): iterating the loop, or the occupation-time
step Ψ_g, from 0 (the iterates of Kleene's fixed-point theorem).

**Theorem.** ⟨Ψ_g^N(0)⟩_¬G ⪯ ⟦while (G) { B }⟧(g) for every N, and the mass that is still inside the loop bounds what
is missing. No side conditions: also with ``observe`` in the body, since the violation mass is carried along.

**Premise on the body.** The iterates are a lower bound if the body was analysed exactly or under-approximated
(Ψ' ⪯ Ψ gives Ψ'^N(0) ⪯ Ψ^N(0) ⪯ lfp Ψ by monotonicity); with an over-approximated body they need not be one, and the
premise :data:`~prodigy.analysis.loops.rules.common.BODY` is undecided.

**Guarantee.** A lower bound whose residual is the mass inside the loop; exact if that part is provably 0, or if an
iteration reaches a fixed point (:func:`_fixed_point`, #508).

The iteration has two representations of the same iterates (:mod:`~prodigy.analysis.loops.rules.operators`):

* :class:`Iteration` (**I**), the exit-part form: the part inside the loop, the part that has left it and the
  violation mass. ``iterate`` uses it with its stopping policies (N steps; a captured mass);
* :class:`OccupationTimes`, Ψ_g^N(0) itself, the occupation times within N iterations that
  ``explore-occupation-times`` shows.

:func:`iterate` is the one loop over both, which produces the candidate; the strategies choose the stopping policy and
the presentation (:class:`Hooks`). The rule :func:`lower_bound_by_iteration` checks the iterate and concludes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, Optional, Protocol, TypeVar

import sympy

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.loops.common import _mass
from prodigy.analysis.loops.rules.common import BODY, RuleOutcome, body_premise
from prodigy.analysis.loops.rules.operators import exit_part, occupation_time_step, step_where_guard_holds
from prodigy.distribution import Distribution
from prodigy.distribution.distribution import NonFiniteMarginalError
from prodigy.distribution.result import NotRepresentable


def _finite_mass(dist: Distribution) -> Optional[sympy.Expr]:
    """The mass of ``dist`` if it is proven to be a finite number, otherwise ``None``."""
    try:
        if _undefined_mass(dist):
            return None
        mass = _mass(dist)
    except NonFiniteMarginalError:
        return None
    return mass if mass.is_number and mass.is_finite else None


def remaining_mass(inside: Distribution) -> sympy.Expr:
    """The mass still inside the loop, the residual of the lower bound. A distribution whose marginal is not finite
    (the test distribution of the second-order check has infinite mass by design, #403; SymPy computes ``oo``
    there) gives ``oo``: an unbounded residual keeps the lower bound sound. So does a mass that the language cannot
    write and that may be infinite (an unevaluated limit with ``∞``; ``NotRepresentable.undefined``)."""
    try:
        if _undefined_mass(inside):
            return sympy.oo
        return _mass(inside)
    except NonFiniteMarginalError:
        return sympy.oo


def _undefined_mass(dist: Distribution) -> bool:
    """Whether the mass of ``dist`` is undefined or may be infinite."""
    mass = dist.mass()
    return isinstance(mass, NotRepresentable) and mass.undefined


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
    """The iteration in exit-part form (**I**): after ``iterations`` steps, ``inside`` is the part of the state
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
        stays, exits, error_after = step_where_guard_holds(frame, loop, self.inside, self.error)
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
class OccupationTimes:
    """The iteration as Ψ_g^N(0) itself, the occupation times of the loop head within N iterations: the expected
    number of times the loop head is reached in each state."""

    start: Distribution
    """The input g."""
    current: Distribution
    no_violation: Optional[Distribution] = None
    """The zero violation mass of the entry, passed to
    :func:`~prodigy.analysis.loops.rules.operators.occupation_time_step`."""
    iterations: int = 0
    fixpoint: bool = False
    """Not detected in this form: the iterates are shown, and the iteration runs its N steps."""

    @staticmethod
    def zero(start: Distribution, no_violation: Optional[Distribution] = None) -> "OccupationTimes":
        """Ψ_g^0(0) = 0, for the input g = ``start`` with the violation mass ``no_violation`` (zero)."""
        return OccupationTimes(start, start * 0, no_violation)

    @property
    def finished(self) -> bool:
        """Never before the stopping policy says so: the iterates are what is shown."""
        return False

    def step(self, frame: Frame, loop: WhileInstr) -> None:
        """One application of Ψ_g."""
        self.current = occupation_time_step(frame, loop, self.start, self.current, self.no_violation)
        self.iterations += 1

    def terminated(self, loop: WhileInstr) -> Distribution:
        """⟨Ψ_g^N(0)⟩_¬G, the lower bound."""
        return exit_part(self.current, loop.cond)


class IterationState(Protocol):
    """A representation of the iterates: :class:`Iteration` or :class:`OccupationTimes`."""
    iterations: int
    fixpoint: bool

    @property
    def finished(self) -> bool:
        """Whether later steps add nothing."""

    def step(self, frame: Frame, loop: WhileInstr) -> None:
        """One step of the iteration."""


S = TypeVar("S", bound=IterationState)


def _nothing(_: IterationState) -> None:
    pass


@dataclass(frozen=True)
class Hooks(Generic[S]):
    """The presentation of an iteration: what is shown before and after each step (progress, the iterate for the
    step trace)."""
    before_step: Callable[[S], None] = _nothing
    after_step: Callable[[S], None] = _nothing


def iterate(frame: Frame, loop: WhileInstr, state: S, stop: Callable[[S], bool], hooks: "Hooks[S]") -> None:
    """The iteration from 0, the one loop of the strategies that iterate: steps until the stopping policy ``stop``
    says so (N steps, a captured mass, a cap) or the state is finished. ``hooks.after_step`` is not called after the
    step that reaches a fixed point, which leaves the state unchanged."""
    while not stop(state) and not state.finished:
        hooks.before_step(state)
        state.step(frame, loop)
        if state.fixpoint:
            break
        hooks.after_step(state)


SOUND_BODIES = (Bound.EXACT, Bound.LOWER)
"""The guarantees of the body with which the iterates stay lower bounds (module docstring)."""


def lower_bound_by_iteration(remaining: sympy.Expr, *, fixpoint: bool = False,
                             scope_kind: str = Bound.EXACT) -> RuleOutcome:
    """The rule for an iterate whose part inside the loop has the mass ``remaining`` (or that is a fixed point), with
    the body analysed with the guarantee ``scope_kind``: exact if ``fixpoint`` or ``remaining`` is 0, else a lower
    bound with ``remaining`` as its residual, if the body premise holds. ``values`` holds ``remaining`` and
    ``fixpoint``."""
    exact = fixpoint or remaining == 0
    return RuleOutcome.if_proven({BODY: body_premise(scope_kind, SOUND_BODIES)},
                                 Guarantee(Bound.EXACT) if exact else Guarantee(Bound.LOWER, remaining),
                                 {"remaining": remaining, "fixpoint": fixpoint})


def iterate_to_lower_bound(frame: Frame, loop: WhileInstr, iteration: Iteration, stop: Callable[[Iteration], bool],
                           hooks: Optional["Hooks[Iteration]"] = None) -> RuleOutcome:
    """:func:`iterate` in exit-part form, then :func:`lower_bound_by_iteration` for ``iteration.terminated`` (with
    ``iteration.error``): the body runs in the loop's frame, so it is analysed exactly up to the guarantees its own
    loops book."""
    iterate(frame, loop, iteration, stop, hooks or Hooks())
    return lower_bound_by_iteration(remaining_mass(iteration.inside), fixpoint=iteration.fixpoint)
