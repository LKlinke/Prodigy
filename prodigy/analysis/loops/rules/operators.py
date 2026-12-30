"""
The operators of the loop rules (``docs/source/loop-rules.md`` §3), each built in one place.

For a loop ``while (G) { B }`` with input g:

* the occupation-time step Ψ_g(H) = g + ⟦B⟧(⟨H⟩_G) (:func:`occupation_time_step`). Its least fixed point is
  the measure of the occupation times of the loop head (the expected number of times the loop head is reached in each
  state), and ⟨lfp Ψ_g⟩_¬G = ⟦while⟧(g). :func:`step_where_guard_holds` is one step of its iteration from 0 (Kleene's
  fixed-point theorem) in exit-part form: the body on the part inside the loop, split by the guard;
* the violation step V(H), the mass that violates an ``observe`` of B, or of a function it calls, when B runs on ⟨H⟩_G.
  Like Ψ without its input it is linear and monotone in H, a sum over the states of H in which the guard holds. The
  violation mass of the loop is V(lfp Ψ_g): each visit of the loop head inside the loop runs the body once. Ψ_g(H) and
  V(H) come from the same run of the body, so :func:`occupation_time_step` returns both (:class:`OccupationStep`);
* the second-order step Φ on programs (:func:`~prodigy.language.operations.second_order_step`, Kozen's
  characteristic functional): Φ(I) = ``if (G) { B; I } else { skip }``, for a second-order superinvariant I written as
  a loop-free program. Whether Φ(I) ≡ I is decided by the second-order check
  (:mod:`prodigy.analysis.loops.invariants.second_order`), which stays where Compare finds it.

The operators run statements, so they take measures. A candidate that is a generating function of unknown sign goes
through the body in one place only (:func:`~prodigy.analysis.loops.invariants.exact.candidate.step_of_candidate`).

The linear program of ``linear-program-search`` has its own copy of Ψ on its own representation
(``bounds/egcalc``); it is checked against the engines (``tests/fuzzing/test_egcalc_semantics.py``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from prodigy.language import Expr, Program, WhileInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.loops.api import Bound
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.distribution.errors import known_convergent_series
from prodigy.distribution.measure import MassKnowledge, Measure


@dataclass(frozen=True)
class OccupationStep:
    """What one run of the body on ⟨I⟩_G says about a measure I. The three belong together: a rule that uses the image
    has the violation mass and the guarantee of the same run in hand."""

    image: Measure
    """The occupation-time step Ψ_g(I) = g + ⟦B⟧(⟨I⟩_G)."""
    violation: Measure
    """The violation step V(I), the mass that ⟦B⟧(⟨I⟩_G) loses to an ``observe``."""
    body: str
    """The guarantee with which the body was analysed, a :class:`~prodigy.analysis.loops.api.Bound`: for an
    approximated body the image and the violation mass are approximated in the same way."""


def occupation_time_step(frame: Frame, loop: WhileInstr, distribution: Measure, invariant: Measure) -> OccupationStep:
    """Runs the body of ``loop`` once on ⟨``invariant``⟩_guard, in a sub-analysis of ``frame``: the occupation-time step
    Ψ(I) = distribution + ⟦body⟧(⟨I⟩_guard), the violation step V(I) and the guarantee of the body.

    The body runs with no violation mass on entry: Ψ is defined on the violation-free part (the occupation-time rules
    require it, :func:`~prodigy.analysis.loops.rules.common.require_unconditioned`), and the part of the body's output
    that is not violated does not depend on the violation mass that comes in.

    Nothing runs if the loop starts with nothing and ⟨I⟩_guard is 0: the body is linear, so ⟦body⟧(0) = 0 and V(I) = 0,
    exactly. (A loop that starts with some mass runs its body also if no state enters it, so that the result lists the
    loops in it.)

    If ``invariant`` is known to have finite mass (:attr:`~prodigy.distribution.measure.Measure.mass_knowledge`), every
    part of it is a sum that converges at 1; otherwise each marginal in the body needs a proof of that (#393)."""
    inside = invariant.restrict(loop.cond)
    if distribution.is_literally_zero() and inside.is_literally_zero():
        return OccupationStep(distribution, distribution.zero(), Bound.EXACT)
    with frame.context.sub_analysis("occupation-time step") as scope, \
            known_convergent_series(invariant.mass_knowledge is MassKnowledge.FINITE):
        output, violation = frame.run(loop.body, ProgramState(inside, distribution.zero()))
    return OccupationStep(distribution + output, violation, scope.kind)


def exit_part(dist: Measure, cond: Expr) -> Measure:
    """⟨dist⟩_¬cond: the part of ``dist`` that leaves a loop with guard ``cond``. Not the second part of ``split``:
    that is the same part, but SymPy may print it in another form (``split`` filters the complement of a tail guard
    ``x > c``, ``outside`` subtracts)."""
    return dist.outside(cond)


def step_where_guard_holds(frame: Frame, loop: WhileInstr, inside: Measure, error: Measure
                           ) -> Tuple[Measure, Measure, Measure]:
    """Takes the states for which the loop guard holds (``inside``, with the violation mass ``error`` so far), runs
    the body once and splits the result into the part where the guard still holds and the part that exits. Returns
    these two parts and the violation mass afterwards; the step of ``lower_bound_by_iteration``.

    Its relation to :func:`occupation_time_step`: n applications of Ψ from 0 are the sum of the first n states this
    step produces, Ψⁿ(0) = s₀ + … + sₙ₋₁ with s₀ = g and sₖ₊₁ = ⟦B⟧(⟨sₖ⟩_G), both parts of the step on sₖ; so
    ⟨Ψⁿ(0)⟩_¬G is the sum of the exited parts."""
    iterated = frame.run(loop.body, ProgramState(inside, error))
    stays, exits = iterated.dist.split(loop.cond)
    return stays, exits, iterated.error


def loop_program(prog_info: ProgramInfo, loop: WhileInstr) -> Program:
    """The loop as a program of its own, with the variables, constants, parameters and functions of the program:
    the argument of :func:`~prodigy.language.operations.second_order_step`."""
    return Program(declarations=[], variables=prog_info.variables, constants=prog_info.constants,
                   parameters=prog_info.parameters, instructions=[loop], functions=prog_info.functions)
