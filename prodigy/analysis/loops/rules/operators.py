"""
The operators of the loop rules (``docs/source/loop-rules.md`` §3), each built in one place.

For a loop ``while (G) { B }`` with input g:

* the occupation-time step Ψ_g(H) = g + ⟦B⟧(⟨H⟩_G) (:func:`occupation_time_step`). Its least fixed point is
  the measure of the occupation times of the loop head (the expected number of times the loop head is reached in each
  state), and ⟨lfp Ψ_g⟩_¬G = ⟦while⟧(g). :func:`step_where_guard_holds` is one step of its iteration from 0 (Kleene's
  fixed-point theorem) in exit-part form: the body on the part inside the loop, split by the guard;
* the violation step V(H), the mass that violates an ``observe`` of B when it runs on ⟨H⟩_G (:func:`violation_step`).
  The violation mass of the loop is V(lfp Ψ_g): each visit of the loop head inside the loop runs the body once;
* the second-order step Φ on programs (:func:`~prodigy.language.operations.second_order_step`, Kozen's
  characteristic functional): Φ(I) = ``if (G) { B; I } else { skip }``, for a second-order superinvariant I written as
  a loop-free program. Whether Φ(I) ≡ I is decided by the second-order check
  (:mod:`prodigy.analysis.loops.invariants.second_order`), which stays where Compare finds it.

The operators use only what the statements are defined by (:class:`~prodigy.distribution.transformable.Transformable`).
The rules apply them to measures; the search for a candidate applies them to its generating function
(:mod:`prodigy.analysis.loops.invariants.exact.candidate`).

The linear program of ``linear-program-search`` has its own copy of Ψ on its own representation
(``bounds/egcalc``); it is checked against the engines (``tests/fuzzing/test_egcalc_semantics.py``).
"""
from __future__ import annotations

from typing import Tuple

from prodigy.language import Expr, Program, WhileInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.distribution.transformable import T


def occupation_time_step(frame: Frame, loop: WhileInstr, distribution: T, invariant: T, no_violation: T) -> T:
    """Applies the occupation-time step Ψ(I) = distribution + ⟦body⟧(⟨I⟩_guard) to ``invariant``, in ``frame``.

    The body runs with no violation mass: Ψ is defined on the violation-free part (the occupation-time rules require
    it, :func:`~prodigy.analysis.loops.rules.common.require_unconditioned`), and the part of the body's output that is
    not violated does not depend on the violation mass that comes in. ``no_violation`` is that zero mass: the
    violation mass of an entry that ``require_unconditioned`` proved zero, or ``distribution.zero()``. Both are the
    same value, but GiNaC may print the body's output with another order of terms."""
    return distribution + frame.run(loop.body, ProgramState(invariant.restrict(loop.cond), no_violation)).dist


def violation_step(frame: Frame, loop: WhileInstr, visits: T) -> T:
    """The violation step V(``visits``): what ⟦body⟧(⟨visits⟩_guard) loses to an ``observe`` of the body, or of a
    function it calls, in ``frame``. Like Ψ without its input it is linear and monotone in ``visits``, a sum over the
    states of ``visits`` in which the guard holds."""
    return frame.run(loop.body, ProgramState(visits.restrict(loop.cond), visits.zero())).error


def exit_part(dist: T, cond: Expr) -> T:
    """⟨dist⟩_¬cond: the part of ``dist`` that leaves a loop with guard ``cond``. Not the second part of ``split``:
    that is the same part, but SymPy may print it in another form (``split`` filters the complement of a tail guard
    ``x > c``, ``outside`` subtracts)."""
    return dist.outside(cond)


def step_where_guard_holds(frame: Frame, loop: WhileInstr, inside: T, error: T) -> Tuple[T, T, T]:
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
