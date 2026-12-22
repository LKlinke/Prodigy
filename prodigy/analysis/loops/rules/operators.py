"""
The operators of the loop rules (``docs/source/loop-rules.md`` §3), each built in one place.

For a loop ``while (G) { B }`` with input g:

* the occupation-time step Ψ_g(H) = g + ⟦B⟧(⟨H⟩_G) on generating functions (:func:`occupation_time_step`). Its least
  fixed point is the generating function of the occupation times of the loop head (the expected number of times the
  loop head is reached in each state), and ⟨lfp Ψ_g⟩_¬G = ⟦while⟧(g). :func:`is_occupation_time_fixed_point` decides
  I = Ψ_g(I). :func:`step_where_guard_holds` is one step of its iteration from 0 (Kleene's fixed-point theorem) in
  exit-part form: the body on the part inside the loop, split by the guard;
* the second-order step Φ on programs (:func:`~prodigy.language.operations.second_order_step`, Kozen's
  characteristic functional): Φ(I) = ``if (G) { B; I } else { skip }``, for a second-order superinvariant I written as
  a loop-free program. Whether Φ(I) ≡ I is decided by the second-order check
  (:mod:`prodigy.analysis.loops.invariants.second_order`), which stays where Compare finds it.

The linear program of ``linear-program-search`` has its own copy of Ψ on its own representation
(``bounds/egcalc``); it is checked against the engines (``tests/fuzzing/test_egcalc_semantics.py``).
"""
from __future__ import annotations

from typing import Optional, Tuple

from prodigy.language import Expr, Program, WhileInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import Measure
from prodigy.distribution.transformable import T
from prodigy.distribution.values import Verdict


def occupation_time_step(frame: Frame, loop: WhileInstr, distribution: T, invariant: T, no_violation: T) -> T:
    """Applies the occupation-time step Ψ(I) = distribution + ⟦body⟧(⟨I⟩_guard) to ``invariant``, in ``frame``.

    The body runs with no violation mass: Ψ is defined on the violation-free part (the occupation-time rules require
    it, :func:`~prodigy.analysis.loops.rules.common.require_unconditioned`), and the part of the body's output that is
    not violated does not depend on the violation mass that comes in. ``no_violation`` is that zero mass: the
    violation mass of an entry that ``require_unconditioned`` proved zero, or a new zero
    (:func:`step_of_candidate`). Both are the same value, but GiNaC may print the body's output with another order of
    terms.

    The step is defined on measures (the iteration from 0) and on generating functions (a candidate, whose sign is not
    known)."""
    return distribution + frame.run(loop.body, ProgramState(invariant.restrict(loop.cond), no_violation)).dist


def step_of_candidate(frame: Frame, loop: WhileInstr, distribution: Measure, invariant: GeneratingFunction
                      ) -> GeneratingFunction:
    """Ψ(I) for a candidate I on the input ``distribution`` of the loop (:func:`occupation_time_step`)."""
    no_violation = frame.config.factory.parse("0", *frame.program.program.variables.keys())
    return occupation_time_step(frame, loop, distribution.generating_function, invariant, no_violation)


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


def exit_part(dist: T, cond: Expr) -> T:
    """⟨dist⟩_¬cond: the part of ``dist`` that leaves a loop with guard ``cond``. The difference and not the second
    part of ``split``: ``split`` filters the complement of a tail guard ``x > c``, the same function, which SymPy
    may print in another form."""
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
