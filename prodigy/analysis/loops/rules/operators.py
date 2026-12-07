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

The linear program of ``linear_program_search`` has its own copy of Ψ on its own representation
(``bounds/egcalc``); it is checked against the engines (``tests/fuzzing/test_egcalc_semantics.py``).
"""
from __future__ import annotations

import warnings
from typing import Optional, Tuple

from prodigy.language import Expr, Program, WhileInstr
from prodigy.language.operations import second_order_step

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.distribution import Distribution
from prodigy.distribution.values import Verdict
from prodigy.util.deprecation import module_getattr


def occupation_time_step(frame: Frame, loop: WhileInstr, distribution: Distribution, invariant: Distribution,
                         no_violation: Optional[Distribution] = None) -> Distribution:
    """Applies the occupation-time step Ψ(I) = distribution + ⟦body⟧(⟨I⟩_guard) to ``invariant``, in ``frame``.

    The body runs with no violation mass: Ψ is defined on the violation-free part (the occupation-time rules require
    it, :func:`~prodigy.analysis.loops.rules.common.require_unconditioned`), and the part of the body's output that is
    not violated does not depend on the violation mass that comes in. ``no_violation`` is that zero mass if the
    caller holds one (the violation mass of an entry that ``require_unconditioned`` proved zero); otherwise a new
    zero is built. Both are the same value; GiNaC may print the body's output with another order of terms when a
    new zero is built, so a caller that keeps its output byte-identical passes its own."""
    if no_violation is None:
        no_violation = frame.config.factory.from_expr("0", *frame.program.program.variables.keys())
    return distribution + frame.run(loop.body, ProgramState(invariant.filter(loop.cond), no_violation)).dist


def is_occupation_time_fixed_point(frame: Frame, loop: WhileInstr, distribution: Distribution,
                                   invariant: Distribution, image: Optional[Distribution] = None
                                   ) -> Verdict[object]:
    """The premise I = Ψ(I) for ``invariant``: proven, refuted with a witness, or undecided
    (:meth:`~prodigy.distribution.Distribution.is_equal`). ``image`` is Ψ(I) if the caller computed it already (to
    solve for parameters); otherwise it is computed here. Parameter values found by a solver are only proposals; an
    invariant with these values substituted has to pass this check."""
    if image is None:
        image = occupation_time_step(frame, loop, distribution, invariant)
    return invariant.is_equal(image)


def exit_part(dist: Distribution, cond: Expr) -> Distribution:
    """⟨dist⟩_¬cond: the part of ``dist`` that leaves a loop with guard ``cond``."""
    return dist - dist.filter(cond)


def step_where_guard_holds(frame: Frame, loop: WhileInstr, inside: Distribution,
                           error: Distribution) -> Tuple[Distribution, Distribution, Distribution]:
    """Takes the states for which the loop guard holds (``inside``, with the violation mass ``error`` so far), runs
    the body once and splits the result into the part where the guard still holds and the part that exits. Returns
    these two parts and the violation mass afterwards; the step of ``lower_bound_by_iteration``.

    Its relation to :func:`occupation_time_step`: n applications of Ψ from 0 are the sum of the first n states this
    step produces, Ψⁿ(0) = s₀ + … + sₙ₋₁ with s₀ = g and sₖ₊₁ = ⟦B⟧(⟨sₖ⟩_G), both parts of the step on sₖ; so
    ⟨Ψⁿ(0)⟩_¬G is the sum of the exited parts."""
    iterated = frame.run(loop.body, ProgramState(inside, error))
    stays = iterated.dist.filter(loop.cond)
    return stays, iterated.dist - stays, iterated.error


def loop_program(prog_info: ProgramInfo, loop: WhileInstr) -> Program:
    """The loop as a program of its own, with the variables, constants, parameters and functions of the program:
    the argument of :func:`~prodigy.language.operations.second_order_step`."""
    return Program(declarations=[], variables=prog_info.variables, constants=prog_info.constants,
                   parameters=prog_info.parameters, instructions=[loop], functions=prog_info.functions)


def transformer(prog_info: ProgramInfo, loop: WhileInstr, invariant: Program) -> Program:
    """Deprecated until v0.8.0: ``second_order_step(loop_program(prog_info, loop), invariant)``."""
    warnings.warn("transformer is deprecated and removed in v0.8.0: use "
                  "prodigy.language.operations.second_order_step(loop_program(prog_info, loop), invariant)",
                  DeprecationWarning, stacklevel=2)
    return second_order_step(loop_program(prog_info, loop), invariant)


__getattr__ = module_getattr(__name__, {"evt_operator": "occupation_time_step", "loop_step": "step_where_guard_holds"},
                             since="v0.7.0", until="v0.8.0")
