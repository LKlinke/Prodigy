"""
The operators of the loop rules (``docs/source/loop-rules.md`` §3), each built in one place.

For a loop ``while (G) { B }`` with input g:

* the EVT operator Ψ_g(H) = g + ⟦B⟧(⟨H⟩_G) on generating functions (:func:`evt_operator`). Its least fixed point is
  the generating function of the expected visiting times of the loop head, and ⟨lfp Ψ_g⟩_¬G = ⟦while⟧(g).
  :func:`loop_step` is one step of its Kleene iteration in exit-part form: the body on the part inside the loop,
  split by the guard. With inside_0 = ⟨g⟩_G and exited_0 = ⟨g⟩_¬G and (inside_{k+1}, exited_{k+1}) the step of
  inside_k, Ψ_g^N(0) = Σ_{k<N} (inside_k + exited_k), so ⟨Ψ_g^N(0)⟩_¬G is the sum of the exited parts;
* the characteristic functional Φ on programs (:func:`transformer`): Φ(I) = ``if (G) { B; I } else { skip }``,
  for the rule of Park with a loop-free program as the candidate. Whether Φ(I) ≡ I is decided by the second-order
  check (:mod:`prodigy.analysis.loops.invariants.second_order`), which stays where Compare finds it.

The LP of ``evt_sandwich`` has its own copy of Ψ on its own representation (``bounds/egcalc``); it is checked
against the engines (``tests/fuzzing/test_egcalc_semantics.py``).
"""
from __future__ import annotations

from typing import Optional, Tuple

from prodigy.language import Expr, Program, WhileInstr
from prodigy.language.operations import cav_phi

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.distribution import Distribution


def evt_operator(frame: Frame, loop: WhileInstr, distribution: Distribution, invariant: Distribution,
                 no_violation: Optional[Distribution] = None) -> Distribution:
    """Applies the EVT operator Ψ(I) = distribution + ⟦body⟧(⟨I⟩_guard) to ``invariant``, in ``frame``.

    The body runs with no violation mass: Ψ is defined on the violation-free part (the EVT rules require it,
    :func:`~prodigy.analysis.loops.rules.common.require_unconditioned`), and the part of the body's output that is
    not violated does not depend on the violation mass that comes in. ``no_violation`` is that zero mass if the
    caller holds one (the violation mass of an entry that ``require_unconditioned`` proved zero); otherwise a new
    zero is built. Both are the same value; GiNaC may print the body's output with another order of terms when a
    new zero is built, so a caller that keeps its output byte-identical passes its own."""
    if no_violation is None:
        no_violation = frame.config.factory.from_expr("0", *frame.program.program.variables.keys())
    return distribution + frame.run(loop.body, ProgramState(invariant.filter(loop.cond), no_violation)).dist


def exit_part(dist: Distribution, cond: Expr) -> Distribution:
    """⟨dist⟩_¬cond: the part of ``dist`` that leaves a loop with guard ``cond``."""
    return dist - dist.filter(cond)


def loop_step(frame: Frame, loop: WhileInstr, inside: Distribution,
              error: Distribution) -> Tuple[Distribution, Distribution, Distribution]:
    """One step of the Kleene iteration of Ψ in exit-part form: the body on ``inside`` (the part of the state in the
    loop, with the violation mass ``error`` so far), split by the guard. Returns the part that stays inside, the part
    that leaves the loop and the violation mass afterwards."""
    iterated = frame.run(loop.body, ProgramState(inside, error))
    stays = iterated.dist.filter(loop.cond)
    return stays, iterated.dist - stays, iterated.error


def transformer(prog_info: ProgramInfo, loop: WhileInstr, invariant: Program) -> Program:
    """Φ(I) = ``if (G) { B; I } else { skip }`` for the loop and a loop-free invariant program I: one unrolling of the
    loop followed by I, with the declarations of I and the constants, parameters and functions of both."""
    program = Program(declarations=[], variables=prog_info.variables, constants=prog_info.constants,
                      parameters=prog_info.parameters, instructions=[loop], functions=prog_info.functions)
    return cav_phi(program, invariant)
