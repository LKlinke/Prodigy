from __future__ import annotations

import logging
from prodigy.language import (AsgnInstr, Binop, BinopExpr, Expr, ExprClass, NatLitExpr, ObserveInstr, Program,
                              QueryInstr, WhileInstr)
from prodigy.language.ast.walk import Walk, names_in, walk_instrs
from prodigy.language.checks import executed_functions
from prodigy.language.evaluation import holds_in
from prodigy.language.normal_form import is_zero

from prodigy.analysis.context import Frame, ProgramState, Scope
from prodigy.analysis.instructionhandler import assignment_handler
from prodigy.analysis.loops.api import Bound
from prodigy.analysis.values import as_value
from prodigy.distribution.measure import GFMeasure, Measure
from prodigy.distribution.result import Result, operand
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def handle(frame: Frame, instruction: QueryInstr, state: ProgramState) -> ProgramState:
    """A query block ``query { x = …; observe(…) }`` on a finite distribution without violation mass. For every state r
    of the other variables, the values of x are conditioned on the observation, and r keeps its mass.

    **The assignment must not read x**, otherwise the block is not implemented. The value v of x then has a probability
    q(v | r) that does not depend on the measure. For the state U before the block, the measure after the assignment is
    ``U(r)·q(v | r)``, the mass U(r) cancels in the condition, and the result is ``U(r)·q(v | r)/Σ q(w | r)`` (w passes
    the observation). So

    * the block is linear in U, which the rules for loops assume of a body;
    * conditioning the measure is the same as drawing x again until the observation holds, in every single run.

    If the assignment reads x, r does not determine the distribution of the new value, and neither holds.

    **On a bound** U of the state (from above or from below), the block keeps the bound if the assignment calls no
    function with a loop: q is exact, and the factors are non-negative, so μ ⪯ U and U ⪯ μ both carry over. The factors
    of one r add up to at most 1, so the mass that a lower bound misses does not grow either, and its residual mass
    stays valid. If the loops of a called function are approximated, q is a bound itself, also on an exact state, and
    its shares bound nothing: a value that is missing makes the share of another one too large, a value that is
    overestimated makes it too small. Then there is no guarantee.

    The upper track (:mod:`prodigy.analysis.upper_track`) ends at a block at the top level. One inside of an ``if`` or a
    choice is replayed on the track in a scope of the kind ``upper``, so the same condition decides it there."""
    distribution, error_prob = state
    instrs = instruction.instrs
    assert len(instrs) == 2
    assert isinstance(instrs[0], AsgnInstr)
    assert isinstance(instrs[1], ObserveInstr)
    if instrs[0].lhs in names_in(instrs[0].rhs):
        name, spelled = instrs[0].lhs, frame.context.spell(instrs[0]).strip()
        raise NotImplementedError(
            f"A query block whose assignment reads its own variable ('{spelled}' reads {name}) is not implemented. "
            f"Copy {name} into another variable before the block and read that one.")
    assert distribution.has_finite_support()
    assert error_prob.is_literally_zero(
    )  # this means the sum of all probabilities used below is 1 respectively

    dist = assignment_handler.handle(frame, instrs[0], state).dist
    # after the assignment, which may have approximated the loops of a function
    if _is_bound(frame.context.scope) and _calls_a_loop(frame.program.program, instrs[0]):
        frame.context.unproven(f"The query block with '{frame.context.spell(instrs[0]).strip()}' conditions the "
                               "values of a function with a loop, and the state or the loop is only bounded. The "
                               "result has no guarantee.")
    marginal = dist.marginal(instrs[0].lhs)
    assert marginal.has_finite_support()

    zero: Measure = GFMeasure.one(frame.config.factory, *dist.variables).zero()
    result = zero
    for rest_prob, rest_state in dist.eliminate(instrs[0].lhs).terms():
        if _zero(rest_prob):
            continue
        new = zero
        for me_prob, me_state in marginal.terms():
            if _zero(me_prob):
                continue
            joint = rest_state.extend(me_state)
            if holds_in(instrs[1].cond, joint.valuations):
                new += dist.restrict_to(joint)
        new = new.scale(_reciprocal(new.mass())).scale(operand(rest_prob))
        result += new

    return ProgramState(result, error_prob)


def _is_bound(scope: Scope) -> bool:
    """Whether the state is only bounded; a lower bound that misses no mass is exact."""
    if scope.kind == Bound.LOWER:
        residual = as_value(scope.residual)
        return not (isinstance(residual, ExprClass) and is_zero(residual))
    return scope.kind == Bound.UPPER


def _calls_a_loop(program: Program, assignment: AsgnInstr) -> bool:
    """Whether the right side of ``assignment`` calls a function that runs a loop, directly or through others."""
    return any(isinstance(ref.val, WhileInstr) for name in executed_functions(program, [assignment])
               for ref in walk_instrs(Walk.DOWN, program.functions[name].instructions))


def _zero(value: Result) -> bool:
    """Whether the coefficient ``value`` is 0 in normal form (the engines write zero coefficients of a finite
    distribution as 0)."""
    return isinstance(value, ExprClass) and is_zero(value)


def _reciprocal(value: Result) -> Expr:
    """``1 / value`` for the mass of a part (positive: it contains a state of positive probability)."""
    return BinopExpr(Binop.DIVIDE, NatLitExpr(1), operand(value))
