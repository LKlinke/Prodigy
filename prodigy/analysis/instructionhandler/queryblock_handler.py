from __future__ import annotations

import logging
from prodigy.language import (AsgnInstr, Binop, BinopExpr, Expr, ExprClass, NatLitExpr, ObserveInstr, Program,
                              QueryInstr, WhileInstr)
from prodigy.language.ast.walk import Walk, names_in, walk_instrs
from prodigy.language.checks import executed_functions
from prodigy.language.evaluation import holds_in
from prodigy.language.normal_form import is_zero

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.instructionhandler import assignment_handler
from prodigy.analysis.loops.api import Bound
from prodigy.distribution.measure import GFMeasure, Measure
from prodigy.distribution.result import Result, operand
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def handle(frame: Frame, instruction: QueryInstr, state: ProgramState) -> ProgramState:
    """A query block ``query { x = …; observe(…) }`` on a finite distribution without violation mass. For every state r
    of the other variables, the values of x are conditioned on the observation, and r keeps its mass.

    **On an upper bound U** of the state, the block keeps the bound if the assignment does not read x and calls no
    function with a loop. Then the value v of x has a probability q(v | r) that is exact and does not depend on the
    measure, so the measure after the assignment is ``U(r)·q(v | r)``, the mass U(r) cancels in the condition, and the
    result
    ``U(r)·q(v | r)/Σ q(w | r)`` (w passes the observation) is linear in U with non-negative factors. If the assignment
    reads x, the distribution of its value given r is a ratio of weights of U: a bound that is loose in one value of x
    makes the share of another one too small. The loops of a called function can be approximated in the same way. In
    both cases there is no guarantee."""
    distribution, error_prob = state
    instrs = instruction.instrs
    assert len(instrs) == 2
    assert isinstance(instrs[0], AsgnInstr)
    assert isinstance(instrs[1], ObserveInstr)
    assert distribution.has_finite_support()
    assert error_prob.is_literally_zero(
    )  # this means the sum of all probabilities used below is 1 respectively

    if frame.context.scope.kind == Bound.UPPER and _depends_on_the_bound(frame.program.program, instrs[0]):
        frame.context.unproven(f"The query block with '{frame.context.spell(instrs[0]).strip()}' conditions an upper "
                               "bound on values that depend on the bound itself (the assignment reads its own variable "
                               "or calls a function with a loop). The result has no guarantee.")

    dist = assignment_handler.handle(frame, instrs[0], state).dist
    marginal = dist.marginal(instrs[0].lhs)
    assert marginal.has_finite_support()

    # this assumes that the updated variable is independent from the rest of the distribution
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


def _depends_on_the_bound(program: Program, assignment: AsgnInstr) -> bool:
    """Whether the distribution of the assigned value, given the other variables, can depend on a bound: the right side
    reads the assigned variable, or calls a function that runs a loop."""
    return assignment.lhs in names_in(assignment.rhs) or any(
        isinstance(ref.val, WhileInstr) for name in executed_functions(program, [assignment])
        for ref in walk_instrs(Walk.DOWN, program.functions[name].instructions))


def _zero(value: Result) -> bool:
    """Whether the coefficient ``value`` is 0 in normal form (the engines write zero coefficients of a finite
    distribution as 0)."""
    return isinstance(value, ExprClass) and is_zero(value)


def _reciprocal(value: Result) -> Expr:
    """``1 / value`` for the mass of a part (positive: it contains a state of positive probability)."""
    return BinopExpr(Binop.DIVIDE, NatLitExpr(1), operand(value))
