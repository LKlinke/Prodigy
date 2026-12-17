from __future__ import annotations

import logging
from prodigy.language import AsgnInstr, Binop, BinopExpr, Expr, ExprClass, NatLitExpr, ObserveInstr, QueryInstr
from prodigy.language.normal_form import is_zero

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.instructionhandler import assignment_handler
from prodigy.distribution import Distribution, MarginalType
from prodigy.distribution.result import NotRepresentable, Result
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def handle(frame: Frame, instruction: QueryInstr, state: ProgramState) -> ProgramState:
    """A query block ``query { x = …; observe(…) }`` on a finite distribution without violation mass."""
    distribution, error_prob = state
    instrs = instruction.instrs
    assert len(instrs) == 2
    assert isinstance(instrs[0], AsgnInstr)
    assert isinstance(instrs[1], ObserveInstr)
    assert distribution.has_finite_support()
    assert error_prob.is_literally_zero(
    )  # this means the sum of all probabilities used below is 1 respectively

    dist = assignment_handler.handle(frame, instrs[0], state).dist
    marginal = dist.marginal(instrs[0].lhs)
    assert marginal.has_finite_support()

    # this assumes that the updated variable is independent from the rest of the distribution
    zero: Distribution = frame.config.factory.one(*dist.get_variables()).zero()
    for rest_prob, rest_state in dist.marginal(instrs[0].lhs, method=MarginalType.EXCLUDE).terms():
        if _zero(rest_prob):
            continue
        new = zero
        for me_prob, me_state in marginal.terms():
            if _zero(me_prob):
                continue
            joint = rest_state.extend(me_state)
            if dist.evaluate_condition(instrs[1].cond, joint):
                new += dist.filter_state(joint)
        new = new.scale(_reciprocal(new.mass())).scale(_known(rest_prob))
        dist -= dist.filter_state(rest_state)
        dist += new

    return ProgramState(dist, error_prob)


def _zero(value: Result) -> bool:
    """Whether the coefficient ``value`` is 0 in normal form (the engines write zero coefficients of a finite
    distribution as 0)."""
    return isinstance(value, ExprClass) and is_zero(value)


def _known(value: Result) -> Expr:
    """``value`` as an expression; a coefficient of a finite distribution is always one."""
    if isinstance(value, NotRepresentable):
        raise NotImplementedError(f"Computing with a value that is {value} is not implemented.")
    return value


def _reciprocal(value: Result) -> Expr:
    """``1 / value`` for the mass of a part (positive: it contains a state of positive probability)."""
    return BinopExpr(Binop.DIVIDE, NatLitExpr(1), _known(value))
