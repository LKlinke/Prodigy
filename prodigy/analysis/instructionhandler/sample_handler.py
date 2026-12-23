from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from prodigy.language.ast.types import NatType
from prodigy.language import (AsgnInstr, Expr, FunctionCallExpr, Var, VarExpr,
                          sample_predefined_functions as distr_functions)

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.exceptions import InvalidProbabilityError
from prodigy.distribution.errors import NotAProbabilityError
from prodigy.distribution.measure import Measure, as_unproven_measure, function_of
from prodigy.distribution.state_parts import expression_variables
from prodigy.distribution.transformable import T
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def handle(frame: Frame, instruction: AsgnInstr, state: ProgramState[T]) -> ProgramState[T]:
    """A sampling assignment ``x = d(args)`` of a predefined distribution ``d``."""
    assert isinstance(instruction.rhs, FunctionCallExpr), "A sampling assignment must have a right-hand side" \
                                                          f" of type FunctionCallExpr, got {type(instruction.rhs)}"
    assert instruction.rhs.function in distr_functions, f"Not a pre-defined function: {instruction.rhs.function}"

    unproven = _check_generating_functions(frame, state.dist, instruction.rhs, instruction.lhs)
    logger.info("Computing distribution sampling update.\n%s", instruction)
    try:
        sampled = state.dist.sample(instruction.lhs, instruction.rhs)
    except NotAProbabilityError as error:
        # bernoulli(p) with p reading program variables is the choice {x = 1} [p] {x = 0}
        raise InvalidProbabilityError(str(error)) from error
    return ProgramState(sampled if unproven is None else _without_proof(sampled, unproven), state.error)


def _without_proof(sampled: T, reason: str) -> T:
    """The distribution after a draw whose generating function is not proven to be one: if it is not, the result is no
    measure, so the type must not claim it."""
    if isinstance(sampled, Measure):
        return as_unproven_measure(function_of(sampled, "a draw that is not proven to be from a distribution"), reason)
    return sampled


def _generating_functions(call: FunctionCallExpr, assigned: Var) -> List[Tuple[FunctionCallExpr, Expr, Var]]:
    """The generating functions given to ``sample_pgf`` and ``iid`` in ``call``, each with the call it is an
    argument of and its variable: ``sample_pgf(G, x)`` reads ``G`` in ``x``, ``iid(G, n)`` in the assigned
    variable (other program variables in ``G`` are variables of the generating function as well)."""
    if call.function == "sample_pgf":
        generating_function, variable = call.params[0][:2]
        return [(call, generating_function, variable.var if isinstance(variable, VarExpr) else assigned)]
    if call.function == "iid":
        dist = call.params[0][0]
        if isinstance(dist, FunctionCallExpr):
            return _generating_functions(dist, assigned) if dist.function in distr_functions else []
        return [(call, dist, assigned)]
    return []


def _check_generating_functions(frame: Frame, distribution: T, call: FunctionCallExpr, assigned: Var
                                ) -> Optional[str]:
    """
    Checks that the generating functions given to ``sample_pgf`` and ``iid`` are probability generating
    functions: power series at 0 with non-negative coefficients and mass 1 (#424), with the rules of input
    distributions (:meth:`~prodigy.distribution.distribution.Distribution.is_probability_generating_function`).

    Refuted: ``ValueError`` naming the generating function. Not proven: if the generating function depends on
    parameters, the result is a formula in them that holds for the parameter values for which it is a
    probability generating function, as for parametric arguments of the other distributions (e.g.
    ``geometric(p)``), and a warning says so; otherwise the result has no guarantee
    (:meth:`~prodigy.analysis.context.AnalysisContext.unproven`), and this returns the reason (``None`` otherwise).
    """
    unproven: Optional[str] = None
    session = frame.context
    parameters = {str(name): typ for name, typ in frame.program.parameters.items()}
    natural = tuple(sorted(name for name, typ in parameters.items() if isinstance(typ, NatType)))
    for sampling, generating_function, variable in _generating_functions(call, assigned):
        names = expression_variables([generating_function])
        variables = tuple(sorted((names - set(parameters)) | {str(variable)}))
        engine = function_of(distribution, f"the check of the draw {call}")
        verdict = engine.is_probability_generating_function(generating_function, variables, natural)
        if verdict.proven:
            continue
        reason = verdict.reason
        text, construct = session.spell(generating_function), session.spell(sampling)
        if verdict.refuted:
            raise ValueError(f"{construct} needs a probability generating function (non-negative coefficients, "
                             f"mass 1), but {text} is not one: {reason}.")
        used = sorted(names & set(parameters))
        if used:
            session.warn(f"Prodigy could not prove that {text} in {construct} is a probability generating function "
                         f"({reason}). The result holds for the values of the parameter"
                         f"{'s' if len(used) > 1 else ''} {', '.join(used)} for which it is one.")
        else:
            session.unproven(f"Prodigy could not prove that {text} in {construct} is a probability generating "
                             f"function ({reason}), so the result has no guarantee.")
            unproven = f"{text} in {construct} is not proven to be a probability generating function ({reason})"
    return unproven
