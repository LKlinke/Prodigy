from __future__ import annotations

import logging
from typing import List, Set, Tuple

from prodigy.language.ast.types import NatType
from prodigy.language import (AsgnInstr, ChoiceInstr, Expr, FunctionCallExpr, NatLitExpr, Var, VarExpr,
                          sample_predefined_functions as distr_functions)

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.instructionhandler.counter_operators import (counter_probability, ratio_probability,
                                                                   uniform_up_to)
from prodigy.analysis.instructionhandler.state_dependent import (expression_variables, instantiate,
                                                                 split_states, state_variables)
from prodigy.distribution import Distribution
from prodigy.distribution.distribution import State, constant_value
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def handle(frame: Frame, instruction: AsgnInstr, state: ProgramState) -> ProgramState:
    """A sampling assignment ``x = d(args)`` of a predefined distribution ``d``."""
    assert isinstance(instruction.rhs, FunctionCallExpr), "A sampling assignment must have a right-hand side" \
                                                          f" of type FunctionCallExpr, got {type(instruction.rhs)}"
    assert instruction.rhs.function in distr_functions, f"Not a pre-defined function: {instruction.rhs.function}"

    variables = state_variables(_arguments(instruction.rhs), state.dist)
    if variables:
        return _sample_state_dependent(frame, instruction, variables, state)
    return ProgramState(_sampled(frame, instruction, state.dist), state.error)


def _sampled(frame: Frame, instruction: AsgnInstr, distribution: Distribution) -> Distribution:
    """``distribution`` after the sampling ``instruction`` whose arguments do not depend on the state."""
    assert isinstance(instruction.rhs, FunctionCallExpr)
    _check_generating_functions(frame, distribution, instruction.rhs, instruction.lhs)
    logger.info("Computing distribution sampling update.\n%s", instruction)
    return distribution.sample(instruction.lhs, instruction.rhs)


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


def _check_generating_functions(frame: Frame, distribution: Distribution, call: FunctionCallExpr,
                                assigned: Var) -> None:
    """
    Checks that the generating functions given to ``sample_pgf`` and ``iid`` are probability generating
    functions: power series at 0 with non-negative coefficients and mass 1 (#424), with the rules of input
    distributions (:meth:`~prodigy.distribution.distribution.Distribution.is_probability_generating_function`).

    Refuted: ``ValueError`` naming the generating function. Not proven: if the generating function depends on
    parameters, the result is a formula in them that holds for the parameter values for which it is a
    probability generating function, as for parametric arguments of the other distributions (e.g.
    ``geometric(p)``), and a warning says so; otherwise the result has no guarantee
    (:meth:`~prodigy.analysis.context.AnalysisContext.unproven`).
    """
    session = frame.context
    parameters = {str(name): typ for name, typ in frame.program.parameters.items()}
    natural = tuple(sorted(name for name, typ in parameters.items() if isinstance(typ, NatType)))
    for sampling, generating_function, variable in _generating_functions(call, assigned):
        names = expression_variables([generating_function])
        variables = tuple(sorted((names - set(parameters)) | {str(variable)}))
        verdict = distribution.is_probability_generating_function(generating_function, variables, natural)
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


def _arguments(call: FunctionCallExpr) -> List[Expr]:
    """
    The arguments of a sampling call that are parameters of the sampled distribution, e.g. ``p``
    of ``bernoulli(p)``. The count of ``iid(d, n)`` is not one: it may be a program variable (the
    distribution of the sum of ``n`` samples is computed for all values of ``n`` at once). A
    generating function given to ``sample_pgf`` or ``iid`` is not one either: its variables are
    the variables of the generating function, not program variables.
    """
    if call.function == "sample_pgf":
        return []
    if call.function == "iid":
        dist = call.params[0][0]
        return _arguments(dist) if isinstance(dist, FunctionCallExpr) else []
    return list(call.params[0])


def _instantiate_call(call: FunctionCallExpr, state: State) -> FunctionCallExpr:
    """``call`` with the program variables of ``state`` in its distribution arguments replaced by
    their values."""
    if call.function == "iid":
        dist, count = call.params[0]
        if isinstance(dist, FunctionCallExpr):
            dist = _instantiate_call(dist, state)
        return FunctionCallExpr(call.function, ([dist, count], call.params[1]))
    return FunctionCallExpr(call.function,
                            ([instantiate(arg, state) for arg in call.params[0]], call.params[1]))


def _uniform_infinite_bound(instruction: AsgnInstr, variables: Set[str], distribution: Distribution) -> Distribution:
    """
    ``x = unif(0, n)`` for a program variable n with infinitely many values, by the operator ``1/(θ + 1)`` in n
    (:func:`~prodigy.analysis.instructionhandler.counter_operators.uniform_up_to`, #385). Other bounds that depend
    on such variables are not implemented.
    """
    assert isinstance(instruction.rhs, FunctionCallExpr)
    construct = f"The distribution {instruction.rhs}"
    start, end = instruction.rhs.params[0]
    if expression_variables([start]) or constant_value(start) != 0 or not isinstance(end, VarExpr):
        distribution.checked_marginal(*sorted(variables))
        names = ", ".join(sorted(variables))
        raise NotImplementedError(
            f"{construct} depends on the program variable(s) {names}, which can take infinitely many values "
            f"here. For infinitely many values, Prodigy computes only unif(0, n) with a program variable n as "
            f"upper bound; other bounds (a lower bound other than 0, an expression as bound) are not implemented.")
    logger.info("Applying %s as an operator in %s", instruction.rhs, end.var)
    return uniform_up_to(distribution, instruction.lhs, end.var, construct)


def _sample_state_dependent(frame: Frame, instruction: AsgnInstr, variables: Set[str],
                            state: ProgramState) -> ProgramState:
    """
    A sampling instruction whose distribution arguments depend on program variables, e.g.
    ``x = bernoulli(1/k)``: a case split over the values of these variables
    (:mod:`~prodigy.analysis.instructionhandler.state_dependent`), sampling with the arguments'
    values in each part.
    """
    assert isinstance(instruction.rhs, FunctionCallExpr)
    distribution = state.dist
    if instruction.rhs.function == "bernoulli":
        probability = instruction.rhs.params[0][0]
        operator = counter_probability(probability, variables)
        infinite = not distribution.is_literally_zero() and (
            operator is not None and distribution.finite_support(operator.variable) is None
            or ratio_probability(probability, variables) is not None
            and distribution.finite_support(*sorted(variables)) is None)
        if infinite:
            # x = bernoulli(p) is {x = 1} [p] {x = 0}; p is evaluated before the assignment, as in the choice, so
            # the choice applies p as an operator in the counter (#323) or in the two variables of x/n (#237)
            choice = ChoiceInstr(probability, [AsgnInstr(instruction.lhs, NatLitExpr(1))],
                                 [AsgnInstr(instruction.lhs, NatLitExpr(0))])
            return frame.run(choice, state)
    if instruction.rhs.function in ("unif", "unif_d") and not distribution.is_literally_zero() \
            and distribution.finite_support(*sorted(variables)) is None:
        return ProgramState(_uniform_infinite_bound(instruction, variables, distribution), state.error)
    logger.info("Splitting the states for the arguments of %s", instruction.rhs)
    construct = f"The distribution {instruction.rhs}"
    result = distribution.zero()
    for part in split_states(distribution, variables, construct):
        concrete = AsgnInstr(instruction.lhs, _instantiate_call(instruction.rhs, part.state))
        try:
            sampled = handle(frame, concrete, ProgramState(part.distribution, state.error)).dist
        except ValueError as error:
            raise ValueError(f"{construct} is not defined in {part.describe()}: {error}") from error
        result += sampled
    return ProgramState(result, state.error)
