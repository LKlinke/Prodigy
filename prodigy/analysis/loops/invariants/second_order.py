"""
The second-order check: whether a loop and a loop-free program have the same output for every input, by running
both on the second-order generating function of all inputs (one parametric input per variable). Used by the
strategy ``check-program-equivalence`` (:mod:`prodigy.analysis.loops.invariants.program_equivalence`) and by the
compare mode (:mod:`prodigy.analysis.equivalence.verdict`).
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import AbstractSet, ClassVar, Dict, List, Optional, Tuple, Union

import sympy
from prodigy.language import BoolType, Program

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import Analyzer
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.solver.solver_type import SolverType
from prodigy.distribution import (GeneratingFunction, NonFiniteMarginalError, State,
                                  known_convergent_series)
from prodigy.distribution.measure import GFMeasure, Measure, function_of
from prodigy.util.color import Style
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)

Outputs = Tuple[GeneratingFunction, GeneratingFunction]
"""The output of a program and its violation mass, as functions: the check subtracts them."""

_COMPARISON = "the comparison of two programs"
"""What works on the two formulas (:func:`~prodigy.distribution.measure.function_of`)."""

Solution = Dict[sympy.Expr, sympy.Expr]
"""Values of parameters (symbol to expression) under which two generating functions are equal."""


@dataclass(frozen=True)
class Equal:
    """The computed distributions are equal under each of ``constraints`` (parameter values; empty if always)."""
    constraints: List[Solution]
    name: ClassVar[str] = "equal"

    def shown(self) -> List[Dict[str, str]]:
        """``constraints`` as text, for messages and the JSON result."""
        return [{str(k): str(v) for k, v in solution.items()} for solution in self.constraints]


@dataclass(frozen=True)
class Different:
    """The solver found no way to make the computed distributions equal. ``counterexample`` is an input on which
    they differ: a candidate for a witness, no proof (:mod:`prodigy.analysis.loops.witness`)."""
    counterexample: State
    name: ClassVar[str] = "different"

    def shown(self) -> Dict[str, int]:
        """``counterexample`` as variable values."""
        return {str(k): int(v) for k, v in self.counterexample.valuations.items()}


@dataclass(frozen=True)
class Undecided:
    """Neither equality nor a difference was found; ``difference`` is the difference of the two outputs."""
    difference: GeneratingFunction
    name: ClassVar[str] = "undecided"


EquivalenceAnswer = Union[Equal, Different, Undecided]
"""The raw answer of :func:`check_equivalence`, before any verdict."""


class DifferentVariablesError(ValueError):
    """The two programs of an equivalence check declare different variables, so their output
    distributions cannot be compared state by state. This says nothing about whether they are
    equivalent, so it is not a "not equivalent" (#395)."""


class CheckNotImplemented(NotImplementedError):
    """A step of the second-order check needs a finite measure (e.g. a marginal), but the test
    distribution stands for every input at once and has infinite mass by design: a limitation of the
    check, not a property of the programs (#395)."""


def different_variables(program: Program, other: Program) -> str | None:
    """Why two programs cannot be compared state by state (their variables differ), or None."""
    first, second = set(program.variables), set(other.variables)
    if first == second:
        return None
    parts = []
    if first - second:
        parts.append(f"only program A declares {', '.join(sorted(first - second))}")
    if second - first:
        parts.append(f"only program B declares {', '.join(sorted(second - first))}")
    return ("The programs declare different variables (" + "; ".join(parts) + "). The comparison needs the "
            "same variables in both programs; declare the missing ones (they keep the value 0).")


def generate_equivalence_test_distribution(
        program: Program,
        config: ForwardAnalysisConfig) -> Tuple[Measure, Dict[str, str]]:
    """
        The test distribution of the equivalence check: a second-order generating function that stands for every
        input at once. Each variable ``x`` gets a second-order variable ``s`` that marks its value: the factor
        ``1/(1 - s*x)``, or ``1 + s*x`` for a Boolean (:meth:`~prodigy.distribution.measure.GFMeasure.diagonal`).

        :return: the measure, and the program variable of each second-order variable.
    """
    logger.debug("Generating test distribution.")
    names = config.factory.one(*program.variables)
    so_vars: Dict[str, str] = {}  # second order variables
    for variable in program.variables:
        new_var = names.fresh_variable(so_vars.keys())
        so_vars[new_var] = variable
    boolean = {variable for variable, typ in program.variables.items() if isinstance(typ, BoolType)}
    dist = GFMeasure.diagonal(config.factory, so_vars, boolean)
    logger.debug("Test distribution is %s with second order variables %s",
                 dist, so_vars)
    return dist, so_vars


def check_equivalence(
        program: Program,
        other_program: Program,
        config: ForwardAnalysisConfig,
        analyzer: Analyzer
) -> EquivalenceAnswer:
    """
    Compares the second-order generating functions of two programs: both run on a test distribution
    that stands for every input at once, and a solver decides whether the two outputs are equal.

    The answer is *raw*: it says what holds for the two computed distributions, not for the programs. If an analysis
    inside the check is only a bound (``upper_bound_by_superinvariant`` for an invariant, unrolling), equality proves
    one direction only, and "different" proves nothing. A sound verdict needs the guarantees of the two analyses and a
    witness; use :func:`prodigy.analysis.equivalence.verdict.compare` (or
    :func:`~prodigy.analysis.equivalence.verdict.run_check` and :func:`~prodigy.analysis.equivalence.verdict.decide`)
    for it.

    * :class:`Equal`: the computed distributions are equal, under the parameter values of its
      ``constraints`` (empty if always).
    * :class:`Different`: the solver found no way to make them equal; its ``counterexample`` is an input on
      which they differ (a candidate for a witness, no proof).
    * :class:`Undecided`: neither; its ``difference`` is the difference of the two outputs.

    :raises DifferentVariablesError: if the programs declare different variables.
    :raises CheckNotImplemented: if a step of the check needs a finite measure (a limitation of the check).
    :param program: The first program
    :param other_program: The second program
    :param config: The configuration.
    :param analyzer: The analyzer.
    """

    logger.debug("Checking equivalence.")

    # Programs with different variables cannot be compared state by state; that is no refutation.
    differ = different_variables(program, other_program)
    if differ is not None:
        logger.info("The two programs have different variable sets, prog: %s, other: %s",
                    program.variables.keys(), other_program.variables.keys())
        raise DifferentVariablesError(differ)
    try:
        # the second-order generating functions are candidate measures: only the case splits prove convergence,
        # as in every candidate check (#393, #398)
        with known_convergent_series(False):
            return _check_equivalence(program, other_program, config, analyzer)
    except NonFiniteMarginalError as exc:
        raise CheckNotImplemented(
            "a step of the check for every input needs a finite measure, but the check works on a generating "
            f"function with infinite mass ({exc})") from exc


def _check_equivalence(
        program: Program,
        other_program: Program,
        config: ForwardAnalysisConfig,
        analyzer: Analyzer
) -> EquivalenceAnswer:
    # Now we have to generate an infinite state parametrized distribution for every program variable.
    test_dist, new_vars = generate_equivalence_test_distribution(program, config)
    # The parameters of both programs are unknown constants of the test distribution: an engine that
    # takes the symbols of a distribution for its variables (GiNaC) needs them, e.g. for `iid` (#403).
    params = program.parameters.keys() | other_program.parameters.keys()
    test_dist = test_dist.with_parameters(*sorted(params))
    # the other program first: the callers read the bound kinds of the two analyses in this order
    other_posterior = _posterior(other_program, test_dist, new_vars, config, analyzer)
    if config.show_intermediate_steps:
        print(f"\n{Style.YELLOW} Compute the posterior of the program. {Style.RESET}")
    posterior = _posterior(program, test_dist, new_vars, config, analyzer)
    diff = posterior[0] - other_posterior[0]
    answer, dist_candidates, err_candidates = _solve(config, params, posterior, other_posterior)
    if answer is False:
        logger.debug("Equivalence refuted.")
        state = diff.some_state()[0]
        return Different(State({var: state[sym] for sym, var in new_vars.items()}))
    if answer is True:
        return _common_solutions(dist_candidates, err_candidates, diff)
    logger.debug("Equivalence unknown.")
    return Undecided(diff)


def _solve(config: ForwardAnalysisConfig, params: AbstractSet[str], posterior: Outputs, other: Outputs
           ) -> Tuple[Optional[bool], List[Solution], List[Solution]]:
    """Whether the two outputs and the two violation masses can be equal (three-valued: False if one of them
    cannot, True if both can), and the parameter values under which each of them is."""
    solver = SolverType.make(config.solver_type)
    dist_is_solution, dist_candidates = solver.solve(posterior[0].with_parameters(*params),
                                                     other[0].with_parameters(*params))
    err_is_solution, err_candidates = solver.solve(posterior[1].with_parameters(*params),
                                                   other[1].with_parameters(*params))
    return dist_is_solution and err_is_solution, dist_candidates, err_candidates


def _posterior(program: Program, test_dist: Measure, new_vars: Dict[str, str], config: ForwardAnalysisConfig,
               analyzer: Analyzer) -> Outputs:
    """The output of ``program`` on the second-order test distribution, and its violation mass."""
    logger.debug("Compute the posterior of %s ...", program)
    zero = GFMeasure.empty(config.factory, *(program.variables | new_vars.keys()))
    posterior, error = analyzer(program.instructions, ProgramInfo(program, so_vars=frozenset(new_vars.keys())),
                                test_dist, zero, config)
    logger.debug("posterior:\n%s", posterior)
    return function_of(posterior, _COMPARISON), function_of(error, _COMPARISON)


def _common_solutions(dist_candidates: List[Solution], err_candidates: List[Solution],
                      diff: GeneratingFunction) -> EquivalenceAnswer:
    """The parameter values under which both the distributions and their violation masses are equal, given the
    solutions of each equation (an empty list: equal for all values)."""
    if not dist_candidates:
        logger.debug("Posterior equivalence validated.")
        return Equal(err_candidates)
    if not err_candidates:
        logger.debug("Posterior error validated.")
        return Equal(dist_candidates)
    logger.debug("Matching individual solutions\n%s\n%s", dist_candidates, err_candidates)
    res_both: List[Solution] = []
    for dist_sol, err_sol in itertools.product(dist_candidates, err_candidates):
        to_be_solved = [var - constr for var, constr in dist_sol.items() | err_sol.items()]
        logger.debug("Solving the equation system: %s", to_be_solved)
        res_both += sympy.solve(to_be_solved if len(to_be_solved) > 1 else to_be_solved[0], dict=True)
        logger.debug("Current partial solution space: %s", res_both)
    if not res_both:
        # Each of the two equations has solutions, but no parameter values solve both. That is no
        # counterexample (there is no input to show), so the answer stays open (#395).
        logger.debug("No common solution of the distribution and error constraints.")
        return Undecided(diff)
    logger.debug("Equivalence validated.")
    return Equal(res_both)
