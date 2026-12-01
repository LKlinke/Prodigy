import logging
from typing import Tuple, Optional, List, Dict

import sympy

from prodigy.analysis.solver.solver import Solver
from prodigy.distribution import Distribution
from prodigy.distribution.equality import sympify_distribution
from prodigy.util.logger import log_setup


class SympySolver(Solver):
    logger = log_setup("SympySolver", logging.DEBUG)

    # One return per outcome of the solver.
    # pylint: disable-next=too-many-return-statements
    def solve(self, f: Distribution, g: Distribution) -> Tuple[Optional[bool], List[Dict[sympy.Expr, sympy.Expr]]]:
        self.logger.debug("Check %s == %s", f, g)
        s_variables = {sympy.Symbol(var) for var in f.get_variables() | g.get_variables()}
        s_parameters = {sympy.Symbol(param) for param in f.get_parameters() | g.get_parameters()}
        self.logger.debug("Parameters: %s \t Variables: %s", s_parameters, s_variables)
        s_equation = sympify_distribution(f - g)

        if s_parameters:

            try:
                solutions = sympy.solve_undetermined_coeffs(s_equation, s_parameters, *s_variables,
                                                            dict=True, particular=True)

                # validate solutions:
                # no solutions or infinitely many found.
                if not len(solutions) > 0:
                    if s_equation.equals(0):
                        self.logger.debug("All parameter value combinations are valid.")
                        return True, []
                    self.logger.debug("No solutions exist.")
                    return False, []

                # at least one solution found
                for sol in solutions:
                    for _, val in sol.items():
                        if not val.free_symbols <= s_parameters:
                            self.logger.info("SympySolver produced the invalid result %s.", sol)
                            return None, []
                self.logger.debug("solutions found: %s", solutions)
                return True, solutions

            except NotImplementedError as e:
                if "no valid subset found" in str(e):
                    self.logger.info("No solution for %s", s_equation)
                    return False, []

        else:
            is_equal = s_equation.equals(0)
            if is_equal is None:
                self.logger.debug("Could not determine equality of %s and %s", f, g)
                return None, []
            if is_equal is False:
                self.logger.debug("no solutions exist for %s == %s ", f, g)
                return False, []
            if is_equal:
                self.logger.debug("Validated %s == %s", f, g)
                return True, []

        raise RuntimeError("This should not be reachable")

    def __str__(self) -> str:
        return "SympySolver"
