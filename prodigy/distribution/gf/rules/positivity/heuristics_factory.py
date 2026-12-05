from enum import Enum
from typing import Any

from prodigy.distribution.gf.rules.positivity.individual_sum_terms import SumPositivity
from prodigy.distribution.gf.rules.positivity.iterate_terms import IterateTermsHeuristic
from prodigy.distribution.gf.rules.positivity.logical import (
    OrHeuristic, AndHeuristic, NotHeuristic)
from prodigy.distribution.gf.rules.positivity.polynomial_positivity import (
    FinitePolynomialPositivity)
from prodigy.distribution.gf.rules.positivity.positivity import PositivityHeuristic
from prodigy.distribution.gf.rules.positivity.rational_function import SingleRationalFunction, \
    RationalFunctionDenomSign


class PositivityHeuristics(Enum):
    INDIVIDUAL_SUM = SumPositivity
    ITERATE_TERMS = IterateTermsHeuristic
    OR = OrHeuristic
    AND = AndHeuristic
    NOT = NotHeuristic
    POLYNOMIAL = FinitePolynomialPositivity
    TRUE_RAT_FUNC = SingleRationalFunction
    MIXED_RAT_FUNC = RationalFunctionDenomSign
    DEFAULT = RationalFunctionDenomSign

    @staticmethod
    def create(heuristic_type: 'PositivityHeuristics', *args: Any, **kwargs: Any) -> PositivityHeuristic:
        return heuristic_type.value(*args, **kwargs)
