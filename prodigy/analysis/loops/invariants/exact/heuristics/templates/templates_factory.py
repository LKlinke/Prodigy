from enum import Enum
from typing import Any

from prodigy.analysis.loops.invariants.exact.heuristics.templates.polynomial_function import PolynomialEnumeration
from prodigy.analysis.loops.invariants.exact.heuristics.templates.rational_function import RationalFunctionMaxDeg
from prodigy.analysis.loops.invariants.exact.heuristics.templates.templates import TemplateHeuristic


class TemplateHeuristics(Enum):
    DEFAULT = RationalFunctionMaxDeg
    POLY = PolynomialEnumeration

    @staticmethod
    def create(h_type: 'TemplateHeuristics', *args: Any, **kwargs: Any) -> TemplateHeuristic:
        return h_type.value(*args, **kwargs)
