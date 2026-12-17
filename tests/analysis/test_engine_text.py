"""Engine values are turned into text without ``str`` (LaTeX while ``use_latex`` is active, #445, #465)."""
import pytest
import sympy

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.distribution.errors import ZeroConditioningError
from prodigy.distribution.gf.rules.equality import engine_text, sympify_engine_string


def test_engine_text_of_a_distribution_is_not_latex():
    config = ForwardAnalysisConfig(engine=ForwardAnalysisConfig.Engine.SYMPY, use_latex=True)
    with config.activate():
        dist = config.factory.from_expr("(1/2)*x**2/(1 - y/2)", "x", "y")
        assert "\\" not in engine_text(dist)
        assert sympify_engine_string(engine_text(dist), ["x", "y"]) == sympy.sympify("x**2/(2 - y)")
        # the positivity check of the conditioning reads the mass as a result, not as LaTeX
        nothing = config.factory.from_expr("0", "x")
        assert nothing.condition(config.factory.from_expr("1/2")).is_zero().proven
        with pytest.raises(ZeroConditioningError):
            nothing.condition(config.factory.from_expr("1"))
