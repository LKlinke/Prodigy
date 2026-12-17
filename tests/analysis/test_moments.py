"""
The variance and the covariance as derived queries (:mod:`prodigy.analysis.moments`, #572 PR 8): composed of
``integral`` and ``mass`` on every engine, for generic members of the classes (finite, infinite, with parameters).
"""
import pytest

from prodigy.analysis.moments import covariance, variance
from prodigy.distribution.errors import NonFiniteMarginalError, known_convergent_series
from prodigy.distribution.printing import print_result
from prodigy.language.ppy_parser import parse_ppy_expr

P = parse_ppy_expr  # pylint: disable=invalid-name


def _printed(value):
    return print_result(value).text


@pytest.mark.parametrize("text, variance_x", [("(1/2 + 1/2 * x)^4", "1"), ("1/2 / (1 - 1/2 * x)", "2"),
                                              ("1/3 * x + 2/3 * x^4", "2")])
def test_variance_of_one_variable(factory, text, variance_x):
    assert _printed(variance(factory.from_expr(text, "x"), P("x"), "Var[x]")) == variance_x


def test_covariance_of_dependent_and_independent_variables(factory):
    dependent = factory.from_expr("1/2 + 1/2 * x * y", "x", "y")
    independent = factory.from_expr("(1/2 + 1/2 * x) * (1/2 + 1/2 * y)", "x", "y")
    assert _printed(covariance(dependent, P("x"), P("y"), "Cov[x, y]")) == "1/4"
    assert _printed(covariance(independent, P("x"), P("y"), "Cov[x, y]")) == "0"


def test_variance_needs_mass_one(factory):
    with pytest.raises(NotImplementedError, match=r"Var\[x\] needs a distribution of mass 1, but the mass is 1/2"):
        variance(factory.from_expr("1/4 + 1/4 * x", "x"), P("x"), "Var[x]")


def test_variance_with_an_infinite_mean(factory):
    """1 - sqrt(1 - x): mass 1, infinite mean (as the first return time of a symmetric random walk), inside an
    analysis, which knows that the series converges."""
    dist = factory.from_expr("1 - (1 - x)^(1/2)", "x")
    message = r"Var\[x\] is undefined: the expected value of an operand"
    with known_convergent_series(True), pytest.raises(NonFiniteMarginalError, match=message):
        variance(dist, P("x"), "Var[x]")
