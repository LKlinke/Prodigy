"""
``Distribution.weighted`` (#572, PR 9) on generic members of its classes: the form recognition of
:mod:`prodigy.language.expression_forms` on random simple fractions, the case split on random finite supports, the
operator of ``α + Σ β/(k + a)`` against the case split, and an integral that no engine computes (#611).
"""
import random
from fractions import Fraction

import pytest
import sympy

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.distribution.errors import NotAProbabilityError
from prodigy.distribution.gf.rules.equality import decide_equal, sympify_distribution
from prodigy.language.expression_forms import (SimpleFractions, is_probability_on_naturals, quotient_of_variables,
                                               simple_fractions)
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.distribution.engines import ENGINES

k = sympy.Symbol("k")
SEEDS = range(12)


def _random_fractions(rng: random.Random) -> SimpleFractions:
    """Simple fractions with 1-3 distinct poles at -1 … -6 and small rational coefficients (β ≠ 0)."""
    shifts = sorted(rng.sample(range(1, 7), rng.randint(1, 3)))
    terms = tuple((Fraction(rng.choice([-3, -2, -1, 1, 2, 3]), rng.randint(1, 4)), a) for a in shifts)
    return SimpleFractions(Fraction(rng.randint(-2, 2), rng.randint(1, 3)), terms)


def _sympy_of(fractions: SimpleFractions) -> sympy.Expr:
    return sympy.Rational(fractions.constant.numerator, fractions.constant.denominator) + sum(
        sympy.Rational(beta.numerator, beta.denominator) / (k + a) for beta, a in fractions.terms)


def _sum(terms) -> str:
    """A sum in the program's syntax without subtractions (a subtraction of naturals is a monus in ``.ppy``, so the
    form recognition accepts one only where it is never negative)."""
    return " + ".join(f"({term})" for term in terms) or "0"


def _ppy(fractions: SimpleFractions) -> str:
    return _sum([str(fractions.constant)] + [f"({beta})/(k + {a})" for beta, a in fractions.terms])


def _polynomial(expr: sympy.Expr) -> str:
    return _sum(f"({coefficient})*k**{power}" for (power,), coefficient in sympy.Poly(expr, k).terms())


@pytest.mark.parametrize("seed", SEEDS)
def test_simple_fractions_are_recognised_in_every_form(seed):
    fractions = _random_fractions(random.Random(seed))
    # as a sum of fractions, and as one fraction with expanded numerator and denominator
    numerator, denominator = sympy.fraction(sympy.cancel(sympy.together(_sympy_of(fractions))))
    for text in (_ppy(fractions), f"({_polynomial(numerator)})/({_polynomial(denominator)})"):
        assert simple_fractions(parse_ppy_expr(text), "k") == fractions, text


@pytest.mark.parametrize("seed", SEEDS)
def test_probability_on_naturals_agrees_with_the_values(seed):
    fractions = _random_fractions(random.Random(seed))
    expr = _sympy_of(fractions)
    # the values up to a bound beyond which every such function is monotone (poles at most at -6)
    values = [expr.subs(k, n) for n in range(60)]
    if is_probability_on_naturals(fractions):
        assert all(0 <= value <= 1 for value in values)
    else:
        assert not all(0 <= value <= 1 for value in values) or not 0 <= sympy.limit(expr, k, sympy.oo) <= 1


def test_quotient_of_variables_is_syntactic():
    assert quotient_of_variables(parse_ppy_expr("x / n")) == ("x", "n")
    assert quotient_of_variables(parse_ppy_expr("(2 * x) / (2 * n)")) is None


def _probability(rng: random.Random) -> SimpleFractions:
    while True:
        fractions = _random_fractions(rng)
        if is_probability_on_naturals(fractions):
            return fractions


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("seed", range(4))
def test_case_split_weights_every_state(engine, seed):
    rng = random.Random(seed)
    fractions = _probability(rng)
    p = _sympy_of(fractions)
    masses = {n: sympy.Rational(rng.randint(1, 5), 20) for n in rng.sample(range(6), 3)}
    config = ForwardAnalysisConfig(engine=engine)
    with config.activate():
        function = config.factory.from_expr(parse_ppy_expr(_polynomial(sum(m * k ** n for n, m in masses.items()))),
                                            "k")
        left, right = function.weighted(parse_ppy_expr(_ppy(fractions)))
    expected = sum(m * p.subs(k, n) * k ** n for n, m in masses.items())
    assert decide_equal(sympify_distribution(left), expected) is True
    assert decide_equal(sympify_distribution(left + right), sympify_distribution(function)) is True


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("seed", range(4))
def test_operator_agrees_with_the_case_split(engine, seed):
    # on a finite support, the operator of the simple fractions and the case split give the same parts
    rng = random.Random(seed)
    fractions = _probability(rng)
    config = ForwardAnalysisConfig(engine=engine)
    with config.activate():
        function = config.factory.from_expr(parse_ppy_expr("(1 + k + k ** 3) / 3"), "k")
        split, _ = function.weighted(parse_ppy_expr(_ppy(fractions)))
        operator, _ = function._weighted_by_operator(("k", fractions), "test")  # pylint: disable=protected-access
    assert decide_equal(sympify_distribution(operator), sympify_distribution(split)) is True


@pytest.mark.parametrize("engine", ENGINES)
def test_a_value_outside_of_zero_and_one_has_a_witness(engine):
    config = ForwardAnalysisConfig(engine=engine)
    with config.activate():
        function = config.factory.from_expr(parse_ppy_expr("(1 + k + k ** 2) / 3"), "k")
        with pytest.raises(NotAProbabilityError, match="is undefined in the state k = 0, which has probability 1/3"):
            function.weighted(parse_ppy_expr("1/k"))


@pytest.mark.parametrize("engine", ENGINES)
def test_an_integral_outside_the_classes_is_not_implemented(engine):
    # the integrand exp(k)/(3 - k) has the antiderivative Ei: the message names the construct and the integrand in the
    # program's syntax, and the reason from the engine
    config = ForwardAnalysisConfig(engine=engine)
    with config.activate():
        function = config.factory.from_expr(parse_ppy_expr("exp(k) / (3 - k) / 3"), "k")
        with pytest.raises(NotImplementedError, match=r"^The probability 1 / \(k \+ 1\) of the probabilistic choice "
                                                      r"depends on the program variable k, .* needs the integral from 0 "
                                                      r"of exp\(k\) / \(3 \* \(3 - k\)\) in k\. This integral is "
                                                      r"not implemented here: \S"):
            function.weighted(parse_ppy_expr("1/(k + 1)"))
