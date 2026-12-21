"""
The proof obligations of the loop rules (``prodigy.distribution.gf.rules.obligations``, #552): the chains decide
each class of their rules, a refutation carries its witness, a chain is at least as strong as each of its rules,
and ``to_product_form`` recognises periods > 1 (``docs/source/loop-rules.md`` §7). The chains take distributions
(no text, #572 PR 10): the inputs are built with ``from_expr`` of the SymPy engine.
"""
import random
from fractions import Fraction

import pytest
import sympy

from prodigy.language.engine_text import to_engine_text

from prodigy.distribution import Refuted
from prodigy.distribution.gf.rules import obligations
from prodigy.distribution.gf.rules.coefficient_signs import nonneg_by_construction
from prodigy.distribution.gf.rules.exp_polynomial import exp_polynomial_nonneg
from prodigy.distribution.engine_text import parse_value
from prodigy.distribution.gf.rules.obligations import decide_finite_mass, decide_nonneg, leq
from prodigy.distribution.gf.sympy.engine import SympyGF
from prodigy.distribution.values import NegativeCoefficient
from prodigy.distribution.gf.rules.positivity.dominant_root_rejection import DominantRootHeuristic
from prodigy.distribution.gf.rules.positivity.rational_function import RationalFunctionDenomSign
from prodigy.distribution.gf.rules.product_form import ProductFormSeries, rational_mass, to_product_form
from tests.distribution.engines import three_valued

X = ["x"]
XY = ["x", "y"]


def gf(expression, variables=XY):
    """The distribution of ``expression`` in ``variables`` on the SymPy engine; other names are parameters."""
    return SympyGF.from_expr(expression, *variables)


def mass_of(expression):
    """The mass of ``expression`` as SymPy, for comparisons with the expected values."""
    return sympy.sympify(to_engine_text(gf(expression).mass()).replace("^", "**"))


# -- to_product_form: periods > 1 --------------------------------------------------------------------------------

def _random_binomials(rng):
    """``(rate, period)`` per variable with a rate that is a p-th power, which ℚ-factorisation splits."""
    return [(Fraction(rng.randint(1, 4), rng.randint(1, 4)) ** p, p) for p in (rng.randint(2, 4), rng.randint(1, 3))]


def test_product_form_with_periods_above_one_is_recognised():
    rng = random.Random(552)
    for _ in range(20):
        (rx, px), (ry, py) = _random_binomials(rng)
        expression = f"(1 + x*y) / ((1 - ({rx})*x^{px}) * (1 - ({ry})*y^{py}))"
        numerator, denominator = to_product_form(expression, XY)
        assert [Fraction(r) for r in denominator.r] == [rx, ry] and list(denominator.p) == [px, py]
        series = ProductFormSeries(XY, denominator)
        assert sympy.simplify(sympy.sympify(series.to_expr(numerator).replace("^", "**"))
                              - sympy.sympify(expression.replace("^", "**"))) == 0


@pytest.mark.parametrize("expression", ["x/(1-x^2)", "1/((1-c^2)*(1-x^2))", "1/(4-x^2)", "x/(2*(1-x^3))"])
def test_split_binomials_are_one_factor(expression):
    form = to_product_form(expression, ["x", "c"])
    assert form is not None and max(form[1].p) > 1


@pytest.mark.parametrize("expression", ["1/(1+x)", "1/(1-x)^2", "1/(1-x*y)", "1/((1-x)*(1+x^2))"])
def test_no_product_form_stays_none(expression):
    # a negative rate, a square, a factor in two variables, a part with three terms
    assert to_product_form(expression, XY) is None


# -- nonneg --------------------------------------------------------------------------------------------------------

def test_a_refutation_needs_a_witness():
    with pytest.raises(ValueError, match="witness"):
        Refuted("no witness", None)


@pytest.mark.parametrize("expression, state, coefficient", [
    ("(1 - 2*x)/(1 - x^2)", {"x": 1}, "-2"),  # product form with period 2
    ("1 - x/2 + p*x^2", {"x": 1}, "-1/2"),  # polynomial with a parameter
    ("1 - y/2 + p*x^2", {"x": 0, "y": 1}, "-1/2"),  # a state names every variable, in their order
])
def test_refutations_name_the_negative_coefficient(expression, state, coefficient):
    variables = X if "y" not in expression else XY
    verdict = decide_nonneg(gf(expression, variables), variables)
    assert verdict.refuted
    assert verdict.witness.state == state and sympy.sympify(verdict.witness.coefficient) == sympy.sympify(coefficient)


@pytest.mark.parametrize("expression", [
    "x/(1-x^2)",  # the super-invariants of the sandwich (loop-rules.md §7)
    "(1 + x^3)/((1 - x^2/4)*(1 - y^2))",
    "5/(2 - x) + p^2*(1/2 + x^5/2)",  # by construction, with a parameter
    "exp(x/2)*(1 + x)",  # exponential polynomial
    "exp(x/2)/(2 - y)",  # independent factors
])
def test_proofs(expression):
    assert decide_nonneg(gf(expression), XY).proven


def test_rule_refutations_carry_the_rule_as_argument():
    # the roots of 1 + x + x^2 of least modulus are not real, so the series has a negative coefficient; no rule
    # before the configured one decides it
    rule = DominantRootHeuristic(variables=X)
    verdict = decide_nonneg(gf("1/(1 + x + x^2)", X), X, rule=rule)
    assert verdict.refuted and isinstance(verdict.witness, NegativeCoefficient)
    # the rule names no state; the engine's coefficients give the first negative one as the witness
    assert "DominantRootHeuristic" in verdict.reason and verdict.witness.state == {"x": 1}


def _random_rational(rng):
    def poly(variable):
        return " + ".join(f"({rng.randint(-2, 3)}/{rng.randint(1, 3)})*{variable}^{k}" for k in range(rng.randint(1, 3)))
    rate = Fraction(rng.randint(1, 3), rng.randint(2, 5))
    period = rng.randint(1, 3)
    choices = [f"({poly('x')}) / (1 - ({rate})*x^{period})",
               f"({poly('x')}) * ({poly('y')})",
               f"1/({rng.randint(2, 4)} - x - y) + {poly('x')}",
               f"({poly('x')}) / (1 - ({rate})*x^{period}) / (1 - y/2)"]
    return rng.choice(choices)


def test_the_chain_is_at_least_as_strong_as_each_rule():
    """Results may only become stronger: wherever one of the rules of the chain decides, the chain decides alike."""
    rng = random.Random(1)
    for _ in range(40):
        expression = _random_rational(rng)
        verdict = three_valued(decide_nonneg(gf(expression), XY))
        if nonneg_by_construction(expression, XY):
            assert verdict is True, expression
        if RationalFunctionDenomSign(None, variables=XY).is_positive(expression) is True:
            assert verdict is True, expression
        form = to_product_form(expression, XY)
        if form is not None:
            exact = ProductFormSeries(XY, form[1]).first_negative(form[0]) is None
            assert verdict is exact, expression
        rule = exp_polynomial_nonneg(parse_value(expression), XY)
        if rule is not None:
            assert verdict is rule, expression


def test_leq_proves_and_refutes():
    verdict = leq(gf("x", X), gf("1/(1 - x)", X), X)
    assert verdict.proven and verdict.reason
    refuted = leq(gf("1/(1 - x)", X), gf("x", X), X)
    assert refuted.refuted and refuted.witness.state == {"x": 0}


def test_leq_decides_differences_that_cancel_to_lowest_terms():
    # The class of #557: c*(1+qx)(1+q²x²)/(1-q⁴x⁴) is c/(1-qx) in lowest terms, so the difference to (c+d)/(1-qx)
    # is d/(1-qx) after cancelling; with a shared summand in y no rule decides the given form, the chain decides
    # it in lowest terms, both ways, and a refutation names its coefficient.
    rng = random.Random(557)
    for _ in range(6):
        c, q = Fraction(rng.randint(1, 5), rng.randint(2, 6)), Fraction(1, rng.randint(2, 4))
        d = Fraction(rng.choice((-1, 1)) * rng.randint(1, 5), rng.randint(2, 6))
        lower = f"({c})*(1 + ({q})*x)*(1 + ({q * q})*x^2)/(1 - ({q ** 4})*x^4) + y/(2 - y)"
        upper = f"({c + d})/(1 - ({q})*x) + y/(2 - y)"
        verdict = leq(gf(lower), gf(upper), XY)
        assert three_valued(verdict) is (d > 0), (lower, upper, verdict)
        # the difference as written (the engine's subtraction may cancel it already)
        written = decide_nonneg(gf(f"{upper} - ({lower})"), XY)
        assert three_valued(written) is (d > 0), (lower, upper, written)
        assert "in lowest terms" in written.reason or written.proven
        for refuted in (verdict, written):
            if d < 0:
                assert refuted.witness is not None and sympy.sympify(refuted.witness.coefficient) < 0


# -- finite mass ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("expression, value", [
    ("1/(2 - x)", 1),
    ("x/(4 - x^2)", Fraction(1, 3)),  # product form with period 2
    ("x*exp(x/2)", "exp(1/2)"),  # entire exponential polynomial
    ("1/((2 - x)*(3 - y))", Fraction(1, 2)),  # independent factors
    ("(1 + y/3)/(1 - 3*x/5)", Fraction(10, 3)),
    ("(1 - x^4)/(4*(1 - x))", 1),  # removable pole at 1
])
def test_finite_masses(expression, value):
    assert decide_finite_mass(gf(expression), XY).proven
    assert sympy.simplify(mass_of(expression) - sympy.sympify(str(value))) == 0


@pytest.mark.parametrize("expression", ["x/(1-x^2)", "(1+x)/(1-2*x)", "1/(1-x-x^2)", "1/(1 - (x + y)/2)"])
def test_infinite_masses_are_refuted_with_an_argument(expression):
    verdict = decide_finite_mass(gf(expression), XY)
    assert verdict.refuted and verdict.witness


def test_the_mass_chain_agrees_with_pringsheim():
    rng = random.Random(2)
    for _ in range(30):
        rate = Fraction(rng.randint(1, 5), rng.randint(1, 5))
        expression = f"(1 + x^{rng.randint(0, 3)}) / (1 - ({rate})*x^{rng.randint(1, 3)}) / (2 - y)"
        verdict = decide_finite_mass(gf(expression), XY)
        reference = rational_mass(expression, XY)
        if reference == float("inf"):
            assert verdict.refuted, expression
        else:
            assert verdict.proven and Fraction(str(mass_of(expression))) == reference, expression


def test_parameters_are_undecided():
    assert decide_finite_mass(gf("1/(1 - p*x)", X), X).undecided


# -- the entry points of the Distribution interface ------------------------------------------------------------------

def test_distribution_entry_points(factory):
    dist = factory.from_expr("x/(4 - x^2)", "x")
    assert dist.is_non_negative().proven
    assert dist.has_finite_mass().proven
    assert sympy.sympify(to_engine_text(dist.mass())) == sympy.Rational(1, 3)
    signed = factory.from_expr("(1 - 2*x)/(1 - x^2)", "x")
    assert signed.is_non_negative().witness.state == {"x": 1}


def test_obligations_module_exports():
    assert set(obligations.__all__) >= {"decide_nonneg", "decide_finite_mass", "leq"}
