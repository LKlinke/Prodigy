"""
The rules for exponential and logarithmic polynomials (#323) in ``prodigy.distribution.gf.rules.exp_polynomial`` and
``log_polynomial``: their signs, masses and factors, their integrals on the SymPy engine
(``prodigy.distribution.gf.sympy.integration``), and how values with Euler's number are written. The
counter operators (``Distribution.weighted``) that use them are tested in ``tests/analysis/test_counter_operators.py``.
"""
from fractions import Fraction

import pytest
import sympy

from prodigy.distribution.engine_text import parse_value
from prodigy.distribution.gf.rules import exp_polynomial
from prodigy.distribution.gf.rules.equality import decide_equal, sympy_text
from prodigy.distribution.gf.rules.exp_polynomial import (entire_exp_polynomial, exp_polynomial_nonneg,
                                                           independent_factors)
from prodigy.distribution.gf.sympy import integration
from prodigy.distribution.gf.sympy.integration import analytic_at_zero, integral_from_zero
from prodigy.distribution.gf.rules.log_polynomial import log_form_mass, log_form_nonneg

k, x, ok, stop = sympy.symbols("k x ok stop")
YULE_SIMON_INVARIANT = "-log(1-red) + stop*(-log(1-red) + log(1-red)/red + 1)"


def _equal(value, expected) -> bool:
    # read back as Prodigy reads results: Euler's number must be written exp(1), not E (a symbol for parse_value)
    parsed = parse_value(value)
    parsed = parsed.xreplace({s: sympy.Symbol(s.name) for s in parsed.free_symbols})  # without assumptions
    return decide_equal(parsed, sympy.S(expected)) is True


def test_integral_from_zero():
    variables = [k, x]
    assert decide_equal(integral_from_zero(sympy.exp(k / 2), k, variables), 2 * sympy.exp(k / 2) - 2) is True
    assert decide_equal(integral_from_zero(k ** 2 * x, k, variables), k ** 3 * x / 3) is True
    integral = integral_from_zero(k ** 3 * sympy.exp(-k) / (2 - x), k, variables)
    assert decide_equal(sympy.diff(integral, k), k ** 3 * sympy.exp(-k) / (2 - x)) is True
    assert integral.subs(k, 0) == 0
    # not an exponential polynomial: SymPy proposes -log(k - 2), taken as -log(2 - k) (analytic at 0)
    assert decide_equal(integral_from_zero(1 / (2 - k), k, variables), sympy.log(2) - sympy.log(2 - k)) is True
    assert integral_from_zero(sympy.exp(k) / (2 - k), k, variables) is None  # Ei: not certified
    assert integral_from_zero(sympy.exp(k * x), k, variables) is None  # the rate is not a number


def test_integral_from_zero_rejects_a_wrong_proposal(monkeypatch):
    # the formula is only a proposal: a wrong antiderivative fails the derivative check
    monkeypatch.setattr(integration, "_integral_of_term", lambda n, c, var: 2 * var ** (n + 1))
    assert integral_from_zero(sympy.exp(k / 2), k, [k]) is None


def test_integration_constant_is_minus_the_value_at_zero(monkeypatch):
    # an antiderivative g with any constant: g - g(0) is the integral from 0
    monkeypatch.setattr(integration, "_integral_of_term",
                        lambda n, c, var: sympy.exp(c * var) / c + 7 if c != 0 else var ** (n + 1) / (n + 1) + 7)
    assert decide_equal(integral_from_zero(sympy.exp(k / 2), k, [k]), 2 * sympy.exp(k / 2) - 2) is True


def test_integral_with_a_wrong_constant_from_the_cas_is_corrected(monkeypatch):
    monkeypatch.setattr(integration.sympy, "integrate", lambda f, var: -sympy.log(var - 2) + 5)
    assert decide_equal(integral_from_zero(1 / (2 - k), k, [k]), sympy.log(2) - sympy.log(2 - k)) is True


def test_wrong_antiderivative_from_the_cas_is_rejected(monkeypatch):
    monkeypatch.setattr(integration.sympy, "integrate", lambda f, var: -sympy.log(2 - 2 * var))
    # the partial fractions propose the right antiderivative after the rejected one (#237)
    assert decide_equal(integral_from_zero(1 / (2 - k), k, [k]), -sympy.log(1 - k / 2)) is True
    monkeypatch.setattr(integration, "_rational_antiderivative", lambda *args: None)
    assert integral_from_zero(1 / (2 - k), k, [k]) is None


def test_analytic_at_zero():
    assert analytic_at_zero(sympy.exp(k / 2) / (2 - x), [k, x])
    assert analytic_at_zero(sympy.log(1 - k), [k])
    assert not analytic_at_zero(sympy.log(k), [k])
    assert not analytic_at_zero((sympy.exp(k) - 1) / k, [k])  # removable singularity: not by construction
    assert not analytic_at_zero(1 / (1 - sympy.Symbol("p")), [k])  # p = 1 is possible


@pytest.mark.parametrize("expr, expected", [
    ("(k/2 - 1)*exp(k/2) + 1", True),
    ("exp(k/2) - 1", True),
    ("exp(k/2) - k", False),  # coefficient of k: 1/2 - 1
    ("(k - 3)*exp(k)", False),  # coefficient (m - 3)/m!
    ("(k - 3)*exp(k) + 3 + 2*k + k^2/2", True),  # the first three coefficients cancel to 0
    ("(k^2 - 5*k + 7)*exp(k)", False),  # r(m) = m^2 - 6m + 7 < 0 for m = 3, 4: found below Cauchy's bound
    ("ok*exp(k/2)*(1 + stop/2) + (k/2 - 1)*exp(k/2) + 1", True),
    ("ok*exp(k/2) - stop", False),
    ("exp(-k)", None),  # negative rate: not decided
    ("exp(k/2)*exp(x)", None),  # two exponentials
    ("p*exp(k)", None),  # a parameter
    ("exp(k)/(2 - x)", None),  # not a polynomial in x
])
def test_exp_polynomial_nonneg(expr, expected):
    assert exp_polynomial_nonneg(parse_value(expr), ["k", "x", "ok", "stop"]) is expected


def test_entire_exp_polynomial():
    assert entire_exp_polynomial(parse_value("(k/2 - 1)*exp(k/2) + 1 + x"), ["k", "x"])
    assert not entire_exp_polynomial(parse_value("exp(k)/(2 - x)"), ["k", "x"])
    assert not entire_exp_polynomial(parse_value("1/(1 - k)"), ["k"])


def test_cancelled_rational_difference_is_proven_different():
    assert decide_equal(sympy.exp(k) + 1, sympy.exp(k)) is False
    assert decide_equal(sympy.exp(k) + 1, sympy.exp(k) + 1) is True


def test_sympy_text_writes_exp_1():
    assert sympy_text(sympy.E - 2) in ("-2 + exp(1)", "exp(1) - 2")
    assert _equal(sympy_text((sympy.E - 2) * x), (sympy.E - 2) * x)


@pytest.mark.parametrize("expr, expected", [
    (YULE_SIMON_INVARIANT, True),
    ("-log(1-red)/red", True),
    ("log(1-red)", False),
    ("log(1-red)/red", False),
    ("-log(1-red) - red - red^2", False),  # coefficient of red^2: 1/2 - 1
    ("-log(1-red/2) - red/2 - red^2/8", True),  # the first two coefficients cancel to 0
    ("(1-red)*log(1-red) + red", True),
    ("-log(1-2*red)", None),  # radius 1/2: not in the class
    ("-log(1-red)/red^2", None),  # not a power series
    ("-log(1-red) + p", None),  # a parameter
])
def test_log_form_nonneg(expr, expected):
    assert log_form_nonneg(parse_value(expr), ["red", "stop"]) is expected


@pytest.mark.parametrize("expr, expected", [
    ("-log(1-red/2) - red/2 - red^2/8", (True, sympy.log(2) - sympy.Rational(5, 8))),
    ("(1-red)*log(1-red) + red", (True, 1)),  # Q(1) = 0: the mass is P(1)
    ("-log(1-red)", (False, None)),
    (YULE_SIMON_INVARIANT, (False, None)),
])
def test_log_form_mass(expr, expected):
    finite, mass = log_form_mass(parse_value(expr), ["red", "stop"])
    assert finite is expected[0]
    assert (mass is None) if expected[1] is None else decide_equal(sympy.S(mass), sympy.S(expected[1])) is True


def test_independent_factors():
    j = sympy.Symbol("j")
    factors = independent_factors(sympy.exp(k / 2) * ok * 3 / (2 - j), ["k", "ok", "j"])
    assert factors is not None and len(factors) == 3  # 3*ok, exp(k/2), 1/(2 - j)
    assert decide_equal(sympy.Mul(*factors), sympy.exp(k / 2) * ok * 3 / (2 - j)) is True
    assert independent_factors(sympy.exp(k / 2) / (2 - k), ["k"]) is None
    assert independent_factors(sympy.exp(k / 2) + 1 / (2 - j), ["k", "j"]) is None


@pytest.mark.parametrize("name", ["pow", "S", "I", "pi", "E"])
def test_evt_modules_parse_strings_with_protected_names(name):
    """String inputs with variables named like builtins or constants stay symbols (#373)."""
    finite, mass = log_form_mass(f"{name}/3 + log(1 - {name}/2)", [name])
    assert finite is True and mass is not None
    assert decide_equal(sympy.S(mass), sympy.Rational(1, 3) + sympy.log(sympy.Rational(1, 2))) is True
    assert entire_exp_polynomial(f"exp({name}/2)*{name}", [name]) is True
    assert exp_polynomial_nonneg(f"exp({name}/2)*{name}", [name]) is not False


def test_fraction_of_is_exact_and_rejects_irrationals():
    # no round trip through a string (#373)
    assert exp_polynomial.fraction_of(sympy.Rational(-3, 7)) == Fraction(-3, 7)
    assert exp_polynomial.fraction_of(sympy.Integer(5)) == Fraction(5)
    with pytest.raises(ValueError):
        exp_polynomial.fraction_of(sympy.pi)
    with pytest.raises(ValueError):
        exp_polynomial.fraction_of(sympy.Symbol("p"))
