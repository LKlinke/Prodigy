"""
Conformance suite of the engines (#361): one set of contract tests of the ``Distribution`` interface, run on
every engine through the fixture ``factory`` (``tests/conftest.py``). The sections follow #361:

1. ``copy()``, the getters and setters, and the contract of ``with_variables``/``with_parameters``;
2. equality and ``<=``/``<``, including undecidable cases (an engine may answer "cannot decide", never wrong);
3. ``finite_values``, filters, marginals, probabilities and expected values;
4. updates ``+``, ``*``, monus, ``/``, ``%``, ``**``;
5. ``iid`` updates for every distribution of the language, and the factory constructors;
6. iteration of distributions, with the same stable order of the states of finite ones;
7. non-finite values, unknown names and variable/parameter collisions;
8. the same error messages on all engines (#349).

Expected differences between the engines are declared in the section "Declared differences" at the end and
tested as such; nothing is skipped silently. The FLINT rational kernel (``prodigy.distribution.kernel``) is not
an engine, but its operations overlap with the engines' on rational generating functions; the last section
checks that they agree there.
"""
import itertools
import operator
import re
from fractions import Fraction

import pytest
import sympy

from prodigy.distribution import known_convergent_series
from prodigy.distribution.distribution import (NonFiniteMarginalError, State,
                                               ZeroDivisorError)
from prodigy.distribution.kernel.rational import RationalGF
from prodigy.distribution.result import NotRepresentable
from prodigy.language import RealLitExpr
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.distribution.engines import (FACTORY_FUNCTIONS, assignment_arguments, in_common_words, printed, same,
                                        symbolic)

P = parse_ppy_expr  # pylint: disable=invalid-name


def _names(dist):
    return dist.variables, dist.parameters


# --- 1. copy, getters, setters -------------------------------------------------------------------------------


@pytest.fixture(name="dist")
def _dist(factory):
    return factory.parse("p * x * y / 2 + (1 - p) * x*x", "x", "y")


def test_the_names_are_immutable(dist):
    assert all(isinstance(names, frozenset) for names in (*_names(dist), dist.symbols))


def test_copy_is_equal(dist):
    before = _names(dist)
    clone = dist.copy()
    assert clone == dist
    assert _names(clone) == before


def test_copy_of_a_distribution_without_variables_keeps_its_parameters(factory):
    # SymPy's copy read "no variables" as "every symbol is a variable" (#361)
    dist = factory.parse("p", "")
    assert _names(dist.copy()) == (set(), {"p"})


def test_setters_do_not_change_the_receiver(dist):
    before = _names(dist)
    dist.with_variables("x", "z")
    assert _names(dist.with_parameters("p")) == ({"x", "y"}, {"p"})
    assert _names(dist) == before


@pytest.mark.parametrize("function, variables, new_variables, expected", [
    # a variable that is not named becomes a parameter if it occurs (SymPy dropped it, #369)
    ("x*y", ("x", "y"), ("x",), ({"x"}, {"y"})),
    # ... and is dropped if it does not occur
    ("x", ("x", "y"), ("x",), ({"x"}, set())),
    # a parameter that is named becomes a variable (GiNaC raised)
    ("p*x", ("x",), ("x", "p"), ({"x", "p"}, set())),
    # no variables at all (SymPy raised)
    ("x", ("x",), (), (set(), {"x"})),
    # new variables that do not occur
    ("x", ("x",), ("x", "z"), ({"x", "z"}, set())),
])
def test_set_variables_keeps_every_occurring_name(factory, function, variables, new_variables, expected):
    result = factory.parse(function, *variables).with_variables(*new_variables)
    assert _names(result) == expected
    assert same(result, function)


def test_set_parameters_rejects_a_variable(factory):
    # SymPy compared names with symbols and never raised (#369)
    with pytest.raises(ValueError, match="cannot be parameters and variables at the same time"):
        factory.parse("x*y", "x", "y").with_parameters("x")


def test_set_parameters_keeps_every_occurring_name(factory):
    dist = factory.parse("p*x + q*(1-p)", "x")
    assert _names(dist.with_parameters("p")) == ({"x", "q"}, {"p"})
    assert _names(dist.with_parameters()) == ({"x", "p", "q"}, set())
    assert _names(dist.with_parameters("p", "q", "r")) == ({"x"}, {"p", "q", "r"})


def test_variables_and_parameters_of_an_expression(factory):
    assert _names(factory.parse("a*x + (1-a)", "x")) == ({"x"}, {"a"})
    assert _names(factory.parse("x0^3*x1^5/2 + x0*x1/2")) == ({"x0", "x1"}, set())


@pytest.mark.parametrize("name", ["sum", "exp", "sign", "ln", "log", "sqrt"])
def test_names_of_functions_are_variable_names(factory, name):
    dist = factory.parse(f"{name}^3*x^5")
    assert len(dist.variables) == 2
    assert dist.marginal(name).is_equal(factory.parse(f"{name}^3")).proven
    assert dist.assign(name, P(f"{name} + 1")).is_equal(factory.parse(f"{name}^4*x^5")).proven
    assert factory.bernoulli(name, "1/2").is_equal(factory.parse(f"1/2 + 1/2*{name}")).proven
    dist = factory.parse(f"{name}*x", "x")
    assert dist.parameters == {name}
    assert dist.assign("x", P("2")).is_equal(factory.parse(f"{name}*x^2", "x")).proven


# --- 2. equality and order -----------------------------------------------------------------------------------


def test_finite_order(factory):
    whole, half = factory.parse("x^2*y^3"), factory.parse("1/2*x^2*y^3")
    assert (half <= whole).proven
    assert (half < whole).proven
    assert (whole <= half).refuted
    first = factory.parse("1/2*x^2*y^3 + 1/2*x^3*y^2")
    second = factory.parse("1/3*x^2*y^3 + 2/3*x^3*y^2")
    assert (first < second).refuted


def test_infinite_order_refuted_by_a_coefficient(factory):
    # the coefficient of x^5 of the difference is 1/32 - 1/16 < 0 (#441)
    walk, geometric = factory.parse("(1-sqrt(1-x^2))/x"), factory.parse("2/(2-x) - 1")
    assert (walk <= geometric).refuted
    assert (walk < geometric).refuted


def test_undecidable_order_is_not_answered(factory):
    # p*x <= (1-p)*x holds exactly for p <= 1/2: neither proven nor refuted
    smaller, larger = factory.parse("p*x", "x"), factory.parse("(1-p)*x", "x")
    assert smaller.is_less_or_equal(larger).undecided
    assert (smaller <= larger).undecided  # a verdict since #572; UndecidedComparisonError before
    assert smaller.is_less_or_equal(factory.parse("p*x + x/2", "x")).proven  # the difference x/2 is non-negative
    assert factory.parse("x", "x").is_less_or_equal(factory.parse("x/2", "x")).refuted


def test_equality(factory):
    assert factory.parse("exp(x - 1)", "x").is_equal(factory.poisson("x", 1)).proven
    assert factory.parse("p*x", "x") != factory.parse("(1-p)*x", "x")
    # different variables, or a different split into variables and parameters
    assert factory.parse("y*x", "x") != factory.parse("x*y", "y", "x")
    assert factory.parse("x*y").with_variables("x") != factory.parse("x*y").with_variables("y")


def test_comparing_different_parameters_is_an_error(factory):
    with pytest.raises(TypeError, match="Incomparable distributions"):
        factory.parse("p*x", "x").is_less_or_equal(factory.parse("q*x", "x"))


# --- 3. finite support, filters, marginals, queries ----------------------------------------------------------


def test_finite_support(factory):
    dist = factory.parse("1/(2-x) * (y/2 + 1/2)", "x", "y")
    # the other variables stay symbols in the coefficients (parameters), so it needs no marginal (#249)
    support = dist.finite_values("y")
    assert _names(support) == ({"y"}, {"x"})
    assert same(support, dist)
    assert dist.finite_values("x") is None
    assert factory.parse("x/2 + x^3/2", "x").has_finite_support()
    assert not dist.has_finite_support()
    assert not (factory.parse("x^3", "x") * factory.poisson("x", 5)).has_finite_support()


@pytest.mark.parametrize("function, variables, condition, expected", [
    ("0", ("x", "y"), "x * 3 < 25 * y", "0"),
    ("(1-sqrt(1-c^2))/c", ("c",), "c <= 5", "c/2 + c^3/8 + c^5/16"),
    ("(1-sqrt(1-c^2))/c", ("c",), "3 + 2 < 10", "(1-sqrt(1-c^2))/c"),
    ("1/2*x*c + 1/4*x^2 + 1/4", ("x", "c"), "x * c < 123", "1/2*x*c + 1/4*x^2 + 1/4"),
    ("(1-sqrt(1-c^2))/c", ("c", "x", "z"), "x * z <= 10", "(1-sqrt(1-c^2))/c"),
    ("(c/2 + c^3/2) * (1-sqrt(1-x^2))/x", ("c", "x"), "c * c <= 5", "c/2 * (1-sqrt(1-x^2))/x"),
    ("1/2*x*y + 1/2*y", ("x", "y"), "y * x < 5", "1/2*x*y + 1/2*y"),
    ("1/10*x^5 + 2/10*x^6 + 3/10*x^7 + 4/10*x^8", ("x",), "x % 3 == 2", "1/10*x^5 + 4/10*x^8"),
    ("p*x + (1-p)", ("x",), "x == 1", "p*x"),
    ("p*x + (1-p)/2*x^2 + (1-p)/2", ("x",), "not x == 1", "(1-p)/2*x^2 + (1-p)/2"),
])
def test_filter(factory, function, variables, condition, expected):
    assert factory.parse(function, *variables).restrict(P(condition)).is_equal(factory.parse(expected, *variables)).proven


def test_filter_state(factory):
    dist = factory.parse("1/2*x*y + 1/2", "x", "y")
    assert dist.restrict_to(State({"x": 1})).is_equal(factory.parse("1/2*x*y", "x", "y")).proven


def test_marginal(factory):
    dist = factory.uniform("x", "0", "10") * factory.binomial("y", n="10", p="1/2")
    assert dist.marginal("x").is_equal(factory.uniform("x", "0", "10")).proven
    assert dist.marginal("y").is_equal(factory.binomial("y", n="10", p="1/2")).proven
    assert dist.eliminate("x").is_equal(factory.binomial("y", n="10", p="1/2")).proven
    assert dist.marginal("x", "y") == dist
    assert factory.parse("x*y").eliminate("x").is_equal(factory.parse("y")).proven
    product = factory.geometric("x", "1/3") * factory.geometric("y", "4/5")
    assert product.marginal("x").is_equal(factory.geometric("x", "1/3")).proven


def test_eliminate_every_variable(factory):
    total = factory.parse("p*x*y/2 + 1/4", "x", "y").with_parameters("p").eliminate("x", "y")
    assert total.variables == frozenset()
    assert same(total, "p/2 + 1/4")
    # a function without variables is its own total, e.g. the violation of `observe(false)` without variables
    assert same(factory.parse("1/3").eliminate(), "1/3")
    assert factory.parse("x", "x").zero().eliminate("x").is_literally_zero()


def test_eliminate_every_variable_with_a_total_the_language_cannot_write(factory, monkeypatch):
    dist = factory.parse("x", "x")
    monkeypatch.setattr(type(dist), "mass", lambda self: NotRepresentable("polylog"))
    with pytest.raises(NotImplementedError, match="A mass that is .*polylog.* is not implemented here"):
        dist.eliminate("x")


@pytest.mark.parametrize("method", ["marginal", "eliminate"])
def test_marginal_of_an_unknown_variable(factory, method):
    # GiNaC returned the mass as the marginal of a name that is not a variable (#361)
    with pytest.raises(ValueError, match=r"Unknown variable\(s\): \{x\}"):
        getattr(factory.parse("(1-sqrt(1-c^2))/c"), method)("x")
    with pytest.raises(ValueError, match="No variables were provided"):
        getattr(factory.parse("c", "c"), method)()


def test_probability_of_a_condition(factory):
    assert printed(factory.parse("(1-sqrt(1-x^2))/x").mass_of(P("x <= 3"))) == "5/8"
    assert printed(factory.one("z", "y").zero().mass_of(P("not z * y < 12"))) == "0"
    assert same(factory.parse("p*x + (1-p)", "x").mass_of(P("x == 1")), "p")


def test_probability_mass(factory):
    # the walk's series is a finite measure by the shift and the monomial substitution (#431)
    assert printed(factory.parse("(1-sqrt(1-x^2))/x").mass()) == "1"
    dist = factory.parse("(1 + x^2 - x^3)*(1-sqrt(1-x^2))/x")
    # no rule proves this series (with radius 1) convergent at 1 (#398); an analysis vouches for it
    with pytest.raises(NonFiniteMarginalError, match="not proven"):
        dist.mass()
    with known_convergent_series(True):
        assert printed(dist.mass()) == "1"
    assert printed(factory.one("x").zero().mass()) == "0"
    assert printed(factory.uniform("x", "3", "10").mass()) == "1"
    assert same(factory.parse("p*x^2 + (1-p)", "x").mass(), "1")
    with pytest.raises(NonFiniteMarginalError, match="not proven to converge"):
        factory.parse("1/(1-x)", "x").mass()


@pytest.mark.parametrize("function, variables, expression, expected", [
    ("(1-sqrt(1-x^2))/x", (), "x", "Infinity"),  # proven a finite measure (#431)
    ("0", ("x",), "x", "0"),
    ("(1-p) + p*x", ("x",), "x", "p"),
    ("(1-p) + p*x", ("x",), "p*x", "p^2"),
    ("(1-p) + p*x", ("x",), "p", "p"),
    ("exp(p*(x - 1))", ("x",), "x", "p"),
    ("exp(p*(x - 1))", ("x",), "p*x", "p^2"),
    ("1/(2-x)", ("x",), "x", "1"),
    ("0.5*x + 0.5", ("x",), "x", "1/2"),
    # subtraction is truncated at 0 in every intermediate result (monus, #220), before any simplification
    ("n^5", (), "n - 7 + 1", "1"),
    ("n^5", (), "n - 7 + 7", "7"),
    ("n^5", (), "(n - 7) * (n - 7)", "0"),
    ("n^5", (), "n - 3", "2"),
])
def test_expected_value(factory, function, variables, expression, expected):
    result = factory.parse(function, *variables).integral(expression)
    assert printed(result) == "∞" if expected == "Infinity" else same(result, expected)


# x ~ geometric(1/2) on {0, 1, ...} (mean 1, E[x^2] = 3) and y ~ bernoulli(1/3), independent
INDEPENDENT = "1/2/(1 - x/2) * (2/3 + y/3)"


@pytest.mark.parametrize("expression, expected", [
    ("x", "1"), ("y", "1/3"), ("x + y", "4/3"), ("2*x + 3*y + 1", "4"), ("x*y", "1/3"), ("x^2", "3"),
    ("x^2 + x*y", "10/3"),
])
def test_expected_value_of_a_polynomial(factory, expression, expected):
    assert same(factory.parse(INDEPENDENT, "x", "y").integral(expression), expected)


@pytest.mark.parametrize("expression", ["x + z", "x*z", "x^2 + z"])
def test_expected_value_with_an_unknown_name(factory, expression):
    # z is neither a variable nor a parameter; the GiNaC bindings would read it as 0
    with pytest.raises(ValueError, match="unknown symbols"):
        factory.parse(INDEPENDENT, "x", "y").integral(expression)


@pytest.mark.parametrize("expression, expected", [("x", "0"), ("x + y", "1/2"), ("x*y + 3", "3"), ("x^2 + 2", "2")])
def test_expected_value_of_a_variable_that_does_not_occur(factory, expression, expected):
    # x is a program variable that does not occur in the generating function, so it is 0 in every state
    assert same(factory.parse("1/2 + y/2", "x", "y").integral(expression), expected)


def test_expected_value_errors(factory):
    with pytest.raises(NonFiniteMarginalError, match="not proven"):
        factory.parse("(1 + x^2 - x^3)*(1-sqrt(1-x^2))/x").integral("x")
    with pytest.raises(ValueError, match="Cannot compute expected value of x\\^2\\+y because it contains unknown"):
        factory.uniform("x", "3", "10").integral("x^2+y")
    assert printed(factory.uniform("x", "3", "10").integral("x*x")) == "95/2"
    assert printed(factory.geometric("x", "1/3").integral("x")) == "2"


def test_normalize(factory):
    assert factory.parse("x/3 + 1/3", "x").normalized().is_equal(factory.parse("x/2 + 1/2", "x")).proven
    # a declared parameter stays one, also if it does not occur (SymPy dropped it, #361)
    assert _names(factory.parse("x/3 + 1/3", "x").with_parameters("q").normalized()) == ({"x"}, {"q"})
    with pytest.raises(ZeroDivisionError, match="Cannot normalize the zero distribution"):
        factory.one("x").zero().normalized()


def test_zero_and_one(factory):
    assert factory.one("x").zero().is_literally_zero()
    assert factory.parse("x - x", "x").is_literally_zero()
    assert not factory.parse("x", "x").is_literally_zero()
    assert factory.one("x", "y").is_equal(factory.parse("1", "x", "y")).proven
    assert factory.one("x", "y").zero().is_equal(factory.parse("0", "x", "y")).proven


def test_unilateral_approximation(factory):
    dist = factory.parse("7/10*x^3*y^5 + 1/10*x^13*y^17 + 15/100*x^21*y^25 + 5/100*x^33*y^4")
    assert dist._partial_sums_in("x", "0.9").is_equal(factory.parse(
        "7/10*x^3*y^5 + 1/10*x^13*y^17 + 15/100*x^21*y^25")).proven
    product = factory.poisson("x", 7) * factory.poisson("y", 81)
    approximated = product._partial_sums_in("x", 0.9)
    assert approximated.restrict(P("x == 4")).is_equal(product.restrict(P("x == 4"))).proven
    assert approximated.restrict(P("x == 400")).is_literally_zero()
    assert not product.restrict(P("x == 400")).is_literally_zero()
    diagonal = factory.parse("exp(7*x*y - 7)", "x", "y")
    approximated = diagonal._partial_sums_in("x", "0.9")
    assert approximated.restrict(P("x == 100")).is_literally_zero()
    assert approximated.restrict(P("x == 5")) == approximated.restrict(P("y == 5"))


# --- 4. updates ----------------------------------------------------------------------------------------------


UPDATES = [
    # literals
    ("1", ("x",), "x == 1", "x"),
    ("n", (), "n == 2", "n^2"),
    ("x^3", (), "x == 3 + 4 + 8", "x^15"),
    # variables
    ("n^5*m^42", (), "n == m", "n^42*m^42"),
    ("n^5*m^42", (), "n == n", "n^5*m^42"),
    ("x^8", ("x", "y"), "y == x", "y^8*x^8"),
    # addition
    ("x^3", (), "x == x + x", "x^6"),
    ("x^3", (), "x == x + 1", "x^4"),
    ("x^3*y^5", (), "x == x + y", "x^8*y^5"),
    ("0", ("x",), "x == x*5 + 1", "0"),
    ("(1-sqrt(1-c^2))/c", (), "c == c + 1", "c*(1-sqrt(1-c^2))/c"),
    # multiplication
    ("n^5*m^42*o^8", (), "n == 3 * 8", "n^24*m^42*o^8"),
    ("n^5*m^42*o^8", (), "n == 5 * o", "n^40*m^42*o^8"),
    ("n^5*m^42*o^8", (), "n == m * o", "n^336*m^42*o^8"),
    ("n^5*m^42*o^8", (), "n == n * o", "n^40*m^42*o^8"),
    ("1/2*(n + n^2)", (), "n == n * 3", "1/2*n^3 + 1/2*n^6"),
    ("1/2*(n + n^2)", (), "n == n * n", "1/2*n + 1/2*n^4"),
    ("x*y^4", (), "x == 0.5 * y", "x^2*y^4"),
    ("1/6*(1 + x + x^2 + x^3 + x^4 + x^5)", (), "x == x * x", "1/6*(1 + x + x^4 + x^9 + x^16 + x^25)"),
    ("exp(3*(x - 1))*y^3", ("x", "y"), "x == x * y", "exp(3*(x^3 - 1))*y^3"),
    ("exp(3*(x - 1))*exp(5*(y - 1))", ("x", "y"), "x == 3 * 7", "x^21*exp(5*(y - 1))"),
    ("exp(3*(x - 1))*exp(5*(y - 1))", ("x", "y"), "x == x * 3", "exp(3*(x^3 - 1))*exp(5*(y - 1))"),
    ("exp(3*(x - 1))*exp(5*(y - 1))", ("x", "y"), "x == y * 4", "exp(5*(x^4*y - 1))"),
    ("exp(5*(x - 1))*(3/5*y^3*z^5 + 2/5*y^6*z^6)", ("x", "y", "z"), "x == z * y",
     "3/5*x^15*y^3*z^5 + 2/5*x^36*y^6*z^6"),
    ("exp(5*(x - 1))*(3/5*y^3*z^5 + 2/5*y^6*z^6)", ("x", "y", "z"), "z == x * y",
     "3/5*y^3*exp(5*(x*z^3 - 1)) + 2/5*y^6*exp(5*(x*z^6 - 1))"),
    # subtraction is truncated at 0 (monus, #220)
    ("n^5*m^42*l^8", (), "m == m - 8", "n^5*m^34*l^8"),
    ("n^5*m^42*l^8", (), "l == l - n", "n^5*m^42*l^3"),
    ("n^5*m^42*l^8", (), "m == l - n", "n^5*m^3*l^8"),
    ("n^5*m^42*l^8", (), "m == n - l", "n^5*l^8"),
    ("p*x", ("x",), "x == x - 2", "p"),
    ("p*x", ("x",), "x == x - 20", "p"),
    ("(1/p)*x", ("x",), "x == x - 2", "1/p"),
    ("exp(3*(x - 1))", ("x",), "x == x - 2", "exp(-3)*(1 + 3) + (exp(3*(x - 1)) - exp(-3) - 3*x*exp(-3))/x^2"),
    ("2/5*t^5*c^13*n^4 + 3/5*t^7*c^28*n^77", (), "n == n + (c - t)", "2/5*t^5*c^13*n^12 + 3/5*t^7*c^28*n^98"),
    ("(-1 + q*c)^(-1)*p*(-1 + p*n)^(-1)*n", ("c", "n"), "n == n - 1", "(-1 + q*c)^(-1)*p*(-1 + p*n)^(-1)"),
    # x < 5 has probability 31/32 and gives 0; x = 5 + k gives k
    ("1/(2 - x)*y^5", ("x", "y"), "x == x - y", "y^5*(31/32 + 1/32 * 1/(2 - x))"),
    # the Laurent terms after a subtraction stay a closed form (#366)
    ("(exp(2*x - 2) - exp(-2))/(2 - y)", ("x", "y"), "x == x - 1", "(exp(2*x - 2) - exp(-2))/((2 - y)*x)"),
    # fresh variables do not clash with the program's names
    ("x*xl", (), "x == 2 * 3", "x^6*xl"),
    ("x*sym_0", (), "x == 2 * 3", "x^6*sym_0"),
    # modulo
    ("x*(3/10*y^4 + 3/10*y^7 + 2/5*y^8)", (), "x == 5 % 3", "x^2*(3/10*y^4 + 3/10*y^7 + 2/5*y^8)"),
    ("x*(3/10*y^4 + 3/10*y^7 + 2/5*y^8)", (), "x == 5 % (1 + 1 + 1)", "x^2*(3/10*y^4 + 3/10*y^7 + 2/5*y^8)"),
    ("x*(3/10*y^4 + 3/10*y^7 + 2/5*y^8)", (), "x == y % (3 + 2)", "3/10*y^4*x^4 + 3/10*y^7*x^2 + 2/5*y^8*x^3"),
    ("3/10*a^3*b^5*c^2 + 1/5*a^6*b^9*c^55 + 1/2*a^5*b^346*c^34", (), "a == b % c",
     "3/10*a*b^5*c^2 + 1/5*a^9*b^9*c^55 + 1/2*a^6*b^346*c^34"),
    ("(2/5*x^3*y^5 + 3/5*x^7*y^18)*exp(5*(z - 1))", ("x", "y", "z"), "z == y % x",
     "2/5*x^3*y^5*z^2 + 3/5*x^7*y^18*z^4"),
    # division
    ("n", (), "n == 2/1", "n^2"),
    ("n", (), "n == n / 1", "n"),
    ("n^2*m^6", ("n", "m", "o"), "o == m / n", "n^2*m^6*o^3"),
    ("exp(3*(x - 1))*y*z", ("x", "y", "z"), "x == z / y", "x*y*z"),
    ("exp(3*(x - 1))*(2/5*y^3*z^12 + 3/5*y^7*z^42)", ("x", "y", "z"), "y == z / y",
     "exp(3*(x - 1))*(2/5*y^4*z^12 + 3/5*y^6*z^42)"),
    ("exp(3*(x - 1))*(2/5*y^3*z^12 + 3/5*y^7*z^42)", ("x", "y", "z"), "x == z / y",
     "2/5*y^3*z^12*x^4 + 3/5*y^7*z^42*x^6"),
    ("x", (), "x == 9/2 * 1 * 2", "x^9"),
    ("x^9", (), "x == x * (9/2 * 1 * 2)", "x^81"),
    ("x^81", (), "x == x / 9", "x^9"),
    # a constant that is not a natural number is a division, never a fractional exponent (#26)
    ("x^3", ("x", "y"), "x == x / (3/2)", "x^2"),
    ("x^3", ("x", "y"), "x == x / (1/2)", "x^6"),
    ("1/2*x^4 + 1/2*x^2*y", ("x", "y"), "x == 1/2 * x", "1/2*x^2 + 1/2*x*y"),
    ("1/2*x^4 + 1/2*x^2*y", ("x", "y"), "x == 3/2 * x", "1/2*x^6 + 1/2*x^3*y"),
    ("1/2*x^4 + 1/2*x^2*y", ("x", "y"), "y == x * 1 / 2", "1/2*x^4*y^2 + 1/2*x^2*y"),
    # with an infinite marginal, the division is exact if all mass provably lies on multiples
    ("1/(2 - x^2)", ("x",), "x == 1/2 * x", "1/(2 - x)"),
    ("p/(1 - (1-p)*x^3)*y", ("x", "y"), "y == x / 3", "p/(1 - (1-p)*x^3*y)"),
    # powers
    ("x^3*y^5*z^9*exp(3*(w - 1))", ("x", "y", "z", "w"), "z == y ** x", "x^3*y^5*z^125*exp(3*(w - 1))"),
    ("x^3*y^5*z^9*exp(3*(w - 1))", ("x", "y", "z", "w"), "y == 3 ** 5", "x^3*y^243*z^9*exp(3*(w - 1))"),
    ("x^3*y^5*z^9*exp(3*(w - 1))", ("x", "y", "z", "w"), "z == x ** 5", "x^3*y^5*z^243*exp(3*(w - 1))"),
    ("x^3*y^5*z^9*exp(3*(w - 1))", ("x", "y", "z", "w"), "z == 5 ** y", "x^3*y^5*z^3125*exp(3*(w - 1))"),
    ("x^3*y^5*z^9*exp(3*(w - 1))", ("x", "y", "z", "w"), "w == 3 ** 5", "x^3*y^5*z^9*w^243"),
]


@pytest.mark.parametrize("function, variables, update, expected", UPDATES)
def test_update(factory, function, variables, update, expected):
    dist = factory.parse(function, *variables)
    result = dist.assign(*assignment_arguments(update))
    assert result.is_equal(factory.parse(expected, *dist.variables)).proven, str(result)
    assert _names(result) == _names(dist)


@pytest.mark.parametrize("operation", [
    lambda d: d.assign("x", P("x + y")), lambda d: d.assign("x", P("x * y")), lambda d: d.assign("x", P("x - y")),
    lambda d: d.assign("x", P("x / 2")), lambda d: d.assign("x", P("x % 3")), lambda d: d.assign("x", P("y ** 2")),
    lambda d: d.assign("x", P("x // 2")), lambda d: d.assign("x", P("7")), lambda d: d.assign("x", P("y")),
    lambda d: d.restrict(P("x < 3")), lambda d: d.restrict(P("x % 2 == 0")), lambda d: d.restrict(P("x < y")),
    lambda d: d.assign_iid_sum("x", P("bernoulli(1/2)"), P("y")), lambda d: d.normalized(), lambda d: d.copy(),
    lambda d: d + d, lambda d: d * d,
], ids=["sum", "product", "monus", "division", "modulo", "power", "floor", "literal", "variable", "filter",
        "residue", "comparison", "iid", "normalize", "copy", "add", "multiply"])
def test_operations_keep_the_names(factory, operation):
    # parameters that do not occur in the generating function stay parameters (#361)
    dist = factory.parse("1/2*x^2*y + 1/2*x^4", "x", "y").with_parameters("q")
    assert _names(operation(dist)) == ({"x", "y"}, {"q"})


def test_update_keeps_the_parameters(factory):
    dist = factory.parse("x", "x").with_parameters("p")
    assert dist.assign("x", P("4")).parameters == {"p"}
    assert factory.parse("x").assign("x", P("x * x")).variables == {"x"}


def test_update_then_marginal(factory):
    result = factory.parse("x").assign("x", P("x * x")).assign("x", P("3"))
    assert result.is_equal(factory.parse("x^3")).proven
    assert result.eliminate("x").is_equal(factory.parse("1", "")).proven
    assert same(factory.parse("x^81").eliminate("x"), "1")


def test_laurent_terms_after_a_subtraction_stay_unexpanded(factory):
    # #366, #464: a pole at 0 of the factor 1/x, not expanded into a sum of terms
    dist = factory.parse("(exp(2*x - 2) - exp(-2))/(2 - y)", "x", "y").assign("x", P("x - 1"))
    expression = symbolic(dist)
    assert expression.is_Mul or expression.is_Pow
    assert not expression.is_Add


def test_update_of_a_doubled_poisson(factory):
    doubled = factory.poisson("x", 16).assign("x", P("x + x"))
    assert doubled.restrict(P("x == 5")).is_literally_zero()
    assert doubled.restrict(P("x % 2 == 1")).is_equal(factory.one("x").zero()).proven
    assert doubled.restrict(P("x == 30")).is_equal(factory.parse("16^15*exp(-16)/1307674368000*x^30", "x")).proven
    assert factory.poisson("x", 30).assign("x", P("5")).is_equal(factory.parse("x^5", "x")).proven


def test_odd_part_of_a_doubled_poisson_is_zero(factory):
    # #464, from the SymPy-independent SymEngine tests
    doubled = factory.parse("exp(3*(x - 1))", "x").assign("x", P("x + x"))
    with known_convergent_series(True):
        assert same(doubled.restrict(P("x % 2 == 1")).mass(), "0")
    assert same(doubled.restrict(P("x % 2 == 0")), doubled)


@pytest.mark.parametrize("modulus, remainder", [(2, 0), (2, 1), (3, 2)])
def test_residue_class_with_a_parameter(factory, modulus, remainder):
    # #464: the sections of p/(1 - (1-p)x) by the residue of x
    dist = factory.parse("p/(1 - (1 - p)*x)", "x")
    section = dist.restrict(P(f"x % {modulus} == {remainder}"))
    expected = sympy.sympify(f"p*(1-p)**{remainder}*x**{remainder}/(1 - ((1-p)*x)**{modulus})")
    assert same(section, expected)


def test_infinite_even_part_divided_by_two(factory):
    even = factory.geometric("x", "1/2").restrict(P("x % 2 == 0"))
    assert not even.has_finite_support()
    assert even.assign("x", P("x / 2")).is_equal(factory.parse("2/(4 - x)", "x")).proven


# --- 5. iid and the factory constructors ---------------------------------------------------------------------


IID = [
    ("bernoulli(1/3)", "(2/3 + 1/3*y)"),
    ("geometric(1/2)", "(1/(2 - y))"),
    ("poisson(3)", "exp(3*(y - 1))"),
    ("unif(1, 3)", "(1/3*(y + y^2 + y^3))"),
    ("binomial(4, 1/3)", "(2/3 + 1/3*y)^4"),
    ("logdist(1/2)", "(log(1 - y/2)/log(1/2))"),
    ("negative_binomial(2, 1/2)", "(1/(2 - y))^2"),
    ("1/2 + y/2", "(1/2 + y/2)"),
    ("sample_pgf(1/4 + 3/4*y**2, y)", "(1/4 + 3/4*y^2)"),
]


@pytest.mark.parametrize("sampled, pgf", IID)
def test_iid_with_a_constant_count(factory, sampled, pgf):
    result = factory.parse("x^2*y^7", "x", "y").assign_iid_sum("y", P(sampled), P("3"))
    assert result.is_equal(factory.parse(f"x^2*({pgf})^3", "x", "y")).proven


@pytest.mark.parametrize("sampled, pgf", IID)
def test_iid_with_a_variable_count(factory, sampled, pgf):
    finite = factory.parse("x^2*y^7", "x", "y").assign_iid_sum("y", P(sampled), P("x"))
    assert finite.is_equal(factory.parse(f"x^2*({pgf})^2", "x", "y")).proven
    # an infinite count substitutes x*G(y) for x
    infinite = factory.parse("1/(2 - x)", "x", "y").assign_iid_sum("y", P(sampled), P("x"))
    assert infinite.is_equal(factory.parse(f"1/(2 - x*{pgf})", "x", "y")).proven


@pytest.mark.parametrize("sampled, pgf", IID)
def test_iid_with_the_assigned_variable_as_count(factory, sampled, pgf):
    # y := iid(G, y): the count is the old value of y, so y is substituted by G(y)
    result = factory.parse("x^2*y^2", "x", "y").assign_iid_sum("y", P(sampled), P("y"))
    assert result.is_equal(factory.parse(f"x^2*({pgf})^2", "x", "y")).proven


@pytest.mark.parametrize("sampled", ["y/2", "2*y", "y**2 + y", "1/(3 - y)"])
def test_iid_of_a_function_of_another_mass_is_refused(factory, sampled):
    """``iid(G, n)`` needs a generating function of mass 1; the type checker rejects every other one before the
    analysis, and at the interface both engines refuse it alike (decided in #511)."""
    with pytest.raises(ValueError, match="mass 1"):
        factory.parse("x^2", "x", "y").assign_iid_sum("y", P(sampled), P("x"))


FACTORIES = [
    (lambda f: f.geometric("x", "1/2"), "1/(2 - x)"),
    (lambda f: f.uniform("x", "1", "3"), "(x + x^2 + x^3)/3"),
    (lambda f: f.bernoulli("x", "1/3"), "2/3 + x/3"),
    (lambda f: f.poisson("x", "3"), "exp(3*(x - 1))"),
    (lambda f: f.log("x", "1/2"), "log(1 - x/2)/log(1/2)"),
    (lambda f: f.binomial("x", "4", "1/3"), "(2/3 + x/3)^4"),
    (lambda f: f.negative_binomial("x", "2", "1/2"), "1/(2 - x)^2"),
]


@pytest.mark.parametrize("make, pgf", FACTORIES)
def test_factories_build_the_table(factory, make, pgf):
    built = make(factory)
    assert isinstance(built, factory)
    assert built.is_equal(factory.parse(pgf, "x")).proven
    assert built.variables == {"x"} and not built.parameters


def test_factories_with_parameters(factory):
    built = factory.geometric("x", "p")
    assert built.variables == {"x"} and built.parameters == {"p"}
    assert built.is_equal(factory.parse("p/(1 - (1 - p)*x)", "x")).proven


@pytest.mark.parametrize("make", [
    lambda f: f.geometric("x", "0"), lambda f: f.geometric("x", "3/2"), lambda f: f.uniform("x", "3", "1"),
    lambda f: f.uniform("x", "-1", "1"), lambda f: f.bernoulli("x", "2"), lambda f: f.poisson("x", "-1"),
    lambda f: f.log("x", "2"), lambda f: f.binomial("x", "-1", "1/2"), lambda f: f.binomial("x", "2", "2"),
    lambda f: f.negative_binomial("x", "r", "1/2"), lambda f: f.negative_binomial("x", "2", "0"),
])
def test_factories_validate_constant_parameters_alike(factory, make):
    with pytest.raises(ValueError):
        make(factory)


@pytest.mark.parametrize("make, message", [
    (lambda f: f.log("x", "0"), "The argument p of logdist(0) is 0; it must be in (0, 1)."),
    (lambda f: f.log("x", "1"), "The argument p of logdist(1) is 1; it must be in (0, 1)."),
    (lambda f: f.binomial("x", "3/2", "p"), "The argument n of binomial(3/2, p) is 3/2; it must be a natural number."),
    (lambda f: f.uniform("x", "1/2", "3"), "The argument a of unif(1/2, 3) is 1/2; it must be a natural number."),
    (lambda f: f.bernoulli("x", "3/2"), "The argument p of bernoulli(3/2) is 3/2; it must be in [0, 1]."),
    (lambda f: f.uniform("x", "3", "1"), "The bounds of unif(3, 1) are 3 > 1; the lower bound must not exceed"),
])
def test_factories_check_with_the_table_of_the_programs(factory, make, message):
    """One table of admissible arguments for the factory and the programs, with the programs' messages (#572,
    PR 8): the factory no longer builds a logarithmic distribution with p = 0 or 1 (log(1 - p*x) / log(1 - p) is
    undefined there), a binomial with a fractional n or a uniform distribution with fractional bounds."""
    with pytest.raises(ValueError, match=re.escape(message)):
        make(factory)


def test_iid_validates_the_parameters_of_its_distribution(factory):
    with pytest.raises(ValueError, match=re.escape("The argument p of geometric(2) is 2; it must be in (0, 1].")):
        factory.parse("x^2", "x", "y").assign_iid_sum("y", P("geometric(2)"), P("x"))


def test_iid_in_its_own_count(factory):
    # y := iid(bernoulli(1/2), y): the count is the old value of y
    result = factory.parse("y^3", "y").assign_iid_sum("y", P("bernoulli(1/2)"), P("y"))
    assert result.is_equal(factory.parse("(1/2 + y/2)^3", "y")).proven


@pytest.mark.parametrize("probability", ["1/7", "1/2", "5/6", "p"])
def test_factory_bernoulli_and_geometric(factory, probability):
    assert factory.bernoulli("v", probability).is_equal(factory.parse(f"1 - {probability} + {probability}*v", "v")).proven
    assert factory.geometric("v", probability).is_equal(
        factory.parse(f"{probability}/(1 - (1 - {probability})*v)", "v")).proven


@pytest.mark.parametrize("start, end", [(0, 0), (0, 5), (3, 10), (7, 9)])
def test_factory_uniform(factory, start, end):
    assert factory.uniform("v", str(start), str(end)).is_equal(factory.parse(
        "(" + " + ".join(f"v^{i}" for i in range(start, end + 1)) + f")/{end - start + 1}", "v")).proven


@pytest.mark.parametrize("probability", ["1/7", "1/2", "5/6"])
def test_factory_log(factory, probability):
    assert factory.log("v", probability).is_equal(
        factory.parse(f"log(1 - {probability}*v)/log(1 - {probability})", "v")).proven


@pytest.mark.parametrize("rate", ["0", "1", "7", "1/3", "l"])
def test_factory_poisson(factory, rate):
    assert factory.poisson("v", rate).is_equal(factory.parse(f"exp({rate}*(v - 1))", "v")).proven


@pytest.mark.parametrize("n, p", [("0", "1/2"), ("1", "1/3"), ("7", "2/9"), ("4", "p")])
def test_factory_binomial_and_negative_binomial(factory, n, p):
    assert factory.binomial("v", n, p).is_equal(factory.parse(f"(1 - {p} + {p}*v)^{n}", "v")).proven
    assert factory.negative_binomial("v", n, p).is_equal(factory.parse(f"({p}/(1 - (1 - {p})*v))^{n}", "v")).proven


# --- 6. iteration --------------------------------------------------------------------------------------------


# polynomials whose coefficients are sums with parameters (#444)
POLYNOMIALS = [
    ("p*x + (1-p)", ("x",)),
    ("p*x*y + (1-p)/2*x^2*y^4 + (1-p)/2", ("x", "y")),
    ("(p*x + 1 - p)*(q*y + 1 - q)", ("x", "y")),
    ("p*q*x + p*(1-q) + (1-p)*x", ("x",)),
    ("p*x + (1-p)*x^3", ("x",)),
    ("p*x*w + (1-p)*w^2", ("x", "w")),
    ("1/3*x + 1/3*x^2 + 1/3", ("x",)),
    ("1/4*x^2 + 1/8*x + 1/2*y + 1/8*x*y", ("x", "y")),
]


def _monomial(state):
    return sympy.Mul(*(sympy.Symbol(var) ** value for var, value in state.items()))


@pytest.mark.parametrize("function, variables", POLYNOMIALS)
def test_one_item_per_state_with_its_full_coefficient(factory, function, variables):
    items = list(factory.parse(function, *variables))
    keys = [frozenset(state.items()) for _, state in items]
    assert len(keys) == len(set(keys)), items
    assert not any(same(prob, "0") for prob, _ in items), items
    rebuilt = sympy.Add(*(symbolic(prob) * _monomial(state) for prob, state in items))
    assert same(rebuilt, function), items


@pytest.mark.parametrize("function, variables", POLYNOMIALS)
def test_finite_iteration_order_is_the_same_on_all_engines(factory, function, variables):
    # graded lexicographic in the sorted variable names (#361); GiNaC's order changed between runs (#418)
    states = [state for _, state in factory.parse(function, *variables)]
    order = sorted(variables)
    keys = [(sum(state[v] for v in order), tuple(state[v] for v in order)) for state in states]
    assert keys == sorted(keys)


def test_exhaustive_filter_keeps_sum_coefficients_together(factory):
    # the filter rebuilds the polynomial from (probability, state) pairs: a probability `1/2 - p/2` must stay a
    # factor of its monomial (GiNaC wrote `1/2-1/2*p * x^2`)
    dist = factory.parse("p*x + (1-p)/2*x^2 + (1-p)/2", "x")
    filtered = dist._exhaustive_search(P("not x == 1"))  # pylint: disable=protected-access
    assert same(filtered, "(1-p)/2*x^2 + (1-p)/2")


def test_infinite_univariate_iteration(factory):
    # SymPy's series expansion grows slowly with the order: four non-zero terms
    items = [(prob, state) for prob, state in itertools.islice(factory.parse("(1-sqrt(1-x^2))/x"), 8)
             if prob != "0"]
    assert items == [("1/2", {"x": 1}), ("1/8", {"x": 3}), ("1/16", {"x": 5}), ("5/128", {"x": 7})]


def test_infinite_multivariate_iteration(factory):
    # every state with its probability; the order among states of the same degree is declared below
    items = list(itertools.islice(factory.parse("1/(2-x) * 1/(2-y)", "x", "y"), 10))
    assert {(prob, frozenset(state.items())) for prob, state in items} == {
        (f"1/{2 ** (a + b + 2)}", frozenset({("x", a), ("y", b)}))
        for a in range(4) for b in range(4) if a + b <= 3}


def test_some_state(factory):
    assert factory.parse("1/2*x^2 + 1/2*x^3", "x").some_state() == (State({"x": 2}), RealLitExpr(Fraction(1, 2)))


# --- 7. non-finite values, unknown names, collisions ---------------------------------------------------------


def test_update_with_an_unknown_name(factory):
    # GiNaC read the unknown name as a variable with value 0 (#361)
    with pytest.raises(ValueError, match="z is neither a variable nor a parameter"):
        factory.parse("x", "x").assign("x", P("z + 1"))
    with pytest.raises(ValueError, match="because z does not exist"):
        factory.parse("x", "x").assign("z", P("x"))


def test_filter_with_an_unknown_name(factory):
    with pytest.raises(ValueError, match="contains unknown variables"):
        factory.parse("x", "x").restrict(P("z < 1"))


@pytest.mark.parametrize("condition", ["x < p", "x == p", "p < 1", "x + p <= 2", "not x < p",
                                       "x < 1 && x < p"])
@pytest.mark.parametrize("function", ["p*x + 1 - p", "p/(1 - (1 - p)*x)"])
def test_condition_with_a_parameter_is_not_implemented(factory, function, condition):
    # SymPy read the parameter as 0 and reported an exact result, GiNaC did not terminate (#361)
    dist = factory.parse(function, "x")
    with pytest.raises(NotImplementedError, match="depends on the parameter"):
        dist.restrict(P(condition))
    with pytest.raises(NotImplementedError, match="depends on the parameter"):
        dist.mass_of(P(condition))


@pytest.mark.parametrize("operation", [operator.add, operator.sub, operator.mul])
def test_arithmetic_with_a_name_clash(factory, operation):
    left, right = factory.parse("x*y", "y"), factory.parse("x", "x")
    with pytest.raises(ArithmeticError, match="Name clash: x is a variable of one distribution and a parameter"):
        operation(left, right)


def test_arithmetic(factory):
    left = factory.parse("x", "x").with_parameters("p")
    right = factory.parse("y", "y")
    assert _names(left + right) == ({"x", "y"}, {"p"})
    assert (left + right).is_equal(factory.parse("x + y", "x", "y").with_parameters("p")).proven
    assert (left * right).is_equal(factory.parse("x*y", "x", "y").with_parameters("p")).proven
    assert (factory.parse("x^3", "x") * 5 / 5).has_finite_support()
    assert (Fraction(1, 2) * left).is_equal(factory.parse("x/2", "x").with_parameters("p")).proven
    assert (left / RealLitExpr("1/2")).is_equal(factory.parse("2*x", "x").with_parameters("p")).proven


@pytest.mark.parametrize("operand", ["1/2", 0.5])
def test_text_and_floats_are_no_operands(factory, operand):
    """Decision 33 of #572: a weight is a number or an expression of the language, never text or a float."""
    function = factory.parse("x", "x")
    for operation in (operator.add, operator.sub, operator.mul, operator.truediv):
        with pytest.raises(TypeError):
            operation(function, operand)


def test_a_distribution_is_not_divided_by_a_function(factory):
    with pytest.raises(TypeError, match="condition"):
        factory.parse("x", "x") / factory.parse("1/2 + x/2", "x")


def test_non_finite_values(factory):
    assert not factory.parse("x", "x").has_infinite_value()
    with pytest.raises(NonFiniteMarginalError, match="not proven to converge"):
        factory.geometric("x", "p").integral("x")


# --- 8. error messages ---------------------------------------------------------------------------------------


ERRORS = [
    # (function, variables, update, exception, words of the message)
    ("n", ("n",), "n == n / 2", ValueError, "because it is not always an integer"),
    ("n^2*m^6", ("n", "m", "o"), "o == n / m", ValueError, "because it is not always an integer"),
    ("x^3", ("x", "y"), "x == 1/2 * x", ValueError, "because it is not always an integer"),
    ("x^3", ("x", "y"), "x == 0.5 * x", ValueError, "because it is not always an integer"),
    ("x^3", ("x", "y"), "x == 1/2 * x * 2", ValueError, "because it is not always an integer"),
    ("1/(2-x)", ("x",), "x == 1/2 * x", ValueError, "infinite range"),
    ("exp(x^2-1)", ("x",), "x == 1/2 * x", ValueError, "infinite range"),
    ("x^3", ("x",), "x == x + 1/2", ValueError, "the constant 1/2 is not a natural number"),
    ("x^3", ("x",), "x == x - 0.5", ValueError, "is not a natural number"),
    ("x^3", ("x",), "x == x % (3/2)", ValueError, "is not a natural number"),
    ("x^3", ("x",), "x == x ** (1/2)", ValueError, "is not a natural number"),
    ("x^3", ("x",), "x == (1/2) ** x", ValueError, "is not a natural number"),
    ("p*x + (1-p) * x^2", ("x",), "x == p", ValueError, "a parameter cannot be the source of an assignment"),
    ("x", ("x",), "x == 0.5", ValueError, "Cannot assign the real value 0.5 to x"),
    ("x^3", ("x",), "x == x % 0", ZeroDivisorError, "The modulus has to be positive, got 0"),
    ("x^3", ("x",), "x == x / 0", ZeroDivisorError, "Division by zero: the divisor is 0"),
    ("x", ("x",), "x == z + 1", ValueError, "z is neither a variable nor a parameter"),
    ("1/(3 - 2*a)*exp(4*(b - 1))*c", ("a", "b", "c"), "c == a * b", ValueError,
     "Cannot compute a * b exactly: a and b have infinite range, and the case split over the values is not "
     "implemented without an approximation"),
]


@pytest.mark.parametrize("function, variables, update, exception, words", ERRORS)
def test_error_message(factory, function, variables, update, exception, words):
    with pytest.raises(exception, match=words.replace("*", r"\*").replace("(", r"\(").replace(")", r"\)")):
        factory.parse(function, *variables).assign(*assignment_arguments(update))


def _message(engine, function, variables, update, exception):
    with pytest.raises(exception) as caught:
        engine().parse(function, *variables).assign(*assignment_arguments(update))
    return in_common_words(str(caught.value))


@pytest.mark.parametrize("function, variables, update, exception, _words", ERRORS)
def test_error_message_is_the_same_on_all_engines(function, variables, update, exception, _words):
    messages = {_message(engine, function, variables, update, exception) for engine in FACTORY_FUNCTIONS}
    assert len(messages) == 1, messages


def test_power_of_infinite_variables(factory):
    dist = factory.parse("x^3*y^5*z^9", "x", "y", "z") * factory.poisson("w", 3)
    # x is fixed to its value 3, w takes infinitely many values
    with pytest.raises(ValueError, match=r"Cannot compute w \*\* 3 exactly: w has infinite range"):
        dist.assign("z", P("w ** x"))


# --- 9. binary operators: one case analysis on all engines (#511, P4c) ------------------------------------------


@pytest.mark.parametrize("operator", ["*", "/", "%", "**", "//"])
@pytest.mark.parametrize("parameter_left", [True, False])
def test_operators_with_a_parameter_are_not_implemented(factory, operator, parameter_left):
    """B1: an operand that is a parameter has no values to split over; the message names the program's term
    (before, the engines reported an assignment of a temporary variable, ``_1 = n``)."""
    term = f"n {operator} x" if parameter_left else f"x {operator} n"
    with pytest.raises(NotImplementedError, match=f"Cannot compute {re.escape(term)}: .* with the parameter n is "
                                                  f"not implemented"):
        factory.parse("n*x + (1 - n)*x^2", "x").assign("x", P(term))


@pytest.mark.parametrize("update", ["y == x ** z", "y == z ** x", "y == x * z", "y == x % (z + 1)"])
def test_two_infinite_operands_are_approximated_alike(update):
    """(c): both operands take infinitely many values; with ``approximate``, every engine splits over the
    approximated marginals (GiNaC's bindings failed on ``x ** z``)."""
    results = [symbolic(engine().parse("1/(2 - x)*1/(2 - z)", "x", "y", "z").assign(*assignment_arguments(update), approximate="0.9"))
               for engine in FACTORY_FUNCTIONS]
    assert sympy.simplify(results[0] - results[1]) == 0
    assert 0 < results[0].subs({sympy.Symbol(name): 1 for name in "xyz"}) <= 1


@pytest.mark.parametrize("update, error", [("y == x / z", ZeroDivisorError), ("y == x % z", ZeroDivisorError)])
def test_a_divisor_zero_of_an_approximated_split_is_a_zero_divisor_error(factory, update, error):
    """(d): ``z`` takes the value 0 in the approximated marginal; the split reports the divisor 0 alike (SymPy
    raised Python's ``ZeroDivisionError``, GiNaC ``NotAnIntegerError`` or ``RuntimeError``)."""
    with pytest.raises(error, match="0"):
        factory.parse("1/(2 - x)*1/(2 - z)", "x", "y", "z").assign(*assignment_arguments(update), approximate="0.9")


@pytest.mark.parametrize("update", ["y == x ** 2", "y == 2 ** x", "y == x % z", "y == x / z", "y == x * z"])
def test_infinite_operands_without_approximation_have_one_message(update):
    """(e): the message names the program's operands (no temporary variable) and is the same on all engines."""
    messages = set()
    for engine in FACTORY_FUNCTIONS:
        with pytest.raises(ValueError) as caught:
            engine().parse("1/(2 - x)*1/(2 - z)", "x", "y", "z").assign(*assignment_arguments(update))
        messages.add(str(caught.value))
    assert len(messages) == 1, messages
    (message,) = messages
    assert "infinite range" in message and not re.search(r"\b(_\d+|sym_\d+)\b", message), message


def test_iid_of_a_parametric_mass(factory):
    """``iid(G, n)`` with a mass that depends on parameters (``p*y + q``): both engines compute the formula, which
    holds for the parameter values with mass 1 (GiNaC from prodigy-ppl-ginac 0.1.0 on, which no longer refuses
    such a ``G``; it was a declared difference before). The analysis checks the generating function before it runs."""
    dist = factory.parse("x^2", "x", "y")
    assert dist.assign_iid_sum("y", P("p*y + q"), P("x")).is_equal(factory.parse("x^2*(p*y + q)^2", "x", "y")).proven


def test_iid_of_a_function_of_another_state_variable(factory):
    """``iid(G, n)`` whose ``G`` also contains another variable of the state (``c``, as the invariants of
    invariants of the equivalence examples write it): both engines compose it and keep ``c`` a variable (GiNaC from
    prodigy-ppl-ginac 0.1.1 on; it was a declared difference before)."""
    dist = factory.parse("x^2*c", "x", "c", "y")
    result = dist.assign_iid_sum("y", P("1/2 + c*y/2"), P("2"))
    assert result.variables == {"x", "c", "y"} and not result.parameters
    assert result.is_equal(factory.parse("x^2*c*(1/2 + c*y/2)^2", "x", "c", "y")).proven


# --- Declared differences ------------------------------------------------------------------------------------
# Each difference is a test that states what each engine does; a change of either side fails it.


def test_declared_difference_fresh_variable_names(factory):
    """The names of fresh variables differ (``_0``, ``sym_0``); the analysis spells them as program terms."""
    fresh = factory.parse("x", "x").fresh_variable()
    assert fresh == ("_0" if factory.__name__ == "SympyGF" else "sym_0")
    assert in_common_words(fresh) == "<temporary>"


def test_declared_difference_order_of_infinite_multivariate_iteration(factory):
    """States of the same degree come in a different order: SymPy enumerates the last variable first, GiNaC the
    first. Both orders are graded and stable."""
    states = [state for _, state in itertools.islice(factory.parse("1/(2-x) * 1/(2-y)", "x", "y"), 3)]
    first = {"x": 0, "y": 1} if factory.__name__ == "SympyGF" else {"x": 1, "y": 0}
    assert states == [{"x": 0, "y": 0}, first, {"x": 1 - first["x"], "y": 1 - first["y"]}]


# --- The rational kernel -------------------------------------------------------------------------------------


RATIONAL = [
    ("1/(2-x)", ("x",)),
    ("x*y/((3 - x)*(2 - y))", ("x", "y")),
    ("(1 + x^2)/(4 - x - x^2)", ("x",)),
    ("p/(1 - (1 - p)*x)", ("x",)),
]


def _kernel(text):
    return RationalGF.from_sympy(symbolic(text))


def _agrees(dist, kernel):
    return _kernel(str(symbolic(dist))) == kernel


@pytest.mark.parametrize("function, variables", RATIONAL)
def test_kernel_agrees_with_the_engines(factory, function, variables):
    dist, kernel = factory.parse(function, *variables), _kernel(function)
    other_text = "1/2 + x/4 + x^2/4"
    other = factory.parse(other_text, *variables)
    assert _agrees(dist + other, kernel + _kernel(other_text))
    assert _agrees(dist * other, kernel * _kernel(other_text))
    # x := x + 1 multiplies by x
    assert _agrees(dist.assign("x", P("x + 1")), kernel * RationalGF.variable("x"))
    # the marginal of the other variables substitutes 1
    if len(variables) > 1:
        with known_convergent_series(True):
            assert _agrees(dist.marginal("x"), kernel.subs("y", 1))
    # the filter x <= 4 keeps the first Taylor coefficients in x
    coefficients = kernel.coefficient_list("x", 5)
    truncated = sum((c * RationalGF.variable("x") ** i for i, c in enumerate(coefficients)),
                    RationalGF.constant(0))
    assert _agrees(dist.restrict(P("x <= 4")), truncated)


# --- 10. filters of comparisons with constants: one normalisation on all engines (#511, P4d) --------------------

_RELATIONS = ["<", "<=", "=", ">", ">="]
_BOUNDS = ["0", "3", "5/2", "1/2"]
_FILTERED = [("1/(2 - x)", "x"), ("1/4 + x/4 + x^2/4 + x^3/4", "x"), ("1/(2 - x)*(1/2 + y/2)", "x, y")]


def _holds(relation, value, bound):
    return {"<": operator.lt, "<=": operator.le, "=": operator.eq, ">": operator.gt, ">=": operator.ge}[relation](
        value, bound)


@pytest.mark.parametrize("function, variables", _FILTERED)
@pytest.mark.parametrize("relation", _RELATIONS)
@pytest.mark.parametrize("bound", _BOUNDS)
@pytest.mark.parametrize("flipped", [False, True])
def test_filter_of_a_comparison_with_a_constant(factory, function, variables, relation, bound, flipped):
    """`x op c` and `c op' x` keep exactly the terms x^i with `i op c`, for a natural, fractional or zero bound,
    on finite and infinite functions (the engines' own normalisations differed, #511)."""
    names = variables.split(", ")
    written = {"=": "=="}.get(relation, relation)
    mirrored = {"<": ">", "<=": ">=", "=": "==", ">": "<", ">=": "<="}[relation]
    condition = f"{bound} {mirrored} x" if flipped else f"x {written} {bound}"
    filtered = symbolic(factory.parse(function, *names).restrict(P(condition)))
    x = sympy.Symbol("x")
    expected = sympy.Integer(0)
    series = sympy.series(sympy.sympify(function.replace("^", "**")), x, n=8).removeO()
    limit = sympy.Rational(bound)
    for i in range(8):
        if _holds(relation, i, limit):
            expected += series.coeff(x, i) * x ** i
    # compare the first coefficients in x (the complements of infinite functions stay closed forms)
    difference = sympy.series(filtered - expected, x, n=8).removeO()
    assert sympy.simplify(difference) == 0, (condition, filtered)


def test_filter_of_a_negative_constant_selects_nothing(factory):
    dist = factory.parse("1/(2 - x)", "x")
    # 1 - 2 is 0 on natural numbers (monus): x < 0 holds nowhere
    assert symbolic(dist.restrict(P("x < 1 - 2"))) == 0
    assert symbolic(dist.restrict(P("x <= 1/2 - 1/2"))) == sympy.Rational(1, 2)


def test_probability_splits_over_a_finite_support(factory):
    """`mass_of` computes a condition of a variable with a finite support and one with an infinite
    support, by the case split over the finite one where no filter rule applies (#306; before #511 only the query
    handler split)."""
    dist = factory.parse("(1/2 + x/2)*1/(2 - y)", "x", "y")
    # x + y < 2: x = 0 and y < 2 (1/2 * 3/4), x = 1 and y < 1 (1/2 * 1/2)
    assert same(dist.mass_of("x + y < 2"), "5/8")


# --- 11. approximate and the Hadamard product on all engines (#487) ---------------------------------------------


def test_approximate_reaches_a_probability_mass(factory):
    """The partial sums in the order of the iteration, one more state each, until the mass reaches the threshold
    (formerly SymPy only, a declared difference)."""
    dist = factory.parse("2/(2-x) - 1", "x")
    sums = list(dist.partial_sums("0.99"))
    assert len(sums) == 7
    assert (sums[-1]).is_equal(factory.parse(" + ".join(f"1/{2 ** i}*x^{i}" for i in range(1, 8)), "x")).proven
    assert (sums[0]).is_equal(factory.parse("x/2", "x")).proven
    assert list(dist.partial_sums("99/100"))[-1] == sums[-1]


def test_approximate_of_a_finite_distribution_up_to_its_mass(factory):
    dist = factory.parse("1/4 + x*y/4 + x^2/2", "x", "y")
    assert list(dist.partial_sums("1"))[-1] == dist
    assert not list(factory.one("x", "y").zero().partial_sums("0"))


@pytest.mark.parametrize("threshold, error", [(10, TypeError), ("2", ValueError), ("p", ValueError)])
def test_approximate_refuses_counts_and_unreachable_thresholds(factory, threshold, error):
    with pytest.raises(error):
        list(factory.parse("1/(2-x)", "x").partial_sums(threshold))


def test_approximate_with_a_parametric_mass_is_refused(factory):
    with pytest.raises(ValueError, match="not a number"):
        list(factory.parse("p*x + 1 - p", "x").partial_sums("1/2"))


@pytest.mark.parametrize("left, right, expected", [
    ("x/2 + x^2/2", "x/3 + 2/3*x^2", "x/6 + x^2/3"),
    ("1/(2-x)", "1/(2-x)", "1/(4-x)"),
    ("1/(2-x)", "1/2 + x/2", "1/4 + x/8"),
    ("1/(2-x)", "1/(3-x)", "1/(6-x)"),
])
def test_hadamard_product(factory, left, right, expected):
    """The termwise product of the coefficients of two univariate rational functions (formerly SymPy only)."""
    result = factory.parse(left, "x").coefficientwise_product(factory.parse(right, "x"))
    assert same(symbolic(result), expected)


def test_hadamard_product_needs_one_common_variable(factory):
    with pytest.raises(NotImplementedError, match="univariate"):
        factory.parse("x*y", "x", "y").coefficientwise_product(factory.parse("x*y", "x", "y"))
    with pytest.raises(NotImplementedError, match="univariate"):
        factory.parse("x", "x").coefficientwise_product(factory.parse("y", "y"))

