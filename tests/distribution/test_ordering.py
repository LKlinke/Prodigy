"""
The coefficient-wise order ``<=``/``<`` of distributions, shared by the engines (#441): a verdict (#572), proven,
refuted with a witness state, or undecided, never a guess.
"""
import pytest

from prodigy.distribution.pgf.sympy.engine import SympyPGF
from tests.distribution.engines import ginac_factory, three_valued


def _pair(factory, lhs, rhs, variables=("x",), parameters=()):
    return tuple(factory.from_expr(text, *variables).set_parameters(*parameters) for text in (lhs, rhs))


def test_issue_441_reproduction(factory):
    a, b = _pair(factory, "1/(2-x) + 1/2", "1/(2-x)")
    assert (a <= b).refuted
    assert (b <= a).proven
    assert (b < a).proven
    assert (a < b).refuted
    assert a.is_less_or_equal(b).witness.state == {"x": 0}


def test_equal_infinite(factory):
    a, b = _pair(factory, "1/(2-x)", "1/(2-x)")
    assert (a <= b).proven
    assert (b <= a).proven
    assert (a < b).refuted


@pytest.mark.parametrize("lhs, rhs, holds, witness", [
    ("x^2*y^3/2", "x^2*y^3", True, None),
    ("x^2*y^3", "x^2*y^3/2", False, {"x": 2, "y": 3}),
    ("x*y/2 + y/2", "x*y/2 + y/2", True, None),
    ("x/2", "y/2", False, {"x": 1, "y": 0}),
])
def test_finite(factory, lhs, rhs, holds, witness):
    a, b = _pair(factory, lhs, rhs, ("x", "y"))
    verdict = a.is_less_or_equal(b)
    assert three_valued(verdict) is holds
    assert (verdict.witness.state if verdict.refuted else None) == witness
    assert three_valued(a <= b) is holds


@pytest.mark.parametrize("lhs, rhs, holds, witness", [
    ("x/4", "1/(2-x)", True, None),               # finite below infinite
    ("x", "1/(2-x)", False, {"x": 1}),
    ("1/(2-x)", "x/4", False, {"x": 0}),          # infinite below finite
    ("1/(2-x)", "1/(2-x) + 1/(3-x)", True, None),  # non-negative by construction
    ("1/(2-x)", "1/(2-x) - x^30", False, {"x": 30}),
    ("(1-sqrt(1-x^2))/x", "2/(2-x)-1", False, {"x": 5}),  # found by the coefficient search
    ("-log(1-x/2)", "x", False, {"x": 2}),  # refuted by the log form, the state found by the coefficient search
])
def test_infinite(factory, lhs, rhs, holds, witness):
    a, b = _pair(factory, lhs, rhs)
    verdict = a.is_less_or_equal(b)
    assert three_valued(verdict) is holds
    assert (verdict.witness.state if verdict.refuted else None) == witness


def test_multivariate_infinite(factory):
    a, b = _pair(factory, "x*y/4", "1/((2-x)*(2-y))", ("x", "y"))
    assert a.is_less_or_equal(b).witness.state == {"x": 1, "y": 1}
    a, b = _pair(factory, "x*y/16", "1/((2-x)*(2-y))", ("x", "y"))
    assert (a <= b).proven


@pytest.mark.parametrize("lhs, rhs", [
    ("p*x", "x"),             # (1 - p)*x: the sign depends on p
    ("x/4", "p/(2-x)"),
    ("p*x", "1/(2-x)"),
])
def test_parametric_undecided(factory, lhs, rhs):
    a, b = _pair(factory, lhs, rhs, parameters=("p",))
    assert a.is_less_or_equal(b).undecided
    assert (a <= b).undecided and (b >= a).undecided
    assert (a < b).undecided and (b > a).undecided


def test_parametric_decided(factory):
    a, b = _pair(factory, "p*x", "p*x + 1/2", parameters=("p",))
    assert (a <= b).proven
    assert (a < b).proven
    a, b = _pair(factory, "p*x + 1", "p*x + 1/2", parameters=("p",))
    assert (a <= b).refuted


def test_undecided_infinite(factory):
    # exp(x^2) - 1 - x^2 has non-negative coefficients, but no rule proves it
    a, b = _pair(factory, "1/(2-x)", "1/(2-x) + exp(x^2) - 1 - x^2")
    assert (a <= b).undecided


def test_the_order_uses_the_whole_nonneg_chain(factory):
    # <= is the obligation leq (#552): exp(x) - 1 - x was undecided before, the exp-polynomial rule proves it
    a, b = _pair(factory, "1/(2-x)", "1/(2-x) + exp(x) - 1 - x")
    verdict = a.is_less_or_equal(b)
    assert verdict.proven and "exponential polynomial" in verdict.reason


def test_fractional_power_difference(factory):
    # 1 - sqrt(1 - x) has positive coefficients: proven by the rule for fractional powers (#431 uses the proofs
    # of finite measures in the order)
    a, b = _pair(factory, "1/(2-x)", "1/(2-x) + 1 - sqrt(1-x)")
    assert (a <= b).proven


def test_incomparable(factory):
    a = factory.from_expr("x", "x")
    with pytest.raises(TypeError, match="Incomparable types"):
        assert (a <= 1).proven
    with pytest.raises(TypeError, match="Incomparable distributions"):
        assert a <= factory.from_expr("x", "x", "y")
    with pytest.raises(TypeError, match="Incomparable distributions"):
        assert a <= factory.from_expr("x", "x").set_parameters("p")


def test_engines_incomparable():
    ginac = ginac_factory()
    with pytest.raises(TypeError, match="Incomparable types"):
        assert SympyPGF.from_expr("x", "x") <= ginac.from_expr("x", "x")
