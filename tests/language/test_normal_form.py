"""
The normal form of result expressions (:mod:`prodigy.language.normal_form`, #572 PR 7b): it is idempotent, does not
depend on the order of terms and factors, makes sum factors primitive with a positive first term, never treats ``∞``
as a symbol, and keeps the value (checked exactly at rational points).
"""
from fractions import Fraction
from typing import Dict, Optional

import pytest
from hypothesis import given, settings, strategies as st

from prodigy.language import Binop, BinopExpr, Expr, NatLitExpr, RealLitExpr, Unop, UnopExpr, VarExpr
from prodigy.language.normal_form import (NotArithmetic, UndefinedValue, constant_value, is_zero, max_exponent,
                                          normal_form, size)
from prodigy.language.ppy_parser import parse_ppy_expr
from prodigy.language.ppy_printer import expr_to_ppy


def written(text: str) -> str:
    return expr_to_ppy(normal_form(parse_ppy_expr(text)))


def value_at(expr: Expr, point: Dict[str, Fraction]) -> Optional[Fraction]:
    """The exact value of a rational expression at ``point`` (None for a division by 0)."""
    # pylint: disable=too-many-return-statements
    if isinstance(expr, NatLitExpr):
        return Fraction(expr.value)
    if isinstance(expr, RealLitExpr):
        return expr.to_fraction()
    if isinstance(expr, VarExpr):
        return point[expr.var]
    if isinstance(expr, UnopExpr):
        inner = value_at(expr.expr, point)
        return None if inner is None else -inner
    assert isinstance(expr, BinopExpr)
    left, right = value_at(expr.lhs, point), value_at(expr.rhs, point)
    if left is None or right is None:
        return None
    if expr.operator == Binop.PLUS:
        return left + right
    if expr.operator == Binop.MINUS:
        return left - right
    if expr.operator == Binop.TIMES:
        return left * right
    if expr.operator == Binop.DIVIDE:
        return None if right == 0 else left / right
    assert expr.operator == Binop.POWER and right.denominator == 1
    if left == 0 and right < 0:
        return None
    return left ** int(right)


@pytest.mark.parametrize("text, expected", [
    # the example of the bindings: GiNaC writes the denominator with either sign of the sum factor
    ("(x - 1) / (-4 + 4*x - x**2)", "(1 - x) / (4 - 4 * x + x ** 2)"),
    ("(1 - x) / (4 - 4*x + x**2)", "(1 - x) / (4 - 4 * x + x ** 2)"),
    ("(-1 + x) / (-(4 - 4*x + x**2))", "(1 - x) / (4 - 4 * x + x ** 2)"),
    ("y*x*2/6 + 1 - 1/2", "1/2 + x * y / 3"),
    ("x * x * 3", "3 * x ** 2"),
    ("2 * (1 - x)", "2 - 2 * x"),
    ("-x + y", "-x + y"),
    ("x - x", "0"),
    # content and sign of each sum factor move into the coefficient
    ("(2*x - 4) / (6 - 3*y)", "-(2 * (2 - x) / (3 * (2 - y)))"),
    ("exp(-3) + pi * x", "exp(-3) + pi * x"),
    ("x ** (1/2)", "sqrt(x)"),
    ("min(y, x, y)", "min(x, y)"),
    ("-(1/2)", "-1/2"),
])
def test_normal_form(text, expected):
    assert written(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("∞ + x", "∞"),
    ("1 / ∞", "0"),
    ("-(2 * ∞)", "-∞"),
    ("∞ * ∞", "∞"),
    ("∞ ** 2", "∞"),
])
def test_infinity_in_the_extended_reals(text, expected):
    assert written(text) == expected


@pytest.mark.parametrize("text", ["∞ - ∞", "0 * ∞", "p * ∞", "∞ / ∞", "exp(∞)", "2 ** ∞", "∞ ** 0"])
def test_undefined_operations_on_infinity(text):
    """``∞`` is never a symbol: ``∞ - ∞`` is not 0, ``0 * ∞`` is not 0."""
    with pytest.raises(UndefinedValue):
        normal_form(parse_ppy_expr(text))
    assert constant_value(parse_ppy_expr(text)) is None


def test_division_by_zero_and_non_arithmetic():
    with pytest.raises(ZeroDivisionError):
        normal_form(parse_ppy_expr("x / (1 - 1)"))
    with pytest.raises(NotArithmetic):
        normal_form(parse_ppy_expr("x < 1"))


def test_constant_value_and_size():
    assert constant_value(parse_ppy_expr("1 - 1/3")) == Fraction(2, 3)
    assert constant_value(parse_ppy_expr("exp(1)")) is None
    assert is_zero(parse_ppy_expr("x * 0 + 2 - 2"))
    assert not is_zero(parse_ppy_expr("x"))
    assert size(parse_ppy_expr("x + 1")) == 3
    assert max_exponent(parse_ppy_expr("x ** 7 + y ** 3")) == 7


_NAMES = ("x", "y", "p")


def _expressions() -> st.SearchStrategy[Expr]:
    leaves = st.one_of(
        st.integers(min_value=0, max_value=5).map(NatLitExpr),
        st.fractions(min_value=-3, max_value=3, max_denominator=4).map(
            lambda f: RealLitExpr(abs(f)) if f >= 0 else UnopExpr(Unop.MINUS, RealLitExpr(-f))),
        st.sampled_from(_NAMES).map(VarExpr))

    def extend(children: st.SearchStrategy[Expr]) -> st.SearchStrategy[Expr]:
        binary = st.builds(BinopExpr, st.sampled_from([Binop.PLUS, Binop.MINUS, Binop.TIMES, Binop.DIVIDE]),
                           children, children)
        powers = st.builds(lambda base, k: BinopExpr(Binop.POWER, base, NatLitExpr(k)), children,
                           st.integers(min_value=0, max_value=3))
        return st.one_of(binary, powers, children.map(lambda child: UnopExpr(Unop.MINUS, child)))
    return st.recursive(leaves, extend, max_leaves=8)


_POINT = {"x": Fraction(3, 7), "y": Fraction(-5, 2), "p": Fraction(11, 13)}


@settings(max_examples=200, deadline=None)
@given(_expressions())
def test_normal_form_keeps_the_value_and_is_idempotent(expr):
    try:
        normal = normal_form(expr)
    except ZeroDivisionError:
        return
    before, after = value_at(expr, _POINT), value_at(normal, _POINT)
    if before is not None and after is not None:
        assert before == after
    assert normal_form(normal) == normal


@settings(max_examples=200, deadline=None)
@given(st.lists(_expressions(), min_size=2, max_size=4), st.randoms(use_true_random=False))
def test_normal_form_does_not_depend_on_the_order(terms, random):
    """Sums and products in any order of their operands have one normal form."""
    for operator in (Binop.PLUS, Binop.TIMES):
        shuffled = list(terms)
        random.shuffle(shuffled)
        try:
            assert normal_form(BinopExpr.reduce(operator, terms)) == normal_form(BinopExpr.reduce(operator, shuffled))
        except ZeroDivisionError:
            pass
