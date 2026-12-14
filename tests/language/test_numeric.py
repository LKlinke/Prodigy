"""Numeric approximation and comparison of results (``prodigy.language.numeric``) and their LaTeX
(``prodigy.language.latex_printer``)."""
import math

import pytest

from prodigy.distribution.result import chain
from prodigy.language import (Binop, BinopExpr, Constant, ConstantExpr, MathCallExpr, MathFunction, NatLitExpr,
                              VarExpr)
from prodigy.language.latex_printer import expr_to_latex
from prodigy.language.normal_form import max_exponent, normal_form, size
from prodigy.language.numeric import approximate, compare, is_infinity
from prodigy.language.ppy_parser import parse_ppy_expr
from prodigy.language.ppy_printer import expr_to_ppy


def _expr(text):
    return parse_ppy_expr(text)


@pytest.mark.parametrize("text, value", [
    ("1/3", 1 / 3),
    ("exp(1) - 1", math.e - 1),
    ("sqrt(2) / 2", math.sqrt(2) / 2),
    ("log(2) + exp(2)", math.log(2) + math.exp(2)),
    ("min(1/2, 1/3)", 1 / 3),
    ("max(1/2, sin(1))", math.sin(1)),
    ("2 ** (1/2)", math.sqrt(2)),
])
def test_approximate(text, value):
    assert approximate(_expr(text)) == pytest.approx(value)


@pytest.mark.parametrize("text", ["x / 2", "∞", "log(0 - 1)", "1 / (1 - 1)"])
def test_no_approximation(text):
    assert approximate(_expr(text)) is None


@pytest.mark.parametrize("left, right, expected", [
    ("1/3", "1/2", -1),
    ("1/2", "1/2", 0),
    ("exp(1)", "2", 1),
    ("sqrt(2)", "7/5", 1),
    ("∞", "10 ** 9", 1),
    ("1", "∞", -1),
    ("∞", "∞", 0),
])
def test_compare_decides(left, right, expected):
    assert compare(_expr(left), _expr(right)) == expected


@pytest.mark.parametrize("left, right", [
    ("p", "1/2"),  # a name
    ("sqrt(2) * sqrt(3)", "sqrt(6)"),  # equal irrational numbers with other normal forms
])
def test_compare_is_undecided(left, right):
    assert compare(_expr(left), _expr(right)) is None


def test_pi_is_a_number():
    # an expression alone reads pi as a name; a program without a name pi has the constant
    pi = ConstantExpr(Constant.PI)
    assert approximate(pi) == pytest.approx(math.pi)
    assert compare(pi, _expr("355/113")) == -1 and compare(pi, pi) == 0
    assert approximate(_expr("pi")) is None


def test_long_sums_are_no_deep_recursion():
    # a result may be a sum of thousands of terms; nothing on the way to the output recurses per term
    terms = chain(Binop.PLUS, [MathCallExpr(MathFunction.SQRT, [NatLitExpr(k)]) for k in range(1, 3000)])
    assert approximate(BinopExpr(Binop.MINUS, terms, terms)) == 0
    assert compare(terms, NatLitExpr(0)) == 1
    powers = chain(Binop.PLUS, [BinopExpr(Binop.POWER, VarExpr("x"), NatLitExpr(k)) for k in range(1, 3000)])
    normal = normal_form(BinopExpr(Binop.TIMES, NatLitExpr(2), powers))
    assert size(normal) > 6000 and max_exponent(normal) == 2999
    assert expr_to_ppy(normal).startswith("2 * x") and expr_to_latex(normal).startswith("2 x")


def test_is_infinity():
    assert is_infinity(_expr("∞"))
    assert not is_infinity(_expr("-∞"))
    assert not is_infinity(_expr("∞ + x"))


@pytest.mark.parametrize("text, latex", [
    ("1/3", "\\frac{1}{3}"),
    ("x / 2 + x ** 2 / 2", "\\frac{x}{2} + \\frac{x^{2}}{2}"),
    ("sqrt(1 - x)", "\\sqrt{1 - x}"),
    ("exp(x - 1)", "\\exp\\left(-1 + x\\right)"),
    ("∞", "\\infty"),
])
def test_latex(text, latex):
    assert expr_to_latex(normal_form(_expr(text))) == latex
