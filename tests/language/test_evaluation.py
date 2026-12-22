"""
Values of expressions and conditions in one state (``prodigy.language.evaluation``): exact, never rounded, and an
error where the value is undefined.
"""
from fractions import Fraction

import pytest

from prodigy.language.evaluation import holds_in, is_natural_expression, position_among_naturals, value_in
from prodigy.language.normal_form import constant_value
from prodigy.language.ppy_parser import parse_ppy_expr


def _value(text, **state):
    return constant_value(value_in(parse_ppy_expr(text), state))


@pytest.mark.parametrize("text,state,expected", [
    ("y*y/2", {"y": 1}, Fraction(1, 2)),
    ("(x + 1)/(y + 2)", {"x": 1, "y": 1}, Fraction(2, 3)),
    ("y // 2", {"y": 3}, 1),
    ("(y/2) % 2", {"y": 5}, Fraction(1, 2)),
    ("y ** 2", {"y": 3}, 9),
    ("4 ** (y/2)", {"y": 1}, 2),
    ("min(x, y/2)", {"x": 1, "y": 1}, Fraction(1, 2)),
    ("max(x, sqrt(y))", {"x": 2, "y": 3}, 2),
    ("sqrt(y)", {"y": 9}, 3),
    ("exp(y) + log(y + 1) + cos(y)", {"y": 0}, 2),
])
def test_values_are_exact(text, state, expected):
    assert _value(text, **state) == expected


@pytest.mark.parametrize("text,state,expected", [
    # natural-number expressions: truncated in every intermediate result
    ("y - 2", {"y": 1}, 0),
    ("(y - 7) + 7", {"y": 5}, 7),
    ("max(y, 2) - 3", {"y": 0}, 0),
    # with `/` or a constant that is no natural number: the rational difference, also where both values are natural
    ("y/2 - 1", {"y": 0}, -1),
    ("y/2 - 1", {"y": 1}, Fraction(-1, 2)),
    ("y - 1/2", {"y": 0}, Fraction(-1, 2)),
    ("3 - y/1", {"y": 5}, -2),
])
def test_a_subtraction_is_truncated_only_between_natural_expressions(text, state, expected):
    assert _value(text, **state) == expected


@pytest.mark.parametrize("text,state,error", [
    ("1/y", {"y": 0}, ZeroDivisionError),
    ("x // y", {"x": 1, "y": 0}, ZeroDivisionError),
    ("x % y", {"x": 1, "y": 0}, ZeroDivisionError),
    ("y ** (x/1 - 1)", {"x": 0, "y": 0}, ZeroDivisionError),
    ("log(y)", {"y": 0}, ValueError),
    ("sqrt(y/1 - 1)", {"y": 0}, ValueError),
    ("(y/1 - 1) ** (1/2)", {"y": 0}, ValueError),
])
def test_an_undefined_value_is_an_error(text, state, error):
    with pytest.raises(error, match="is undefined for .*y = 0"):
        value_in(parse_ppy_expr(text), state)


def test_an_unknown_name_has_no_value():
    with pytest.raises(NotImplementedError, match="the value of p is unknown"):
        holds_in(parse_ppy_expr("x < p"), {"x": 0})


@pytest.mark.parametrize("text,state,expected", [
    ("x < y*y/2", {"x": 0, "y": 1}, True),
    ("x == y/2", {"x": 0, "y": 1}, False),
    ("x < exp(y)", {"x": 2, "y": 1}, True),
    ("x >= exp(y)", {"x": 2, "y": 1}, False),
    ("x == sqrt(y)", {"x": 2, "y": 4}, True),
    ("y == 0 or x < 1/y", {"x": 5, "y": 0}, True),
    ("not (y == 0) and x < 1/y", {"x": 0, "y": 0}, False),
    ("b", {"b": 1}, True),
    ("not b", {"b": 1}, False),
    ("b == true", {"b": 1}, True),
])
def test_conditions(text, state, expected):
    assert holds_in(parse_ppy_expr(text), state) is expected


def test_an_undecided_comparison_is_not_guessed():
    # equal, but the normal forms differ and no interval separates the sides
    with pytest.raises(NotImplementedError, match="is not decided for x = 2, y = 2"):
        holds_in(parse_ppy_expr("sqrt(y) * sqrt(y) == x"), {"x": 2, "y": 2})


@pytest.mark.parametrize("text,expected", [
    ("7", 7), ("7/3", Fraction(7, 3)), ("1/2 - 3", Fraction(-5, 2)),
    ("exp(1)", Fraction(5, 2)), ("log(1/2)", Fraction(-1, 2)), ("sqrt(10**6 + 1)", 1000 + Fraction(1, 2)),
])
def test_the_position_among_the_naturals(text, expected):
    assert position_among_naturals(value_in(parse_ppy_expr(text), {})) == expected


def test_an_undetermined_position_is_none():
    # e^100 has more digits than a float: the two integers around it are not found
    assert position_among_naturals(value_in(parse_ppy_expr("exp(100)"), {})) is None


def test_natural_expressions():
    natural = lambda text: is_natural_expression(parse_ppy_expr(text), {"x", "y"})  # noqa: E731
    assert natural("x - 2*y % 3") and natural("max(x, y) ** 2")
    assert not natural("x/2") and not natural("x - p") and not natural("x + 0.5") and not natural("sqrt(x)")
