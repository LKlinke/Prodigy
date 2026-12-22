"""
-----------------------------------
Values of expressions in one state
-----------------------------------

The value of an arithmetic expression and the truth of a condition in a program state (natural numbers for the
variables), exactly and without an engine:

- rational operations are computed over the rationals and never rounded: ``y*y/2`` is ``1/2`` for ``y = 1``;
- ``a - b`` is truncated at 0 (monus) if ``a`` and ``b`` are natural-number expressions
  (:func:`is_natural_expression`), and the rational difference, which may be negative, otherwise (e.g. ``y/2 - 1``).
  This depends on the expression, not on the values that ``a`` and ``b`` happen to have in the state;
- ``//`` rounds down, ``a % b`` is ``a - b * (a // b)``;
- ``min`` and ``max`` choose an argument; the other functions and ``pi`` stay symbolic where their value is not
  rational. Such numbers are compared by interval arithmetic (:func:`~prodigy.language.numeric.compare`);
- a boolean counts as 1 or 0.

An undefined value (a division by zero, ``log(0)``, ``sqrt(-1)``) is an error, never a number. A comparison that is
not decided raises a NotImplementedError; it is never guessed.
"""
from __future__ import annotations

import math
import operator
from fractions import Fraction
from typing import AbstractSet, Mapping, Optional, Union

from prodigy.language.ast import (Binop, BinopExpr, BoolLitExpr, ConstantExpr, Expr, MathCallExpr, MathFunction,
                                  NatLitExpr, RealLitExpr, Unop, UnopExpr, VarExpr)
from prodigy.language.ast.walk import name_uses
from prodigy.language.normal_form import constant_value
from prodigy.language.numeric import approximate, compare
from prodigy.language.operations import value_literal

__all__ = ["holds_in", "is_natural_expression", "position_among_naturals", "rational_literal", "value_in"]

Number = Union[Fraction, Expr]
"""A rational number, or a parameter-free expression whose value is not known to be rational."""

_NATURAL_OPERATORS = (Binop.PLUS, Binop.MINUS, Binop.TIMES, Binop.MODULO, Binop.FLOOR_DIVIDE, Binop.POWER)

_COMPARISONS = {Binop.EQ: operator.eq, Binop.LEQ: operator.le, Binop.LT: operator.lt, Binop.GT: operator.gt,
                Binop.GEQ: operator.ge}

_AT_ZERO = {MathFunction.EXP: 1, MathFunction.SIN: 0, MathFunction.COS: 1, MathFunction.TAN: 0}
"""The rational values of the functions at 0."""


def is_natural_expression(expression: Expr, variables: AbstractSet[str]) -> bool:
    """
    Whether ``expression`` has a natural number as value in every state: it is built from the variables in
    ``variables``, natural number literals, ``+ - * % // ^`` and ``min``/``max`` (no division ``/``, no parameters, no
    constants that are not natural numbers). A ``-`` between two such expressions is truncated subtraction (monus).
    """
    if isinstance(expression, NatLitExpr):
        return True
    if isinstance(expression, RealLitExpr):
        if expression.is_infinite():
            return False
        value = expression.to_fraction()
        return value.denominator == 1 and value >= 0
    if isinstance(expression, VarExpr):
        return expression.var in variables
    if isinstance(expression, MathCallExpr) and expression.function.is_extremum:
        return all(is_natural_expression(argument, variables) for argument in expression.arguments)
    if isinstance(expression, BinopExpr) and expression.operator in _NATURAL_OPERATORS:
        return is_natural_expression(expression.lhs, variables) and is_natural_expression(expression.rhs, variables)
    return False


def rational_literal(value: Fraction) -> Expr:
    """``value`` as an expression of natural numbers and operators: ``3``, ``3/2``, ``((-1) * 3)/2``."""
    numerator = value_literal(value.numerator)
    return numerator if value.denominator == 1 else BinopExpr(Binop.DIVIDE, numerator, NatLitExpr(value.denominator))


def value_in(expression: Expr, state: Mapping[str, int]) -> Expr:
    """
    The value of the arithmetic expression ``expression`` in ``state``: a :func:`rational_literal`, or an expression
    without variables if the value is not known to be rational.

    .. doctest::

        >>> from prodigy.language.ppy_parser import parse_ppy_expr
        >>> print(value_in(parse_ppy_expr("y*y/2"), {"y": 1}), value_in(parse_ppy_expr("y - 2"), {"y": 1}))
        1 / 2 0
        >>> value_in(parse_ppy_expr("1/y"), {"y": 0})
        Traceback (most recent call last):
        ...
        ZeroDivisionError: Division by zero: 1 / y is undefined for y = 0
    """
    value = _value(expression, state)
    return rational_literal(value) if isinstance(value, Fraction) else value


def holds_in(condition: Expr, state: Mapping[str, int]) -> bool:
    """
    Whether ``condition`` holds in ``state``. ``and`` and ``or`` evaluate the right side only if needed.

    .. doctest::

        >>> from prodigy.language.ppy_parser import parse_ppy_expr
        >>> holds_in(parse_ppy_expr("x < y*y/2"), {"x": 0, "y": 1})
        True
        >>> holds_in(parse_ppy_expr("y == 0 or x < 1/y"), {"x": 0, "y": 0})
        True
    """
    if isinstance(condition, BoolLitExpr):
        return condition.value
    if isinstance(condition, UnopExpr) and condition.operator == Unop.NEG:
        return not holds_in(condition.expr, state)
    if isinstance(condition, VarExpr):
        # a bool variable: it holds where it is not 0
        return _value(condition, state) != 0
    if isinstance(condition, BinopExpr):
        if condition.operator in (Binop.OR, Binop.AND):
            left_holds = holds_in(condition.lhs, state)
            return left_holds if left_holds == (condition.operator == Binop.OR) else holds_in(condition.rhs, state)
        if condition.operator in _COMPARISONS:
            order = _order(_value(condition.lhs, state), _value(condition.rhs, state), condition, state)
            return bool(_COMPARISONS[condition.operator](order, 0))
    raise AssertionError(f"Not a condition: {condition}")


def position_among_naturals(value: Expr) -> Optional[Fraction]:
    """
    A rational number that compares with every natural number as ``value`` (:func:`value_in`) does: ``value`` itself
    if it is rational, else the middle between the two integers around it. None if these are not determined.
    """
    exact = constant_value(value)
    if exact is not None:
        return exact
    near = approximate(value)
    if near is None:
        return None
    for lower in (math.floor(near) + step for step in (0, -1, 1)):
        if compare(value_literal(lower), value) == -1 and compare(value, value_literal(lower + 1)) == -1:
            return lower + Fraction(1, 2)
    return None


def _undefined(expression: Expr, state: Mapping[str, int], what: str = "") -> str:
    """The text ``… is undefined for y = 0``."""
    names = {use.var for use in name_uses(expression) if isinstance(use, VarExpr)}
    values = ", ".join(f"{name} = {state[name]}" for name in sorted(names) if name in state)
    return f"{what}{expression} is undefined" + (f" for {values}" if values else "")


def _expression(value: Number) -> Expr:
    return rational_literal(value) if isinstance(value, Fraction) else value


def _simplified(expression: Expr) -> Number:
    """The rational number that ``expression`` provably is, else ``expression``."""
    value = constant_value(expression)
    return expression if value is None else value


def _order(left: Number, right: Number, expression: Expr, state: Mapping[str, int]) -> int:
    """-1, 0 or 1 as ``left`` is less than, equal to or greater than ``right``, two values in ``expression``."""
    if isinstance(left, Fraction) and isinstance(right, Fraction):
        return (left > right) - (left < right)
    order = compare(_expression(left), _expression(right))
    if order is None:
        raise NotImplementedError(f"Not implemented: {expression} is not decided for "
                                  f"{', '.join(f'{name} = {value}' for name, value in sorted(state.items()))}")
    return order


def _value(expression: Expr, state: Mapping[str, int]) -> Number:  # pylint: disable=too-many-return-statements
    if isinstance(expression, (NatLitExpr, BoolLitExpr)):
        return Fraction(int(expression.value))
    if isinstance(expression, RealLitExpr) and not expression.is_infinite():
        return expression.to_fraction()
    if isinstance(expression, VarExpr):
        if expression.var not in state:
            raise NotImplementedError(f"Not implemented: the value of {expression.var} is unknown")
        return Fraction(state[expression.var])
    if isinstance(expression, ConstantExpr):
        return expression
    if isinstance(expression, MathCallExpr):
        return _call(expression, state)
    if isinstance(expression, UnopExpr) and expression.operator == Unop.MINUS:
        value = _value(expression.expr, state)
        return -value if isinstance(value, Fraction) else UnopExpr(Unop.MINUS, value)
    if isinstance(expression, BinopExpr) and not expression.operator.returns_boolean():
        return _operation(expression, state)
    if isinstance(expression, (UnopExpr, BinopExpr)):
        return Fraction(int(holds_in(expression, state)))
    raise NotImplementedError(f"Not implemented: the value of {expression} in a condition")


def _call(expression: MathCallExpr, state: Mapping[str, int]) -> Number:
    arguments = [_value(argument, state) for argument in expression.arguments]
    if expression.function.is_extremum:
        sign = -1 if expression.function == MathFunction.MIN else 1
        best = arguments[0]
        for argument in arguments[1:]:
            if _order(argument, best, expression, state) == sign:
                best = argument
        return best
    (argument,) = arguments
    symbolic = MathCallExpr(expression.function, [_expression(argument)])
    if expression.function in (MathFunction.LOG, MathFunction.SQRT):
        sign = _order(argument, Fraction(0), expression, state)
        if sign < 0 or (sign == 0 and expression.function == MathFunction.LOG):
            raise ValueError(_undefined(expression, state))
        if expression.function == MathFunction.SQRT:
            root = _simplified(BinopExpr(Binop.POWER, _expression(argument), RealLitExpr(Fraction(1, 2))))
            return root if isinstance(root, Fraction) else symbolic
        return Fraction(0) if argument == 1 else symbolic
    return Fraction(_AT_ZERO[expression.function]) if argument == 0 else symbolic


def _operation(expression: BinopExpr, state: Mapping[str, int]) -> Number:
    left, right = _value(expression.lhs, state), _value(expression.rhs, state)
    if expression.operator in (Binop.DIVIDE, Binop.FLOOR_DIVIDE, Binop.MODULO) \
            and _order(right, Fraction(0), expression, state) == 0:
        raise ZeroDivisionError(_undefined(expression, state, "Division by zero: "))
    if not (isinstance(left, Fraction) and isinstance(right, Fraction)):
        return _symbolic_operation(expression, left, right)
    if expression.operator == Binop.MINUS:
        truncated = is_natural_expression(expression, state.keys())
        return max(left - right, Fraction(0)) if truncated else left - right
    if expression.operator == Binop.POWER:
        return _power(expression, left, right, state)
    if expression.operator == Binop.MODULO:
        return left - right * (left // right)
    return Fraction({Binop.PLUS: operator.add, Binop.TIMES: operator.mul, Binop.DIVIDE: operator.truediv,
                     Binop.FLOOR_DIVIDE: operator.floordiv}[expression.operator](left, right))


def _symbolic_operation(expression: BinopExpr, left: Number, right: Number) -> Number:
    """An operation with an operand that is not known to be rational."""
    if expression.operator in (Binop.FLOOR_DIVIDE, Binop.MODULO):
        raise NotImplementedError(f"Not implemented: {expression} with an operand that is not a rational number")
    return _simplified(BinopExpr(expression.operator, _expression(left), _expression(right)))


def _power(expression: Expr, base: Fraction, exponent: Fraction, state: Mapping[str, int]) -> Number:
    if base == 0 and exponent < 0:
        raise ZeroDivisionError(_undefined(expression, state, "Division by zero: "))
    if exponent.denominator == 1:
        return base ** exponent.numerator
    if base < 0:
        raise ValueError(_undefined(expression, state))
    return _simplified(BinopExpr(Binop.POWER, rational_literal(base), RealLitExpr(exponent)))
