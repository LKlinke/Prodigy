"""
-----------------------------
Numbers of result expressions
-----------------------------

The numbers that results stand for, without computer algebra (#572, PR 7b):

- :func:`approximate` is the floating-point approximation that the output shows next to an exact value (the
  ``*_float`` fields of a result). It is asked for, and marked as an approximation; it never enters an exact result.
- :func:`compare` decides ``a < b``, ``a = b`` or ``a > b`` for two parameter-free results soundly: exactly for
  rational numbers, otherwise by interval arithmetic (:mod:`mpmath.iv`), which decides only when the intervals
  are disjoint. Undecided is ``None``, never a guess.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from mpmath import iv

from prodigy.language.ast import (Binop, BinopExpr, ConstantExpr, Expr, MathCallExpr, MathFunction, NatLitExpr,
                                  RealLitExpr, Unop, UnopExpr)
from prodigy.language.normal_form import NotArithmetic, constant_value, normal_form

__all__ = ["approximate", "compare", "is_infinity"]

Number = Union[Fraction, float]

_FLOAT_FUNCTIONS: Dict[MathFunction, Callable[[float], float]] = {
    MathFunction.EXP: math.exp, MathFunction.LOG: math.log, MathFunction.SQRT: math.sqrt,
    MathFunction.SIN: math.sin, MathFunction.COS: math.cos, MathFunction.TAN: math.tan,
}


class _NoValue(Exception):
    """The expression has no number (a name, a pole, a complex value)."""


def _float(expr: Expr) -> Number:  # pylint: disable=too-many-return-statements
    """The value of ``expr``: exact where only rational operations occur, a float otherwise."""
    if isinstance(expr, NatLitExpr):
        return Fraction(expr.value)
    if isinstance(expr, RealLitExpr):
        if expr.is_infinite():
            return math.inf if expr.value > 0 else -math.inf
        return expr.to_fraction()
    if isinstance(expr, ConstantExpr):
        return math.pi
    if isinstance(expr, UnopExpr) and expr.operator == Unop.MINUS:
        return -_float(expr.expr)
    if isinstance(expr, MathCallExpr):
        arguments = [_float(argument) for argument in expr.arguments]
        if expr.function == MathFunction.MIN:
            return min(arguments)
        if expr.function == MathFunction.MAX:
            return max(arguments)
        try:
            return _FLOAT_FUNCTIONS[expr.function](float(arguments[0]))
        except (ValueError, OverflowError) as error:
            raise _NoValue() from error
    if isinstance(expr, BinopExpr):
        return _float_binary(expr)
    raise _NoValue()


_FIELD = (Binop.PLUS, Binop.MINUS, Binop.TIMES, Binop.DIVIDE)
"""The field operations: a left-nested chain of them (a long sum of a result) is evaluated in a loop."""


def _chain(expr: BinopExpr) -> Tuple[Expr, List[BinopExpr]]:
    """The leftmost operand of the chain of field operations ``expr`` and its links, innermost first."""
    links: List[BinopExpr] = []
    left: Expr = expr
    while isinstance(left, BinopExpr) and left.operator in _FIELD:
        links.append(left)
        left = left.lhs
    return left, links[::-1]


def _float_binary(expr: BinopExpr) -> Number:
    if expr.operator in _FIELD:
        first, links = _chain(expr)
        value = _float(first)
        for link in links:
            value = _float_operation(link.operator, value, _float(link.rhs))
        return value
    return _float_operation(expr.operator, _float(expr.lhs), _float(expr.rhs))


def _float_operation(operator: Binop, left: Number, right: Number) -> Number:
    try:
        if operator == Binop.PLUS:
            return left + right
        if operator == Binop.MINUS:
            return left - right
        if operator == Binop.TIMES:
            return left * right
        if operator == Binop.DIVIDE:
            return left / right
        if operator == Binop.POWER:
            if isinstance(left, Fraction) and isinstance(right, Fraction) and right.denominator == 1 \
                    and abs(right.numerator) <= 65536:
                return left ** right.numerator
            value = float(left) ** float(right)
            if isinstance(value, complex):
                raise _NoValue()
            return value
    except (ZeroDivisionError, OverflowError) as error:
        raise _NoValue() from error
    raise _NoValue()


def approximate(expr: Expr) -> Optional[float]:
    """The floating-point value of the parameter-free arithmetic expression ``expr``; None if it has names, is
    not a finite real number, or cannot be evaluated."""
    try:
        value = float(_float(expr))
    except (_NoValue, OverflowError, TypeError):
        return None
    return value if math.isfinite(value) else None


def is_infinity(expr: Expr) -> bool:
    """Whether ``expr`` is ``∞`` itself (not a sum or product with it)."""
    return isinstance(expr, RealLitExpr) and expr.is_infinite() and expr.value > 0


def _interval(expr: Expr) -> Any:  # pylint: disable=too-many-return-statements
    """An :mod:`mpmath.iv` interval that contains the value of ``expr`` (at the current precision)."""
    if isinstance(expr, NatLitExpr):
        return iv.mpf(expr.value)
    if isinstance(expr, RealLitExpr):
        if expr.is_infinite():
            raise _NoValue()
        value = expr.to_fraction()
        return iv.mpf(value.numerator) / iv.mpf(value.denominator)
    if isinstance(expr, ConstantExpr):
        return iv.pi
    if isinstance(expr, UnopExpr) and expr.operator == Unop.MINUS:
        return -_interval(expr.expr)
    if isinstance(expr, MathCallExpr):
        return _interval_call(expr)
    if isinstance(expr, BinopExpr) and expr.operator == Binop.POWER:
        return _interval_power(expr, _interval(expr.lhs), _interval(expr.rhs))
    if isinstance(expr, BinopExpr) and expr.operator in _FIELD:
        first, links = _chain(expr)
        value = _interval(first)
        for link in links:
            value = _interval_operation(link.operator, value, _interval(link.rhs))
        return value
    raise _NoValue()


def _interval_operation(operator: Binop, left: Any, right: Any) -> Any:
    if operator == Binop.PLUS:
        return left + right
    if operator == Binop.MINUS:
        return left - right
    if operator == Binop.TIMES:
        return left * right
    if right.a <= 0 <= right.b:
        raise _NoValue()
    return left / right


def _interval_power(expr: BinopExpr, left: Any, right: Any) -> Any:
    if isinstance(expr.rhs, NatLitExpr):
        return left ** expr.rhs.value
    if left.a <= 0:
        raise _NoValue()
    return iv.exp(right * iv.log(left))  # pylint: disable=no-member  # mpmath creates it at run time


def _interval_call(expr: MathCallExpr) -> Any:
    arguments = [_interval(argument) for argument in expr.arguments]
    if expr.function in (MathFunction.MIN, MathFunction.MAX):
        pick = min if expr.function == MathFunction.MIN else max
        return iv.mpf([pick(argument.a for argument in arguments), pick(argument.b for argument in arguments)])
    (argument,) = arguments
    if expr.function in (MathFunction.LOG, MathFunction.SQRT) and argument.a <= 0:
        raise _NoValue()
    function = {MathFunction.EXP: iv.exp, MathFunction.LOG: iv.log,  # pylint: disable=no-member
                MathFunction.SQRT: iv.sqrt,
                MathFunction.SIN: iv.sin, MathFunction.COS: iv.cos, MathFunction.TAN: iv.tan}[expr.function]
    return function(argument)


def compare(left: Expr, right: Expr) -> Optional[int]:
    """
    -1, 0 or 1 if ``left`` is provably less than, equal to or greater than ``right``; None if undecided (names,
    or values too close to tell apart by interval arithmetic). Equality of irrational numbers is decided only
    where the normal forms are equal.
    """
    exact_left, exact_right = constant_value(left), constant_value(right)
    if exact_left is not None and exact_right is not None:
        return (exact_left > exact_right) - (exact_left < exact_right)
    if is_infinity(left) or is_infinity(right):
        if is_infinity(left) and is_infinity(right):
            return 0
        other = right if is_infinity(left) else left
        if approximate(other) is None:
            return None
        return 1 if is_infinity(left) else -1
    try:
        if normal_form(left) == normal_form(right):
            return 0
    except (NotArithmetic, ZeroDivisionError):
        return None
    before = iv.dps
    try:
        for digits in (30, 120):
            iv.dps = digits
            low, high = _interval(left), _interval(right)
            if low.b < high.a:
                return -1
            if low.a > high.b:
                return 1
    except (_NoValue, ValueError, ZeroDivisionError, TypeError):
        return None
    finally:
        iv.dps = before
    return None
