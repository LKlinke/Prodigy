"""
---------------------------------
LaTeX of arithmetic expressions
---------------------------------

The LaTeX form of a result expression (the ``latex`` fields of a result, rendered by the GUI), written from the AST
like the ``.ppy`` text (:mod:`prodigy.language.ppy_printer`), so that both engines give the same LaTeX (#572,
PR 7b). Quotients are ``\\frac``, products ``\\cdot`` where two numbers meet and juxtaposition otherwise, names of
more than one letter are ``\\mathit``.
"""
from __future__ import annotations

from typing import Tuple

from prodigy.language.ast import (Binop, BinopExpr, ConstantExpr, Expr, MathCallExpr, MathFunction, NatLitExpr,
                                  RealLitExpr, Unop, UnopExpr, VarExpr)

__all__ = ["expr_to_latex"]

_SUM, _PRODUCT, _UNARY, _POWER, _ATOM = range(1, 6)

_FUNCTIONS = {MathFunction.EXP: "\\exp", MathFunction.LOG: "\\log", MathFunction.SIN: "\\sin",
              MathFunction.COS: "\\cos", MathFunction.TAN: "\\tan", MathFunction.MIN: "\\min",
              MathFunction.MAX: "\\max"}


def _name(name: str) -> str:
    escaped = name.replace("_", "\\_")
    return escaped if len(name) == 1 else f"\\mathit{{{escaped}}}"


def _wrap(expr: Expr, minimum: int) -> str:
    text, level = _latex(expr)
    return text if level >= minimum else f"\\left({text}\\right)"


def _starts_with_digit(text: str) -> bool:
    return text[:1].isdigit()


def _latex(expr: Expr) -> Tuple[str, int]:  # pylint: disable=too-many-return-statements
    if isinstance(expr, NatLitExpr):
        return str(expr.value), _ATOM
    if isinstance(expr, RealLitExpr):
        if expr.is_infinite():
            return ("\\infty" if expr.value > 0 else "-\\infty"), _ATOM
        value = expr.to_fraction()
        if value.denominator == 1:
            return str(value.numerator), _ATOM
        sign = "-" if value < 0 else ""
        return f"{sign}\\frac{{{abs(value.numerator)}}}{{{value.denominator}}}", _PRODUCT
    if isinstance(expr, VarExpr):
        return _name(expr.var), _ATOM
    if isinstance(expr, ConstantExpr):
        return "\\pi", _ATOM
    if isinstance(expr, UnopExpr) and expr.operator == Unop.MINUS:
        if isinstance(expr.expr, RealLitExpr) and not expr.expr.is_infinite():
            return f"-{_latex(expr.expr)[0]}", _PRODUCT
        return f"-{_wrap(expr.expr, _UNARY)}", _UNARY
    if isinstance(expr, MathCallExpr):
        arguments = [_latex(argument)[0] for argument in expr.arguments]
        if expr.function == MathFunction.SQRT:
            return f"\\sqrt{{{arguments[0]}}}", _ATOM
        return f"{_FUNCTIONS[expr.function]}\\left({', '.join(arguments)}\\right)", _ATOM
    if isinstance(expr, BinopExpr):
        return _binary(expr)
    raise ValueError(f"{type(expr).__name__} has no LaTeX form here.")


def _binary(expr: BinopExpr) -> Tuple[str, int]:
    if expr.operator in (Binop.PLUS, Binop.MINUS):
        # a long sum is walked in a loop, so that its length is not bounded by the recursion limit
        parts = []
        first: Expr = expr
        while isinstance(first, BinopExpr) and first.operator in (Binop.PLUS, Binop.MINUS):
            symbol = "+" if first.operator == Binop.PLUS else "-"
            parts.append(f" {symbol} {_wrap(first.rhs, _SUM + 1)}")
            first = first.lhs
        return _wrap(first, _SUM) + "".join(reversed(parts)), _SUM
    if expr.operator == Binop.TIMES:
        left, right = _wrap(expr.lhs, _PRODUCT), _wrap(expr.rhs, _PRODUCT + 1)
        separator = " \\cdot " if _starts_with_digit(right) or right.startswith("-") else " "
        return f"{left}{separator}{right}", _PRODUCT
    if expr.operator == Binop.DIVIDE:
        return f"\\frac{{{_latex(expr.lhs)[0]}}}{{{_latex(expr.rhs)[0]}}}", _ATOM
    if expr.operator == Binop.POWER:
        exponent = expr.rhs
        if isinstance(exponent, RealLitExpr) and not exponent.is_infinite():
            value = exponent.to_fraction()
            text = str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
        else:
            text = _latex(exponent)[0]
        return f"{_wrap(expr.lhs, _ATOM)}^{{{text}}}", _POWER
    raise ValueError(f"The operator {expr.operator} has no LaTeX form here.")


def expr_to_latex(expr: Expr) -> str:
    """
    The LaTeX form of the arithmetic expression ``expr``.

    .. doctest::

        >>> from prodigy.language.normal_form import normal_form
        >>> from prodigy.language.ppy_parser import parse_ppy_expr
        >>> print(expr_to_latex(normal_form(parse_ppy_expr("(1 - p) * x ** 2 / (2 - x) + exp(-3)"))))
        \\exp\\left(-3\\right) + \\frac{x^{2} \\left(1 - p\\right)}{2 - x}
    """
    return _latex(expr)[0]
