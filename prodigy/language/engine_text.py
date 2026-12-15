"""
---------------------------
Engine text of expressions
---------------------------

:func:`to_engine_text` writes an expression of a program as *engine text*, the one format in which expressions
reach the computer algebra of the engines as strings (SymPy and GiNaC both read it). The format is described in
``docs/source/language-design.md`` ("Engine text"); the one parser of it is
:func:`prodigy.distribution.engine_text.parse_engine_text`. Only expressions go to an engine as text:
instructions and programs never do, and ``str()`` of every node of the AST is its ``.ppy`` form
(:mod:`prodigy.language.ppy_printer`).

This module knows nothing of SymPy or the engines; it only writes the text.

.. doctest::

    >>> from prodigy.language.ppy_parser import parse_ppy_expr
    >>> to_engine_text(parse_ppy_expr("x ** 2 + 3 * y"))
    '((x) ^ (2)) + (3 * y)'
    >>> to_engine_text(parse_ppy_expr("(1/2) / (3/4)"))
    '(1/2) / (3/4)'
    >>> to_engine_text(parse_ppy_expr("x < 2 and not true"))
    '(x < 2) & not true'
"""
from __future__ import annotations

import functools
from typing import Union

from prodigy.language.ast.expressions import (Binop, BinopExpr, BoolLitExpr, CategoricalExpr, Constant, ConstantExpr,
                                              ExpectationExpr, Expr, ExprClass, FunctionCallExpr, InferExpr,
                                              MathCallExpr, MathFunction, NatLitExpr, ProbabilityExpr, RealLitExpr,
                                              SampleExpr, SubstExpr, Unop, UnopExpr, VarExpr)

__all__ = ["ENGINE_CONSTANTS", "ENGINE_FUNCTIONS", "ENGINE_OPERATORS", "engine_format", "engine_text_of",
           "to_engine_text"]

ENGINE_OPERATORS = {
    Binop.OR: "||",
    Binop.AND: "&",
    Binop.LEQ: "<=",
    Binop.LT: "<",
    Binop.GT: ">",
    Binop.GEQ: ">=",
    Binop.EQ: "=",
    Binop.PLUS: "+",
    Binop.MINUS: "-",
    Binop.TIMES: "*",
    Binop.POWER: "^",
    Binop.DIVIDE: "/",
    Binop.MODULO: "%",
    Binop.FLOOR_DIVIDE: "//",
}
"""The spelling of each binary operator in engine text."""

ENGINE_FUNCTIONS = {function: function.spelling for function in MathFunction} | {
    MathFunction.MIN: "Min", MathFunction.MAX: "Max"}
"""The spelling of each mathematical function in engine text: its ``.ppy`` name, except ``Min`` and ``Max`` (SymPy's
names, which its printer writes; GiNaC has no minimum and cannot read them)."""

ENGINE_CONSTANTS = {Constant.PI: "acos(-1)"}
"""The spelling of each named constant in engine text: a call, as Euler's number is ``exp(1)``, because a name that
is not called may be a variable (``parse_engine_text``) and the engines read ``pi`` differently (GiNaC's π is
``Pi``, SymPy's is ``pi``); both evaluate ``acos(-1)`` to their π."""

_SIMPLE = (VarExpr, BoolLitExpr, NatLitExpr, UnopExpr, ProbabilityExpr, ExpectationExpr, MathCallExpr, ConstantExpr)


def _operand(expr: Expr) -> str:
    """
    An operand: in parentheses unless it is a name, a natural or unsigned decimal literal, a unary operation or
    ``Pr``/``Ex``. A fraction (``1/2``) or a negative literal is compound text, so ``(1/2) / (3/4)`` is not written
    as ``1/2 / 3/4`` (which reads as ``((1/2)/3)/4``).
    """
    text = to_engine_text(expr)
    simple = isinstance(expr, _SIMPLE) or (isinstance(expr, RealLitExpr) and text.replace(".", "", 1).isdigit())
    return text if simple else f"({text})"


@functools.singledispatch
def to_engine_text(expr: Expr) -> str:
    """
    ``expr`` as engine text: every compound operand in parentheses, ``^`` for powers, exact literals (``1/3``,
    ``0.25``), ``&``, ``||``, ``not`` and ``=`` for the Boolean operators and equality. The internal nodes that have
    no ``.ppy`` form (substitutions) are written as well; ``categorical``, ``infer`` and ``sample`` only occur in
    messages, never in engine input. One handler per expression class.
    """
    raise TypeError(f"{type(expr).__name__} is not an expression")


@to_engine_text.register
def _variable(expr: VarExpr) -> str:
    return expr.var


@to_engine_text.register
def _bool_literal(expr: BoolLitExpr) -> str:
    return str(expr.value).lower()


@to_engine_text.register(NatLitExpr)
@to_engine_text.register(RealLitExpr)
def _number(expr: Union[NatLitExpr, RealLitExpr]) -> str:
    return str(expr.value)


@to_engine_text.register
def _unary(expr: UnopExpr) -> str:
    if expr.operator == Unop.NEG:
        return f"not {_operand(expr.expr)}"
    return f"-{_operand(expr.expr)}"


_CHAINS = ({Binop.PLUS, Binop.MINUS}, {Binop.TIMES, Binop.DIVIDE})
"""Operators of one level, left associative in both engines' parsers: ``a - b + c`` reads as ``(a - b) + c``."""


@to_engine_text.register
def _binary(expr: BinopExpr) -> str:
    symbol = ENGINE_OPERATORS[expr.operator]
    if expr.operator == Binop.POWER:
        return f"({to_engine_text(expr.lhs)}) {symbol} ({to_engine_text(expr.rhs)})"
    chain = next((operators for operators in _CHAINS if expr.operator in operators), None)
    if chain is None:
        return f"{_operand(expr.lhs)} {symbol} {_operand(expr.rhs)}"
    # a chain of one level (a long sum of a result) is walked in a loop and written without nested parentheses, so
    # that neither the recursion limit nor the parsers' limit of nested parentheses bounds its length
    parts = [f" {symbol} {_operand(expr.rhs)}"]
    left = expr.lhs
    while isinstance(left, BinopExpr) and left.operator in chain:
        parts.append(f" {ENGINE_OPERATORS[left.operator]} {_operand(left.rhs)}")
        left = left.lhs
    return _operand(left) + "".join(reversed(parts))


@to_engine_text.register
def _categorical(expr: CategoricalExpr) -> str:
    return " + ".join(f"{_operand(value)} : {_operand(prob)}" for value, prob in expr.exprs)


@to_engine_text.register
def _substitution(expr: SubstExpr) -> str:
    substitutions = ", ".join(f"{key}/{to_engine_text(value)}" for key, value in expr.subst.items())
    return f"({to_engine_text(expr.expr)})[{substitutions}]"


@to_engine_text.register
def _call(expr: FunctionCallExpr) -> str:
    arguments = [to_engine_text(arg) for arg in expr.params[0]] + \
        [f"{name} := {to_engine_text(arg)}" for name, arg in expr.params[1].items()]
    return f"{expr.function}({', '.join(arguments)})"


@to_engine_text.register
def _math_call(expr: MathCallExpr) -> str:
    return f"{ENGINE_FUNCTIONS[expr.function]}({', '.join(to_engine_text(arg) for arg in expr.arguments)})"


@to_engine_text.register
def _constant(expr: ConstantExpr) -> str:
    return ENGINE_CONSTANTS[expr.constant]


@to_engine_text.register
def _infer(expr: InferExpr) -> str:
    return f"infer {{ {to_engine_text(expr.function)} }}"


@to_engine_text.register
def _sample(expr: SampleExpr) -> str:
    return f"sample {{ {expr.dist} }}"


@to_engine_text.register
def _probability(expr: ProbabilityExpr) -> str:
    return f"Pr[{to_engine_text(expr.cond)}]"


@to_engine_text.register
def _expectation(expr: ExpectationExpr) -> str:
    return f"Ex[{to_engine_text(expr.expr)}]"


def engine_text_of(value: object) -> str:
    """The engine text of an operand that an engine reads: an expression through :func:`to_engine_text`, anything
    else (a variable name, a number, an engine's own value) through :func:`str`."""
    if isinstance(value, ExprClass):
        return to_engine_text(value)  # type: ignore[arg-type]
    return str(value)


def engine_format(template: str, **operands: object) -> str:
    """
    ``template`` with every ``{name}`` replaced by the engine text of the operand ``name`` (:func:`engine_text_of`),
    e.g. ``engine_format("({p}) * {var} + 1 - ({p})", p=p, var=var)`` for a generating function that an engine
    parses.
    """
    return template.format(**{name: engine_text_of(value) for name, value in operands.items()})
