"""
-------
Results
-------

A result of a distribution — its mass, a probability, an expected value, a coefficient, its closed form — is an
expression of the language (:mod:`prodigy.language` AST), or :class:`NotRepresentable` where the language cannot
write it (#572, PR 7b; ``docs/source/design-measure.md`` §4.11 and §5.7).

Each engine converts its own expressions into the AST (the hook ``to_expression`` of the engine, by a walk over
the engine's expression tree) and back (``from_expression``); the shared parts of the conversion are here: the
literals, the sums and products, the constant ``pi``, and the names of the constructs that are not representable.
This module imports no computer algebra.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
from typing import AbstractSet, Callable, List, Optional, Union

from prodigy.language.ast import (Binop, BinopExpr, Constant, ConstantExpr, Expr, MathCallExpr, MathFunction,
                                  NatLitExpr, RealLitExpr, Unop, UnopExpr, VarExpr)
from prodigy.language.normal_form import NotArithmetic, UndefinedValue, constant_value
from prodigy.language.ppy_grammar import PPY_KEYWORDS

__all__ = ["NotRepresentable", "Result", "Unrepresentable", "integer", "rational", "chain", "power", "name",
           "pi", "infinity", "call", "float_in_text", "NOT_REPRESENTABLE"]

NOT_REPRESENTABLE = "not representable in the language"
"""The start of the text of a result that the language cannot write."""


@dataclass(frozen=True)
class NotRepresentable:
    """A result that the language cannot write; ``construct`` names what it contains that the language lacks (a
    complex number, ``polylog``, a float, …). There is no fallback text: the output says what is missing."""

    construct: str

    def __str__(self) -> str:
        return f"{NOT_REPRESENTABLE}: {self.construct}"

    @property
    def undefined(self) -> bool:
        """Whether the value is undefined or may be infinite (``nan``, complex infinity, or ``∞`` together with a
        construct the language lacks, e.g. ``oo*sign(y)``): such a value is no result (``design-measure.md``
        §5.7)."""
        return self.construct in UNDEFINED or self.construct.startswith(WITH_INFINITY)


INFINITY_SPELLINGS = frozenset({"\\infty", "∞", "oo", "inf", "infinity", "Infinity"})
"""The spellings of infinity in engine text and older printed values (GiNaC writes ``Infinity``)."""

COMPLEX_NUMBER = "complex number"
"""The construct of a value written with the imaginary unit (a root of unity, a negative number to a fractional
power)."""

UNDEFINED = frozenset({"nan", "complex infinity"})
"""The constructs of undefined values (not representable by design)."""

WITH_INFINITY = "∞ with "
"""The prefix of the construct of a value that contains ``∞`` and a construct the language lacks."""


def unrepresentable_with(construct: str, *, nan: bool, complex_infinity: bool, infinite: bool) -> NotRepresentable:
    """The statement for a value that contains ``construct``: an undefined value is named as such first, so that
    it is never taken for a finite one."""
    if nan:
        return NotRepresentable("nan")
    if complex_infinity:
        return NotRepresentable("complex infinity")
    if infinite:
        return NotRepresentable(WITH_INFINITY + construct)
    return NotRepresentable(construct)


Result = Union[Expr, NotRepresentable]
"""A result: an expression of the language, or the statement that the language cannot write it."""


def operand(value: Result) -> Expr:
    """``value`` to compute with, e.g. as a weight. A result that the language cannot write cannot go back into an
    engine: then NotImplementedError names its construct."""
    if isinstance(value, NotRepresentable):
        raise NotImplementedError(f"Computing with a value that is {value} is not implemented.")
    return value


class Unrepresentable(Exception):
    """Raised inside a conversion when it meets ``construct``; the conversion returns
    ``NotRepresentable(construct)``."""

    def __init__(self, construct: str):
        super().__init__(construct)
        self.construct = construct


def integer(value: int) -> Expr:
    """An integer: a literal, negated if negative."""
    literal = NatLitExpr(abs(value))
    return literal if value >= 0 else UnopExpr(Unop.MINUS, literal)


def rational(numerator: int, denominator: int) -> Expr:
    """The number ``numerator / denominator`` (``denominator != 0``)."""
    value = Fraction(numerator, denominator)
    if value.denominator == 1:
        return integer(value.numerator)
    literal = RealLitExpr(abs(value))
    return literal if value > 0 else UnopExpr(Unop.MINUS, literal)


def chain(operator: Binop, operands: List[Expr]) -> Expr:
    """The sum or product of ``operands`` (``0`` or ``1`` if there are none)."""
    if not operands:
        return NatLitExpr(0 if operator == Binop.PLUS else 1)
    return BinopExpr.reduce(operator, operands)


def power(base: Expr, exponent: Expr) -> Expr:
    """``base ** exponent``. A negative number to a non-integer number is the principal value of the engines, a
    complex number (``(-1) ** (2/3)`` is a root of unity), not a real power of the language."""
    try:
        base_value, exponent_value = constant_value(base), constant_value(exponent)
    except (NotArithmetic, UndefinedValue, ZeroDivisionError):
        base_value = exponent_value = None
    if base_value is not None and base_value < 0 and exponent_value is not None and exponent_value.denominator != 1:
        raise Unrepresentable(COMPLEX_NUMBER)
    return BinopExpr(Binop.POWER, base, exponent)


def in_real_form(statement: Result, real_form: Callable[[], Optional[Result]]) -> Result:
    """
    A value that the language cannot write only because the engine writes it with the imaginary unit, written in
    real form by the engine's hook ``real_form`` (a value with roots of unity, e.g. the probability of a residue
    class, is real: ``exp(2*pi*I/3) + exp(-2*pi*I/3)`` is ``2 * cos(2 * pi / 3)``). The hook returns None unless it
    proves that the imaginary part is 0; then the value stays not representable (``complex number``), it is
    never dropped. Every other statement is returned as it is.
    """
    if isinstance(statement, NotRepresentable) and statement.construct == COMPLEX_NUMBER:
        real = real_form()
        if real is not None:
            return real
    return statement


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def name(text: str) -> Expr:
    """A variable or parameter; a name the language cannot spell (an engine's own symbol) is not representable."""
    if not _IDENTIFIER.fullmatch(text) or text in PPY_KEYWORDS:
        raise Unrepresentable(f"the name {text}")
    return VarExpr(text)


def pi(names: AbstractSet[str]) -> Expr:
    """The constant π; not representable where ``pi`` is a name of the program (it would read back as that
    name)."""
    if "pi" in names:
        raise Unrepresentable("pi (the program declares a name pi)")
    return ConstantExpr(Constant.PI)


def infinity(positive: bool = True) -> Expr:
    """``∞`` or ``-∞``."""
    literal = RealLitExpr.infinity()
    return literal if positive else UnopExpr(Unop.MINUS, literal)


def call(function_name: str, arguments: List[Expr]) -> Expr:
    """A call of a mathematical function of the language by its engine name (``exp``, ``Min``, …); any other
    function is not representable. Euler's number ``E`` is written ``exp(1)``."""
    function = MathFunction.named(function_name.lower())
    if function is None:
        raise Unrepresentable(function_name)
    if function.is_extremum and len(arguments) == 1:
        return arguments[0]
    if (len(arguments) >= 2) != function.is_extremum:
        raise Unrepresentable(f"{function_name} with {len(arguments)} arguments")
    return MathCallExpr(function, arguments)


_FLOAT_LITERAL = re.compile(r"(?<![A-Za-z_0-9.])\d+\.\d*(?:[eE][-+]?\d+)?")


def float_in_text(text: str) -> bool:
    """Whether the engine text ``text`` contains a floating-point literal (``0.5``, ``1.0E-5``)."""
    return _FLOAT_LITERAL.search(text) is not None
