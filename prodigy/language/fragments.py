"""
Named fragments of the language: the constructs a part of the analysis covers, and one check that names the first
construct of a program part outside a fragment, with its position.

- :data:`TEMPLATE_CALCULUS`: the loop-free programs of the exact template calculus and the explicit-state semantics
  (``prodigy.analysis.loops.invariants.bounds``): the instructions ``skip``, ``abort``, ``observe``, probabilistic
  choice, ``if`` and assignment, no loop; natural and finite rational literals, ``true``/``false``, variables,
  ``not``, ``+ - * / %``, ``and``/``or`` and the comparisons ``< <= == > >=``; the calls of :data:`DISTRIBUTIONS`,
  each as the whole right-hand side of an assignment.
- :data:`LOOP_FREE_BODY`: the loop bodies that ``lower_bound_by_finite_subinvariant`` accepts. As
  :data:`TEMPLATE_CALCULUS`, but any call is accepted anywhere, since the body runs through the general forward
  analysis.
- :data:`WITHOUT_OBSERVE`: every program without ``observe``, at any depth (``lower_bound_by_finite_subinvariant``
  cannot tell conditioned-away mass from mass that has not terminated, and the normalising constant of a function with
  ``observe`` may depend on its arguments).

Probabilities and the arguments of calls must be constants where the calculus reaches them with mass; that is a
matter of the semantics, not of the fragment, and is checked there.

.. doctest::

    >>> from prodigy.language.parser import parse_program
    >>> program = parse_program("x: nat;\\nx = 1;\\nx = x ** 2;")
    >>> found = outside(TEMPLATE_CALCULUS, program.instructions)
    >>> found.reason, found.span.line
    ('unsupported binary operator in x ** 2', 3)
    >>> outside(LOOP_FREE_BODY, program.instructions[:1]) is None
    True
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import FrozenSet, Iterator, List, Optional, Sequence, Type, Union

from .ast import (AbortInstr, AsgnInstr, Binop, BinopExpr, BoolLitExpr, ChoiceInstr, Expr, FunctionCallExpr, IfInstr,
                  Instr, InstrClass, NatLitExpr, ObserveInstr, RealLitExpr, SkipInstr, Unop, UnopExpr, VarExpr,
                  WhileInstr)
from .positions import SourceSpan, span_of

__all__ = ["ARITHMETIC_OPERATORS", "COMPARISON_OPERATORS", "Calls", "DISTRIBUTIONS", "Fragment", "LOGIC_OPERATORS",
           "LOOP_FREE_BODY", "Outside", "Stmt", "TEMPLATE_CALCULUS", "UnsupportedProgram", "WITHOUT_OBSERVE", "check",
           "check_expression", "nested", "outside", "outside_expression"]

Stmt = Union[Instr, Sequence[Instr]]
"""A program part: one instruction or a sequence of them."""


class UnsupportedProgram(Exception):
    """A program part is outside a fragment; the message names the first construct outside it."""


COMPARISON_OPERATORS: FrozenSet[Binop] = frozenset({Binop.LT, Binop.LEQ, Binop.EQ, Binop.GT, Binop.GEQ})
ARITHMETIC_OPERATORS: FrozenSet[Binop] = frozenset({Binop.PLUS, Binop.MINUS, Binop.TIMES, Binop.DIVIDE, Binop.MODULO})
LOGIC_OPERATORS: FrozenSet[Binop] = frozenset({Binop.AND, Binop.OR})
DISTRIBUTIONS = {"geometric": 1, "unif": 2, "unif_d": 2, "bernoulli": 1, "binomial": 2}
"""The sampling calls of :data:`TEMPLATE_CALCULUS` and their number of arguments."""

_LOOP_FREE: FrozenSet[Type[InstrClass]] = frozenset({SkipInstr, AbortInstr, ObserveInstr, ChoiceInstr, IfInstr,
                                                     AsgnInstr})


class Calls(enum.Enum):
    """Where a fragment accepts calls."""
    SAMPLES = "samples"
    """Only a call of :data:`DISTRIBUTIONS`, as the whole right-hand side of an assignment."""
    ANYWHERE = "anywhere"
    """Any call, anywhere in an expression (its arguments are expressions of the fragment)."""


@dataclass(frozen=True)
class Fragment:
    """A fragment of the language, by the constructs it accepts."""

    name: str
    instructions: Optional[FrozenSet[Type[InstrClass]]]
    """The instruction classes it accepts besides ``while``; ``None``: every instruction."""
    loops: bool
    """Whether it accepts ``while`` (at any depth)."""
    observe: bool
    """Whether it accepts ``observe``."""
    expressions: bool
    """Whether its expressions are restricted to literals, variables, ``not`` and the operators above; otherwise
    every expression is accepted."""
    calls: Calls = Calls.SAMPLES


TEMPLATE_CALCULUS = Fragment("the exact template calculus", _LOOP_FREE, loops=False, observe=True, expressions=True)
LOOP_FREE_BODY = Fragment("a loop-free body", _LOOP_FREE, loops=False, observe=True, expressions=True,
                          calls=Calls.ANYWHERE)
WITHOUT_OBSERVE = Fragment("programs without observe", None, loops=True, observe=False, expressions=False,
                           calls=Calls.ANYWHERE)


@dataclass(frozen=True)
class Outside:
    """The first construct of a program part outside a fragment."""

    reason: str
    """What is outside, naming the construct (e.g. ``unsupported binary operator in x ** 2``)."""
    node: Union[Instr, Expr]
    """The construct."""
    instruction: Optional[Instr]
    """The innermost instruction that contains it (the construct itself if it is one); ``None`` for an expression
    checked on its own."""

    @property
    def span(self) -> Optional[SourceSpan]:
        """Where the instruction stands in the source text, if the parser recorded it."""
        return None if self.instruction is None else span_of(self.instruction)


def nested(instr: Instr) -> Iterator[List[Instr]]:
    """The instruction sequences nested in ``instr`` (the branches of a choice or a conditional, the body of a loop
    or a query block), in the order of its attributes; the same children as
    :func:`~prodigy.language.ast.walk.walk_instrs`."""
    for value in instr.__dict__.values():
        if isinstance(value, InstrClass):
            yield [value.cast()]
        elif isinstance(value, list):
            children = [item.cast() for item in value if isinstance(item, InstrClass)]
            if children:
                yield children


def outside(fragment: Fragment, stmt: Stmt) -> Optional[Outside]:
    """The first construct of ``stmt`` outside ``fragment`` (instructions in program order, an instruction before
    its expressions and those before its nested instructions), or ``None`` if ``stmt`` is in it."""
    if isinstance(stmt, Sequence):
        for instr in stmt:
            found = outside(fragment, instr)
            if found is not None:
                return found
        return None
    return _outside_instruction(fragment, stmt)


def check(fragment: Fragment, stmt: Stmt) -> None:
    """Raise :class:`UnsupportedProgram` naming the first construct of ``stmt`` outside ``fragment``."""
    found = outside(fragment, stmt)
    if found is not None:
        raise UnsupportedProgram(found.reason)


def outside_expression(fragment: Fragment, expr: Expr) -> Optional[Outside]:
    """The first construct of the expression ``expr`` (e.g. a guard or a query) outside ``fragment``; calls only
    with :attr:`Calls.ANYWHERE`."""
    return _outside_expr(fragment, expr, None, fragment.calls == Calls.ANYWHERE)


def check_expression(fragment: Fragment, expr: Expr) -> None:
    """Raise :class:`UnsupportedProgram` naming the first construct of ``expr`` outside ``fragment``."""
    found = outside_expression(fragment, expr)
    if found is not None:
        raise UnsupportedProgram(found.reason)


def _outside_instruction(fragment: Fragment, instr: Instr) -> Optional[Outside]:
    # pylint: disable=too-many-return-statements  # one case per construct of the fragments
    if isinstance(instr, WhileInstr):
        if not fragment.loops:
            return Outside("nested loops are not supported by the exact template calculus", instr, instr)
    elif isinstance(instr, ObserveInstr) and not fragment.observe:
        return Outside(f"unsupported instruction {instr} ({type(instr).__name__})", instr, instr)
    elif fragment.instructions is not None and not isinstance(instr, tuple(fragment.instructions)):
        return Outside(f"unsupported instruction {instr} ({type(instr).__name__})", instr, instr)
    if fragment.expressions:
        found = _instruction_expressions(fragment, instr)
        if found is not None:
            return found
    for body in nested(instr):
        found = outside(fragment, body)
        if found is not None:
            return found
    return None


def _instruction_expressions(fragment: Fragment, instr: Instr) -> Optional[Outside]:
    anywhere = fragment.calls == Calls.ANYWHERE
    if isinstance(instr, (ObserveInstr, IfInstr)):
        return _outside_expr(fragment, instr.cond, instr, anywhere)
    if isinstance(instr, ChoiceInstr):
        return _outside_expr(fragment, instr.prob, instr, anywhere)
    if isinstance(instr, AsgnInstr):
        if anywhere or not isinstance(instr.rhs, FunctionCallExpr):
            return _outside_expr(fragment, instr.rhs, instr, anywhere)
        return _outside_sample(fragment, instr.rhs, instr)
    return None


def _outside_sample(fragment: Fragment, expr: FunctionCallExpr, instr: Instr) -> Optional[Outside]:
    name, args = str(expr.function), list(expr.params[0])
    if name not in DISTRIBUTIONS or len(args) != DISTRIBUTIONS[name] or expr.params[1]:
        return Outside(f"unsupported distribution {expr}", expr, instr)
    for arg in args:
        found = _outside_expr(fragment, arg, instr, False)
        if found is not None:
            return found
    return None


def _outside_expr(fragment: Fragment, expr: Expr, instr: Optional[Instr], calls: bool) -> Optional[Outside]:
    # pylint: disable=too-many-return-statements  # one case per kind of expression
    if not fragment.expressions or isinstance(expr, (NatLitExpr, BoolLitExpr, VarExpr)):
        return None
    if calls and isinstance(expr, FunctionCallExpr):
        for arg in expr.params[0]:
            found = _outside_expr(fragment, arg, instr, True)
            if found is not None:
                return found
        return None
    if isinstance(expr, RealLitExpr):
        return Outside(f"unsupported literal {expr}", expr, instr) if expr.is_infinite() else None
    if isinstance(expr, UnopExpr):
        if expr.operator != Unop.NEG:
            return Outside(f"unsupported unary operator in {expr}", expr, instr)
        return _outside_expr(fragment, expr.expr, instr, calls)
    if isinstance(expr, BinopExpr):
        if expr.operator not in COMPARISON_OPERATORS | ARITHMETIC_OPERATORS | LOGIC_OPERATORS:
            return Outside(f"unsupported binary operator in {expr}", expr, instr)
        return _outside_expr(fragment, expr.lhs, instr, calls) or _outside_expr(fragment, expr.rhs, instr, calls)
    return Outside(f"unsupported expression {expr} ({type(expr).__name__})", expr, instr)
