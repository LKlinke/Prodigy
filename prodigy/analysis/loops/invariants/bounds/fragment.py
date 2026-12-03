"""
The semantics of the fragment that the exact template calculus
(:mod:`prodigy.analysis.loops.invariants.bounds.egcalc`) and the explicit-state semantics
(:mod:`prodigy.analysis.loops.invariants.bounds.explicit`) cover, and helpers on its AST.

The fragment itself is :data:`prodigy.language.fragments.TEMPLATE_CALCULUS`; ``check(TEMPLATE_CALCULUS, part)`` raises
:class:`~prodigy.language.fragments.UnsupportedProgram` naming the first construct outside it.

Probabilities and the arguments of the calls must evaluate to constants (:func:`eval_number`) when the calculus
reaches them with mass; that is checked there, not by the fragment, so that a part that no mass reaches (e.g. the body
of a loop that is never entered) may use parameters.

After the check, the calculus and the explicit semantics dispatch on the node classes of the fragment only. The
shape restrictions of the calculus (affine guards, rates, periods) are checked there and raise
:class:`~prodigy.language.fragments.UnsupportedProgram` with the construct as well.

``abort`` is interpreted as divergence, i.e. its forward semantics maps every measure to the zero measure (the run
never terminates), which is the semantics of ``diverge`` in the paper.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Dict, List, Mapping, Tuple, Union

from prodigy.language import (Binop, BinopExpr, BoolLitExpr, ChoiceInstr, Expr, FunctionCallExpr, IfInstr, Instr,
                              NatLitExpr, Program, RealLitExpr, Unop, UnopExpr, VarExpr, WhileInstr)
from prodigy.language.fragments import ARITHMETIC_OPERATORS, COMPARISON_OPERATORS, UnsupportedProgram

__all__ = ["COMPARISONS", "Scalar", "branches", "call_arguments", "eval_expr", "eval_number", "literal", "negation",
           "split_program"]

Scalar = Union[int, bool, Fraction]
"""A value of the explicit-state semantics: a natural number, a truth value or an exact probability."""


COMPARISONS: Dict[Binop, Callable[[Scalar, Scalar], bool]] = {
    Binop.LT: lambda a, b: a < b, Binop.LEQ: lambda a, b: a <= b, Binop.EQ: lambda a, b: a == b,
    Binop.GT: lambda a, b: a > b, Binop.GEQ: lambda a, b: a >= b,
}
"""The meaning of the comparisons of the fragment (:data:`~prodigy.language.fragments.COMPARISON_OPERATORS`)."""
assert set(COMPARISONS) == COMPARISON_OPERATORS


# ------------------------------------------------------------------------------------------- the AST of the fragment
def branches(instr: Instr) -> Tuple[List[Instr], ...]:
    """The instruction sequences nested in ``instr`` (both branches of a choice or conditional, a loop body)."""
    if isinstance(instr, ChoiceInstr):
        return instr.lhs, instr.rhs
    if isinstance(instr, IfInstr):
        return instr.true, instr.false
    if isinstance(instr, WhileInstr):
        return (instr.body,)
    return ()


def call_arguments(expr: FunctionCallExpr) -> List[Expr]:
    """The positional arguments of a call."""
    return list(expr.params[0])


def negation(expr: Expr) -> Expr:
    """The guard ``not expr``."""
    return UnopExpr(Unop.NEG, expr)


def split_program(program: Program) -> Tuple[List[Instr], WhileInstr, List[Instr]]:
    """Split a program into the loop-free prefix, the (single, top-level) loop, and the instructions after it."""
    loops = [i for i, ins in enumerate(program.instructions) if isinstance(ins, WhileInstr)]
    if len(loops) != 1:
        raise UnsupportedProgram(f"expected exactly one top-level loop, found {len(loops)}")
    k = loops[0]
    loop = program.instructions[k]
    assert isinstance(loop, WhileInstr)
    return list(program.instructions[:k]), loop, list(program.instructions[k + 1:])


# ------------------------------------------------------------------------------------------- evaluation
def literal(expr: Expr) -> Fraction:
    """The value of a natural or finite rational literal."""
    if isinstance(expr, NatLitExpr):
        return Fraction(int(expr.value))
    if isinstance(expr, RealLitExpr) and not expr.is_infinite():
        return expr.to_fraction()
    raise UnsupportedProgram(f"not a constant: {expr}")


_RATIONAL = {Binop.PLUS: lambda a, b: a + b, Binop.MINUS: lambda a, b: a - b, Binop.TIMES: lambda a, b: a * b,
             Binop.DIVIDE: lambda a, b: a / b}


def eval_number(expr: Expr) -> Fraction:
    """Evaluate a closed arithmetic expression (e.g. a probability such as ``1/3`` or ``1 - 1/3``) to a fraction,
    with rational ``-`` and ``/``."""
    if isinstance(expr, BinopExpr) and expr.operator in _RATIONAL:
        return _RATIONAL[expr.operator](eval_number(expr.lhs), eval_number(expr.rhs))
    return literal(expr)


def _arithmetic(operator: Binop, a: Scalar, b: Scalar) -> Scalar:
    if operator == Binop.PLUS:
        return a + b
    if operator == Binop.MINUS:
        return max(a - b, 0)          # truncated subtraction on the naturals
    if operator == Binop.TIMES:
        return a * b
    if operator == Binop.DIVIDE:
        return Fraction(a) / b
    return a % b


def _eval_binop(expr: BinopExpr, state: Mapping[str, int]) -> Scalar:
    if expr.operator == Binop.AND:
        return eval_expr(expr.lhs, state) and eval_expr(expr.rhs, state)
    if expr.operator == Binop.OR:
        return eval_expr(expr.lhs, state) or eval_expr(expr.rhs, state)
    a, b = eval_expr(expr.lhs, state), eval_expr(expr.rhs, state)
    if expr.operator in COMPARISONS:
        return COMPARISONS[expr.operator](a, b)
    if expr.operator in ARITHMETIC_OPERATORS:
        return _arithmetic(expr.operator, a, b)
    raise UnsupportedProgram(f"cannot evaluate {expr}")


def eval_expr(expr: Expr, state: Mapping[str, int]) -> Scalar:
    """Evaluate an expression of the fragment in a concrete state (used by the explicit-state reference
    semantics)."""
    if isinstance(expr, VarExpr):
        return state[str(expr.var)]
    if isinstance(expr, BoolLitExpr):
        return bool(expr.value)
    if isinstance(expr, UnopExpr) and expr.operator == Unop.NEG:
        return not eval_expr(expr.expr, state)
    if isinstance(expr, BinopExpr):
        return _eval_binop(expr, state)
    return literal(expr)
