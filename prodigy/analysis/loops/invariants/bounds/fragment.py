"""
The fragment of the language that the exact template calculus
(:mod:`prodigy.analysis.loops.invariants.bounds.egcalc`) and the explicit-state semantics
(:mod:`prodigy.analysis.loops.invariants.bounds.explicit`) cover, on the language AST itself.

:func:`check_fragment` walks a loop-free program part once and raises :class:`UnsupportedProgram` naming the first
construct outside the fragment:

- instructions: ``skip``, ``abort``, ``observe``, probabilistic choice, ``if``, assignment; no nested loop;
- expressions: natural and finite rational literals, ``true``/``false``, variables, ``not``, ``+ - * / %``,
  ``and``/``or`` and the comparisons ``< <= = > >=``;
- the calls ``geometric``, ``unif``/``unif_d``, ``bernoulli`` and ``binomial``, as the whole right-hand side of an
  assignment.

Probabilities and the arguments of the calls must evaluate to constants (:func:`eval_number`) when the calculus
reaches them with mass; that is checked there, not here, so that a part that no mass reaches (e.g. the body of a loop
that is never entered) may use parameters.

After the check, the calculus and the explicit semantics dispatch on the node classes of the fragment only. The
shape restrictions of the calculus (affine guards, rates, periods) are checked there and raise
:class:`UnsupportedProgram` with the construct as well.

``abort`` is interpreted as divergence, i.e. its forward semantics maps every measure to the zero measure (the run
never terminates), which is the semantics of ``diverge`` in the paper.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Dict, List, Mapping, Sequence, Tuple, Type, Union

from prodigy.language import (AbortInstr, AsgnInstr, Binop, BinopExpr, BoolLitExpr, ChoiceInstr, Expr,
                              FunctionCallExpr, IfInstr, Instr, NatLitExpr, ObserveInstr, Program, RealLitExpr,
                              SkipInstr, Unop, UnopExpr, VarExpr, WhileInstr)

Stmt = Union[Instr, Sequence[Instr]]
"""A loop-free program part: one instruction or a sequence of them."""

Scalar = Union[int, bool, Fraction]
"""A value of the explicit-state semantics: a natural number, a truth value or an exact probability."""


class UnsupportedProgram(Exception):
    """The program (or loop) is outside the fragment supported by the exact template calculus."""


COMPARISONS: Dict[Binop, Callable[[Scalar, Scalar], bool]] = {
    Binop.LT: lambda a, b: a < b, Binop.LEQ: lambda a, b: a <= b, Binop.EQ: lambda a, b: a == b,
    Binop.GT: lambda a, b: a > b, Binop.GEQ: lambda a, b: a >= b,
}
"""The comparisons of the fragment and their meaning."""

_ARITHMETIC = {Binop.PLUS, Binop.MINUS, Binop.TIMES, Binop.DIVIDE, Binop.MODULO}
_LOGIC = {Binop.AND, Binop.OR}
DISTRIBUTIONS = {"geometric": 1, "unif": 2, "unif_d": 2, "bernoulli": 1, "binomial": 2}
"""The sampling calls of the fragment and their number of arguments."""


# ------------------------------------------------------------------------------------------- the check
def check_expr(expr: Expr, *, calls: bool = False) -> None:
    """Raise :class:`UnsupportedProgram` if ``expr`` is not an expression of the fragment. Calls are not, unless
    ``calls`` (see :func:`check_fragment`)."""
    if isinstance(expr, (NatLitExpr, BoolLitExpr, VarExpr)):
        return
    if calls and isinstance(expr, FunctionCallExpr):
        for arg in call_arguments(expr):
            check_expr(arg, calls=True)
        return
    if isinstance(expr, RealLitExpr):
        if expr.is_infinite():
            raise UnsupportedProgram(f"unsupported literal {expr}")
        return
    if isinstance(expr, UnopExpr):
        if expr.operator != Unop.NEG:
            raise UnsupportedProgram(f"unsupported unary operator in {expr}")
        check_expr(expr.expr, calls=calls)
        return
    if isinstance(expr, BinopExpr):
        if expr.operator not in COMPARISONS and expr.operator not in _ARITHMETIC and expr.operator not in _LOGIC:
            raise UnsupportedProgram(f"unsupported binary operator in {expr}")
        check_expr(expr.lhs, calls=calls)
        check_expr(expr.rhs, calls=calls)
        return
    raise UnsupportedProgram(f"unsupported expression {expr} ({type(expr).__name__})")


def check_sample(expr: FunctionCallExpr) -> None:
    """Raise :class:`UnsupportedProgram` unless ``expr`` samples from a distribution of the fragment."""
    name, args = str(expr.function), call_arguments(expr)
    if name not in DISTRIBUTIONS or len(args) != DISTRIBUTIONS[name] or expr.params[1]:
        raise UnsupportedProgram(f"unsupported distribution {expr}")
    for arg in args:
        check_expr(arg)


def check_fragment(stmt: Stmt, *, structure_only: bool = False) -> None:
    """Raise :class:`UnsupportedProgram` naming the first construct of ``stmt`` outside the fragment.

    With ``structure_only``, any call is accepted anywhere. This is the check of loop bodies that the general forward
    analysis runs (lower induction), not the calculus."""
    if not isinstance(stmt, (SkipInstr, AbortInstr, ObserveInstr, ChoiceInstr, IfInstr, AsgnInstr, WhileInstr)):
        if isinstance(stmt, Sequence):
            for instr in stmt:
                check_fragment(instr, structure_only=structure_only)
            return
        raise UnsupportedProgram(f"unsupported instruction {stmt} ({type(stmt).__name__})")
    if isinstance(stmt, WhileInstr):
        raise UnsupportedProgram("nested loops are not supported by the exact template calculus")
    if isinstance(stmt, (ObserveInstr, IfInstr)):
        check_expr(stmt.cond, calls=structure_only)
    if isinstance(stmt, ChoiceInstr):
        check_expr(stmt.prob, calls=structure_only)
    if isinstance(stmt, AsgnInstr):
        if structure_only or not isinstance(stmt.rhs, FunctionCallExpr):
            check_expr(stmt.rhs, calls=structure_only)
        else:
            check_sample(stmt.rhs)
    for branch in branches(stmt):
        check_fragment(branch, structure_only=structure_only)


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


def contains(stmt: Stmt, kind: Type[Instr]) -> bool:
    """Whether ``stmt`` contains an instruction of class ``kind`` (e.g. :class:`ObserveInstr`), also in nested
    branches and loop bodies."""
    if not isinstance(stmt, Sequence):
        return isinstance(stmt, kind) or any(contains(branch, kind) for branch in branches(stmt))
    return any(contains(instr, kind) for instr in stmt)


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
    if expr.operator in _ARITHMETIC:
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
