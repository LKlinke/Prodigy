"""
------------------------------------------
Mathematical functions and named constants
------------------------------------------

The expression language knows the functions ``exp``, ``log``, ``sqrt``, ``sin``, ``cos``, ``tan``, ``min`` and
``max`` (:class:`~prodigy.language.ast.MathFunction`) and the constant ``pi``
(:class:`~prodigy.language.ast.Constant`), decision 18 of ``docs/source/design-measure.md``. The grammar has no
words for them: ``exp(x)`` parses as a call and ``pi`` as a name, and :class:`BuiltinResolver` turns them into
:class:`~prodigy.language.ast.MathCallExpr` and :class:`~prodigy.language.ast.ConstantExpr` once the
declarations are known. **A declaration wins**, so no program that was valid before changes its meaning:

* ``pi`` is the constant only where no variable, parameter or constant ``pi`` is visible: the program's own
  declarations at the top level, a function's parameters and variables and the program's constants and
  parameters in its body (functions do not see the program's variables), and a variable declared in a block from
  its declaration to the end of that block.
* ``exp(…)`` and the others are the mathematical function unless the program declares a function of that name
  with ``def``.

.. doctest::

    >>> from prodigy.language.ppy_parser import parse_ppy
    >>> parse_ppy("x: nat; {x = 1;} [exp(-1)] {x = 0;}").instructions[0].prob.function
    MathFunction.EXP
    >>> parse_ppy("pi: nat; pi = 3;").instructions[0]
    AsgnInstr(lhs='pi', rhs=NatLitExpr(3))
    >>> parse_ppy("x: nat; if (x < pi) { x = 1; }").instructions[0].cond.rhs
    ConstantExpr(Constant.PI)
"""
from __future__ import annotations

from typing import AbstractSet, Callable, Collection, List, NoReturn, Optional, Set, Tuple, Union

from prodigy.language.ast import (ConstantExpr, Expr, FunctionCallExpr, InferExpr, Instr, InstrClass, LocalDeclInstr,
                                  MathCallExpr, PlotInstr, VarExpr)
from prodigy.language.ast.expressions import Constant, MathFunction
from prodigy.language.ast.walk import Walk, mut_expr_children, mut_instr_exprs, walk_expr
from prodigy.language.positions import copy_span, is_parenthesized, mark_parenthesized
from prodigy.language.util.ref import Mut

__all__ = ["BuiltinResolver", "MATH_FUNCTION_NAMES", "first_builtin"]

MATH_FUNCTION_NAMES = frozenset(function.spelling for function in MathFunction)
"""The names of the mathematical functions in ``.ppy``."""

Fail = Callable[[FunctionCallExpr, str], NoReturn]
"""Reports a call of a mathematical function with wrong arguments (the parser raises a syntax error there)."""


class BuiltinResolver:
    """Turns the calls of mathematical functions and the uses of ``pi`` in parsed expressions into their nodes
    (see the module documentation). ``functions`` are the names of the program's own functions, which win over the
    mathematical functions; ``fail`` reports a call with wrong arguments."""

    def __init__(self, functions: Collection[str], fail: Fail) -> None:
        self._functions = frozenset(functions)
        self._fail = fail

    def expression(self, expr: Expr, visible: Optional[AbstractSet[str]]) -> Expr:
        """``expr`` with its mathematical functions and constants resolved, where ``visible`` are the names
        declared at its place; ``None`` resolves only the functions and leaves every name a name (an expression
        parsed without its program)."""
        ref: Mut[Expr] = Mut.alloc(expr)
        self._resolve(ref, visible)
        return ref.val

    def instructions(self, instructions: List[Instr], visible: AbstractSet[str]) -> None:
        """Resolves the expressions of ``instructions`` in place; ``visible`` are the names declared before them,
        and a declaration in the block adds its name for the rest of the block (nested blocks included)."""
        names: Set[str] = set(visible)
        for instr in instructions:
            if not isinstance(instr, PlotInstr):  # its operands are the names of variables
                for ref in mut_instr_exprs(instr):
                    self._resolve(ref, names)
            if isinstance(instr, LocalDeclInstr):
                names.add(instr.decl.var)
            for value in instr.__dict__.values():
                if isinstance(value, list) and any(isinstance(item, InstrClass) for item in value):
                    self.instructions(value, names)

    def _resolve(self, ref: Mut[Expr], visible: Optional[AbstractSet[str]]) -> None:
        # Post-order traversal without recursion: expressions can be thousands of nested
        # binary operations deep (long sums and products, #598).
        stack: List[Tuple[Mut[Expr], bool]] = [(ref, False)]
        while stack:
            current, expanded = stack.pop()
            node = current.val
            if not expanded:
                stack.append((current, True))
                if isinstance(node, InferExpr):
                    # infer(f, …) names a function of the program; only its arguments are expressions
                    children = list(mut_expr_children(Mut.alloc(node.function.cast())))
                else:
                    children = list(mut_expr_children(current))
                stack.extend((child, False) for child in reversed(children))
                continue
            node = current.val
            if isinstance(node, VarExpr) and visible is not None and node.var not in visible:
                constant = Constant.named(node.var)
                if constant is not None:
                    current.val = _replacing(node, ConstantExpr(constant))
            elif isinstance(node, FunctionCallExpr) and node.function not in self._functions:
                function = MathFunction.named(node.function)
                if function is not None:
                    current.val = _replacing(node, MathCallExpr(function, self._arguments(node, function)))

    def _arguments(self, call: FunctionCallExpr, function: MathFunction) -> List[Expr]:
        positional, named = call.params
        if named:
            self._fail(call, f"'{function.spelling}' takes no named arguments.")
        if function.is_extremum and len(positional) < 2:
            self._fail(call, f"'{function.spelling}' takes two or more arguments, got {len(positional)}.")
        if not function.is_extremum and len(positional) != 1:
            self._fail(call, f"'{function.spelling}' takes one argument, got {len(positional)}.")
        return list(positional)


def _replacing(old: Expr, new: Expr) -> Expr:
    """``new`` in the place of ``old``, with its span and its parentheses mark."""
    copy_span(old, new)
    if is_parenthesized(old):
        mark_parenthesized(new)
    return new


def first_builtin(expr: Expr) -> Optional[Union[MathCallExpr, ConstantExpr]]:
    """The first call of a mathematical function or named constant in ``expr`` (top-down), or ``None``."""
    for ref in walk_expr(Walk.DOWN, Mut.alloc(expr)):
        if isinstance(ref.val, (MathCallExpr, ConstantExpr)):
            return ref.val
    return None
