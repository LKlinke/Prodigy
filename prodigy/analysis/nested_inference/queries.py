"""
``Pr[d …]`` and ``Ex[d]``: the numbers of a ``dist`` value, computed from its generating function and substituted into
the instruction that uses them.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Set, Tuple, Union

import sympy

from prodigy.analysis.exceptions import UnsupportedFeatureError
from prodigy.analysis.context import Frame, ProgramState, Semantics
from prodigy.distribution.measure import Measure, function_of
from prodigy.language import (Binop, BinopExpr, BoolLitExpr, Expr, ExprClass, Instr, NatLitExpr, RealLitExpr, Unop,
                              UnopExpr, VarExpr, WhileInstr)
from prodigy.language.ast.expressions import ExpectationExpr, ProbabilityExpr
from prodigy.language.ast.walk import Walk, mut_expr_children, walk_expr
from prodigy.language.normal_form import UndefinedValue, constant_value, normal_form, subexpressions
from prodigy.language.numeric import compare, is_infinity
from prodigy.language.util.ref import Mut
from prodigy.distribution.gf.coefficient_stream import sympy_form
from prodigy.distribution.engine_text import engine_text
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import NotRepresentable, Result
from prodigy.analysis.nested_inference.sites import (ClosedDist, DistSite, VALUE_VARIABLE, _spell, _sum,
                                                     _unassigned, dist_variables, split_by_values)
from prodigy.analysis.nested_inference.functions import _constant_argument, _is_zero, closed_form

def _dist_queries(instr: Instr) -> List[Union[ProbabilityExpr, ExpectationExpr]]:
    """The ``Pr[d …]`` and ``Ex[d]`` in the instruction's own expressions (not in its blocks)."""
    found: List[Union[ProbabilityExpr, ExpectationExpr]] = []
    for value in instr.__dict__.values():
        if isinstance(value, ExprClass):
            for ref in walk_expr(Walk.DOWN, Mut.alloc(value.cast())):
                if isinstance(ref.val, (ProbabilityExpr, ExpectationExpr)):
                    found.append(ref.val)
    return found


def has_dist_queries(instr: Instr) -> bool:
    """Whether ``instr`` has a ``Pr[d …]`` or ``Ex[d]`` to resolve (:func:`resolve_queries`)."""
    return bool(_dist_queries(instr))


def _queried_variable(node: Union[ProbabilityExpr, ExpectationExpr], dist_vars: Set[str]) -> str:
    """The ``dist`` variable of ``Pr[d …]`` or ``Ex[d]`` (the type checker ensures the form)."""
    if isinstance(node, ExpectationExpr):
        assert isinstance(node.expr, VarExpr)
        return node.expr.var
    cond = node.cond
    assert isinstance(cond, BinopExpr)
    if isinstance(cond.lhs, VarExpr) and cond.lhs.var in dist_vars:
        return cond.lhs.var
    assert isinstance(cond.rhs, VarExpr)
    return cond.rhs.var


def _constant_argument_or_none(expr: Expr) -> Optional[int]:
    try:
        return _constant_argument(expr)
    except UnsupportedFeatureError:
        return None


def query_value(frame: Frame, node: Union[ProbabilityExpr, ExpectationExpr], var: str, site: DistSite) -> Result:
    """The value of ``Pr[d …]`` or ``Ex[d]`` for the closed value ``site`` of ``d``: a number or ``∞``."""
    closed = closed_form(frame, site)
    key = repr(node)  # the structure of the query, not its spelling
    if key in closed.values:
        return closed.values[key]
    value_var = VarExpr(VALUE_VARIABLE)
    try:
        try:
            value = _engine_value(node, var, closed, value_var)
        except (ValueError, ZeroDivisionError, ArithmeticError):
            if not isinstance(node, ExpectationExpr):
                raise
            value = _expectation_by_limit(closed)
    except UnsupportedFeatureError:
        raise
    except Exception as exc:  # pylint: disable=broad-except
        raise UnsupportedFeatureError(
            f"{_spell(node)} for {site.describe()} could not be computed exactly: {exc}") from exc
    _require_number(node, value)
    closed.values[key] = value
    return value


def _expectation_by_limit(closed: ClosedDist) -> Result:
    """``Ex[d]`` as the limit of G'(z) at 1 from below; e.g. GiNaC cannot take it if ``Ex[d] = ∞``, SymPy can."""
    function = sympy_form(function_of(closed.distribution, "an expected value as a limit"))
    if function is None:
        raise ValueError("the generating function cannot be read")
    points = [symbol for symbol in function.free_symbols if str(symbol) == VALUE_VARIABLE]
    if len(points) != 1 or len(function.free_symbols) != 1:
        raise ValueError("the generating function has parameters")
    limit = sympy.limit(sympy.diff(function, points[0]), points[0], 1, "-")
    if limit == sympy.oo:
        return RealLitExpr.infinity()
    return function_of(closed.distribution, "an expected value as a limit").read_result(engine_text(limit))


def _engine_value(node: Union[ProbabilityExpr, ExpectationExpr], var: str, closed: ClosedDist,
                  value_var: VarExpr) -> Result:
    if isinstance(node, ExpectationExpr):
        return closed.distribution.integral(value_var)
    cond = node.cond
    assert isinstance(cond, BinopExpr)
    dist_left = isinstance(cond.lhs, VarExpr) and cond.lhs.var == var
    other = cond.rhs if dist_left else cond.lhs
    number = _constant_argument_or_none(other)
    if number is None:
        raise UnsupportedFeatureError(
            f"{_spell(node)}: comparing a dist value with a number that depends on the program state "
            "is not implemented.")
    rewritten = BinopExpr(cond.operator, value_var, NatLitExpr(number)) if dist_left \
        else BinopExpr(cond.operator, NatLitExpr(number), value_var)
    return closed.distribution.mass_of(rewritten)


def _require_number(node: Expr, value: Result) -> None:
    """``Pr`` and ``Ex`` inside a program must be numbers (or ``∞``)."""
    if isinstance(value, NotRepresentable):
        raise UnsupportedFeatureError(f"{_spell(node)} is {value}; using it inside a program is not implemented.")
    if any(isinstance(part, VarExpr) for part in subexpressions(value)):
        raise UnsupportedFeatureError(
            f"{_spell(node)} = {print_result(value).text} is not a number; Pr and Ex that depend on parameters are "
            "not implemented inside a program.")


Value = Union[Result, bool]
"""The value of a subexpression without variables: a number (an arithmetic expression) or a truth value."""

_COMPARISONS = {Binop.EQ: (0,), Binop.LT: (-1,), Binop.LEQ: (-1, 0), Binop.GT: (1,), Binop.GEQ: (0, 1)}
_ARITHMETIC = (Binop.PLUS, Binop.MINUS, Binop.TIMES, Binop.DIVIDE, Binop.POWER)


def _evaluate(expr: Expr, values: Dict[int, Result]) -> Optional[Value]:
    """``expr`` as a value if it has no variables (with the values of ``Pr``/``Ex``), else None. Comparisons are
    decided exactly (:func:`~prodigy.language.numeric.compare`); arithmetic stays an expression."""
    # pylint: disable=too-many-return-statements
    if id(expr) in values:
        return values[id(expr)]
    if isinstance(expr, (NatLitExpr, RealLitExpr)):
        return expr
    if isinstance(expr, BoolLitExpr):
        return expr.value
    if isinstance(expr, UnopExpr) and expr.operator == Unop.NEG:
        inner = _evaluate(expr.expr, values)
        return not inner if isinstance(inner, bool) else None
    if not isinstance(expr, BinopExpr):
        return None
    lhs, rhs = _evaluate(expr.lhs, values), _evaluate(expr.rhs, values)
    if lhs is None or rhs is None:
        return None
    if isinstance(lhs, bool) and isinstance(rhs, bool):
        if expr.operator == Binop.AND:
            return lhs and rhs
        if expr.operator == Binop.OR:
            return lhs or rhs
        return None
    if isinstance(lhs, (bool, NotRepresentable)) or isinstance(rhs, (bool, NotRepresentable)):
        return None
    if expr.operator in _ARITHMETIC:
        return BinopExpr(expr.operator, lhs, rhs)
    if expr.operator in _COMPARISONS:
        order = compare(_number(lhs, expr), _number(rhs, expr))
        if order is None:
            raise UnsupportedFeatureError(f"{_spell(expr)}: the comparison cannot be decided exactly.")
        return order in _COMPARISONS[expr.operator]
    return None


def _number(value: Expr, where: Expr) -> Expr:
    """The normal form of a number; an undefined one (``∞ - ∞``) is an error at ``where``."""
    try:
        return normal_form(value)
    except UndefinedValue as error:
        raise UnsupportedFeatureError(f"{_spell(where)} is undefined (nan): {error}.") from error
    except ZeroDivisionError as error:
        raise UnsupportedFeatureError(f"{_spell(where)} is undefined: a division by 0.") from error


def _literal(value: Value, where: Expr) -> Expr:
    """The literal of a value that goes back into the program: a truth value, a rational number or ``∞``."""
    if isinstance(value, bool):
        return BoolLitExpr(value)
    assert not isinstance(value, NotRepresentable)
    number = _number(value, where)
    if is_infinity(number):
        return RealLitExpr.infinity()
    rational = constant_value(number)
    if rational is None:
        raise UnsupportedFeatureError(
            f"{_spell(where)} = {print_result(number).text} is not a rational number; using it as a probability or "
            "in arithmetic of the program is not implemented (comparisons work).")
    return RealLitExpr(rational)


def _fold(expr: Expr, values: Dict[int, Result]) -> Expr:
    """Replaces the subexpressions with a resolved ``Pr``/``Ex`` by their value."""
    def contains_value(node: Expr) -> bool:
        return any(id(ref.val) in values for ref in walk_expr(Walk.DOWN, Mut.alloc(node)))

    root = Mut.alloc(expr)

    def visit(ref: Mut) -> None:
        node = ref.val
        if not contains_value(node):
            return
        value = _evaluate(node, values)
        if value is not None:
            ref.val = _literal(value, node)
            return
        for child in mut_expr_children(ref):
            visit(child)

    visit(root)
    return root.val


def resolve_queries(frame: Frame, instr: Instr, state: ProgramState[Measure],
                    untraced: Semantics) -> ProgramState[Measure]:
    """Runs ``instr`` with its ``Pr[d …]`` and ``Ex[d]`` replaced by their values, split by the
    values of the ``dist`` variables they read (:func:`has_dist_queries`). The instruction with the values
    (the shell) runs with ``untraced``: it stands for ``instr``, whose step is traced already."""
    nodes = _dist_queries(instr)
    distribution, error_prob = state
    dist_vars = dist_variables(frame.program)
    variables = sorted({_queried_variable(node, dist_vars) for node in nodes})
    results: List[Tuple[Measure, Measure]] = []
    for part, sites in split_by_values(distribution, variables, frame.program, frame.context.dist_registry):
        values: Dict[int, Result] = {}
        for node in nodes:
            var = _queried_variable(node, dist_vars)
            site = sites[var]
            if site is None:
                if _is_zero(part.mass()):
                    break
                raise _unassigned(var, _spell(node))
            if not site.closed:
                raise UnsupportedFeatureError(
                    f"{_spell(node)}: the value of {var} depends on the program state with infinite support "
                    f"({site.describe()}); Pr and Ex of such a dist are not implemented.")
            values[id(node)] = query_value(frame, node, var, site)
        else:
            shell = copy.copy(instr)
            for name, value in list(instr.__dict__.items()):
                if isinstance(value, ExprClass):
                    setattr(shell, name, _fold(_copy_keeping_ids(value.cast(), values), values))
            results.append(_run_shell(frame, shell, instr, ProgramState(part, error_prob.zero()), untraced))
    return _sum(results, distribution, error_prob)


def _copy_keeping_ids(expr: Expr, values: Dict[int, Result]) -> Expr:
    """A copy of ``expr`` whose resolved nodes keep their identity (they are replaced anyway)."""
    memo = {id(node): node for node in _nodes(expr) if id(node) in values}
    return copy.deepcopy(expr, memo)


def _nodes(expr: Expr) -> List[Expr]:
    return [ref.val for ref in walk_expr(Walk.DOWN, Mut.alloc(expr))]


def _run_shell(frame: Frame, shell: Instr, original: Instr, state: ProgramState[Measure],
               untraced: Semantics) -> ProgramState[Measure]:
    if isinstance(shell, WhileInstr) and isinstance(original, WhileInstr):
        with frame.context.loop_alias(shell, original):
            return untraced(frame, shell, state)
    return untraced(frame, shell, state)
