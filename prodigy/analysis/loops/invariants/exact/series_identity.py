"""
When does a fixed point of the occupation-time step on closed forms say something about power series (#276)?

The occupation invariant strategies check ``I = G + ⟦body⟧(⟨I⟩_guard)`` on the *closed form* of a candidate I (a
rational function), but ``upper_bound_by_superinvariant`` needs the equation for the *power series* of I: the semantics
of a program acts on measures, i.e. on the coefficients. Both agree when every step of the computation is an operation
on formal power series. They need not agree when a step evaluates the closed form at a point where the series diverges:
marginalising a variable (substituting 1) sums infinitely many coefficients, and if the radius of convergence is below 1
the closed form still has a finite value there (``1/(1 - 2x)`` at ``x = 1`` is ``-1``) while the series gives ``∞``. A
closed-form fixed point is then no fixed point of the series semantics, and the "upper bound" from it can be wrong
(``tests/analysis/test_occupation_series_identity.py`` has such a loop: Pr[x = 5] is 1/2, a spurious closed-form fixed
point gives the upper bound 0).

For a candidate I with non-negative coefficients, either of the two criteria below proves that the closed-form
equation is the equation of the power series, so that I is a pre-fixed point of the series semantics and
``upper_bound_by_superinvariant`` applies. With finite mass (the result ``exact``) the first one holds anyway.

**(A) I converges on the open unit polydisc** U = ``{|x_i| < 1}``: a statement about the generating function
alone, decided by :func:`~prodigy.distribution.gf.rules.unit_polydisc.converges_on_unit_polydisc`, whose module
has the proof.

**(B) The body is formal** (:func:`formal_loop`): the guard compares variables with natural-number literals, the
probabilities of choices do not depend on the state, and the only assignments are ``x := x + c``,
``x := x - c`` (``c`` a literal) and ``x := x + y``. For these, every step the engines take is an operation on
formal power series: Taylor coefficients at 0 for the guards, substitutions of monomials, and marginals only of
variables whose value is determined by the remaining ones up to finitely many choices (the copies the engines
make while evaluating ``x + 1``, and the old value of x afterwards). Such a marginal ``F ↦ F|_{v=1}`` is a ring
homomorphism of K[v][[w]], the power series in the other variables w with polynomial coefficients in v; from
F·Q = N it gives ``F|_{v=1}·Q(1, w) = N(1, w)``, so the closed form N(1, w)/Q(1, w) is the series ``F|_{v=1}``
(and if Q(1, w) vanishes identically the closed form is undefined, which stops the analysis). The radius of
convergence of I does not matter then: the biased random walk ``while (x > 0) {x := x - 1} [1/3] {x := x + 1}``
has the spurious invariant ``-1/2 + 3/2/(1 - 2x)``, which is a fixed point of the series semantics, and
``upper_bound_by_superinvariant`` gives a correct upper bound.

If neither criterion holds, the result is ``unknown``.
"""
from __future__ import annotations

from typing import Any, Callable, Collection, Sequence, Tuple

from prodigy.language import (AsgnInstr, Binop, BinopExpr, BoolLitExpr, ChoiceInstr, Expr, IfInstr, Instr,
                          LoopInstr, NatLitExpr, RealLitExpr, SkipInstr, Unop, UnopExpr, VarExpr, WhileInstr)

_COMPARISONS = (Binop.LT, Binop.LEQ, Binop.GT, Binop.GEQ, Binop.EQ)


def _constant(expr: Expr, variables: Collection[str]) -> bool:
    """``expr`` contains no program variable (parameters are constants)."""
    if isinstance(expr, VarExpr):
        return expr.var not in variables
    if isinstance(expr, BinopExpr):
        return _constant(expr.lhs, variables) and _constant(expr.rhs, variables)
    if isinstance(expr, UnopExpr):
        return _constant(expr.expr, variables)
    return isinstance(expr, (NatLitExpr, BoolLitExpr, RealLitExpr))


def _formal_binop_guard(cond: BinopExpr, variables: Collection[str]) -> bool:
    if cond.operator in (Binop.AND, Binop.OR):
        return _formal_guard(cond.lhs, variables) and _formal_guard(cond.rhs, variables)
    return cond.operator in _COMPARISONS and any(
        isinstance(a, VarExpr) and a.var in variables and isinstance(b, NatLitExpr)
        for a, b in ((cond.lhs, cond.rhs), (cond.rhs, cond.lhs)))


_GUARD_RULES: Tuple[Tuple[type, Callable[[Any, Collection[str]], bool]], ...] = (
    (BoolLitExpr, lambda cond, variables: True),
    (VarExpr, lambda cond, variables: cond.var in variables),
    (UnopExpr, lambda cond, variables: cond.operator == Unop.NEG and _formal_guard(cond.expr, variables)),
    (BinopExpr, _formal_binop_guard),
)
"""The guards of the formal loop bodies, by node class: truth values, Boolean variables, negations, conjunctions,
disjunctions and comparisons of a variable with a natural literal."""


def _formal_guard(cond: Expr, variables: Collection[str]) -> bool:
    return next((rule(cond, variables) for kind, rule in _GUARD_RULES if isinstance(cond, kind)), False)


def _formal_assignment(instr: AsgnInstr, variables: Collection[str]) -> bool:
    target = str(instr.lhs)
    rhs = instr.rhs

    def is_target(expr: Expr) -> bool:
        return isinstance(expr, VarExpr) and expr.var == target

    if is_target(rhs):
        return True
    if not isinstance(rhs, BinopExpr):
        return False
    if rhs.operator == Binop.PLUS:
        return any(is_target(a) and (isinstance(b, NatLitExpr) or (isinstance(b, VarExpr) and b.var in variables))
                   for a, b in ((rhs.lhs, rhs.rhs), (rhs.rhs, rhs.lhs)))
    if rhs.operator == Binop.MINUS:
        return is_target(rhs.lhs) and isinstance(rhs.rhs, NatLitExpr)
    return False


def _formal_instructions(instructions: Sequence[Instr], variables: Collection[str]) -> bool:
    for instr in instructions:
        if isinstance(instr, SkipInstr):
            continue
        if isinstance(instr, AsgnInstr):
            if not _formal_assignment(instr, variables):
                return False
        elif isinstance(instr, ChoiceInstr):
            if not (_constant(instr.prob, variables) and _formal_instructions(instr.lhs, variables)
                    and _formal_instructions(instr.rhs, variables)):
                return False
        elif isinstance(instr, IfInstr):
            if not (_formal_guard(instr.cond, variables) and _formal_instructions(instr.true, variables)
                    and _formal_instructions(instr.false, variables)):
                return False
        elif isinstance(instr, LoopInstr):
            if not _formal_instructions(instr.body, variables):
                return False
        else:
            return False
    return True


def formal_loop(loop: WhileInstr, variables: Collection[str]) -> bool:
    """Whether the guard and the body of ``loop`` only use operations that act on formal power series,
    criterion (B) of this module. ``variables`` are the program variables; other names are parameters."""
    names = {str(v) for v in variables}
    return _formal_guard(loop.cond, names) and _formal_instructions(loop.body, names)
