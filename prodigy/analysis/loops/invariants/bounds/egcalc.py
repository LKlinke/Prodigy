# pylint: disable=invalid-name
# Names follow the mathematics (H, Phi, A, b, ...); scipy and FLINT are imported where they are needed.
r"""
Exact generating-function calculus over a fixed product denominator.

A (generalised) generating function is represented as ``P / D`` where ``D`` is a fixed product denominator::

    D = (1 - r_1 X_1^{p_1}) * ... * (1 - r_k X_k^{p_k})       (r_i >= 0 rational, p_i >= 1; r_i = 0: no factor)

and ``P`` is a polynomial with rational coefficients, stored as a dict mapping exponent tuples to
:class:`fractions.Fraction`.  The coefficients of ``P / D`` are *eventually geometric*: along variable ``i`` they
satisfy ``c_{n + p_i e_i} = r_i c_n`` as soon as ``n_i`` exceeds the degree of ``P`` in ``X_i``.

All loop-free statements of the supported fragment map numerators over ``D`` to numerators over the same
``D``: guards and observations comparing a single variable with a constant (or testing it modulo ``m`` with
``m | p_i``), increments and decrements (monus) by constants, constant assignments, sampling from ``unif``,
``bernoulli`` and ``binomial`` (and from ``geometric(q)`` if ``r_i = 1 - q`` and ``p_i = 1``), probabilistic choice,
conditionals, ``observe`` (which removes the violating mass) and ``abort`` (divergence).

The representation, the polynomial arithmetic and the series operations (coefficients, the exact finite positivity
check, masses and moments) are in :mod:`prodigy.distribution.product_form`; this module adds the statements.
"""
from __future__ import annotations

import functools
import math
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from prodigy.analysis.loops.invariants.bounds.fragment import (COMPARISONS, Stmt, UnsupportedProgram, call_arguments,
                                                               eval_number, literal)
from prodigy.distribution.pgf.rules.linear_guards import LinearForm, linear_form
from prodigy.language import (AbortInstr, AsgnInstr, Binop, BinopExpr, BoolLitExpr, ChoiceInstr, Expr,
                              FunctionCallExpr, IfInstr, Instr, NatLitExpr, ObserveInstr, RealLitExpr, SkipInstr, Unop,
                              UnopExpr, VarExpr)
from prodigy.distribution.product_form import (ZERO, Denominator, Exp, Num, ProductFormSeries, Value, degrees,
                                               monomial, padd, pmul, pscale, pshift)

__all__ = ["Denominator", "Exp", "GFCalculus", "Num", "Value", "degrees", "directed_decimal", "monomial", "padd",
           "pmul", "pscale", "pshift"]

# ------------------------------------------------------------------------------------------- linear forms
Affine = Tuple[Fraction, Optional[str], Fraction]
"""``a * var + b`` with constants ``a, b`` (``var`` is None for a constant)."""


def _form(expr: Expr, variables: Sequence[str]) -> Optional[LinearForm]:
    """The linear form of ``expr`` over ``variables`` (:func:`~prodigy.distribution.linear_guards.linear_form`).

    Subtraction is truncated at 0 (monus). It is taken as the rational difference only if the difference has
    non-negative coefficients and constant (``monus_safe``): then it is never negative on the naturals and monus never
    truncates; otherwise the form is None (a decrement ``x - k`` is handled by :func:`_decrement`)."""
    return linear_form(expr, set(variables), monus_safe=True)


def _affine(expr: Expr, variables: Sequence[str]) -> Optional[Affine]:
    """Write ``expr`` as ``a * var + b`` with constants ``a, b`` (``var`` may be None), or return None."""
    form = _form(expr, variables)
    if form is None:
        return None
    names = [name for name in form if name != ""]
    if len(names) > 1:
        return None
    constant = form.get("", ZERO)
    return (form[names[0]], names[0], constant) if names else (ZERO, None, constant)


def _sum_of_vars(expr: Expr, variables: Sequence[str]) -> Optional[Tuple[Dict[str, Fraction], Fraction]]:
    """Write ``expr`` as ``sum_j a_j * var_j + b`` with constants, or return None (see :func:`_form`)."""
    form = _form(expr, variables)
    if form is None:
        return None
    return {name: a for name, a in form.items() if name != ""}, form.get("", ZERO)


def _natural_constant(expr: Expr) -> Optional[int]:
    """The value of ``expr`` if it is a constant natural number, otherwise None."""
    form = linear_form(expr, set(), monus_safe=True)
    if form is None:
        return None
    value = form.get("", ZERO)
    return int(value) if value.denominator == 1 and value >= 0 else None


def _decrement(expr: Expr) -> Optional[Tuple[str, int]]:
    """Write ``expr`` as the decrement ``var - k`` (monus) by a natural constant ``k``, or return None. A chain
    ``(x - k1) - k2`` is ``x - (k1 + k2)``, as monus satisfies ``(a - b) - c = a - (b + c)``."""
    if not isinstance(expr, BinopExpr) or expr.operator != Binop.MINUS:
        return None
    k = _natural_constant(expr.rhs)
    if k is None:
        return None
    if isinstance(expr.lhs, VarExpr):
        return str(expr.lhs.var), k
    inner = _decrement(expr.lhs)
    return None if inner is None else (inner[0], inner[1] + k)


def _modulo_guard(lhs: Expr, rhs: Expr) -> Optional[Tuple[str, int, Fraction]]:
    """``(var, m, c)`` if ``lhs = rhs`` is the guard ``var % m = c`` with literals ``m`` and ``c``, else None."""
    if isinstance(lhs, BinopExpr) and lhs.operator == Binop.MODULO and isinstance(lhs.lhs, VarExpr) \
            and isinstance(lhs.rhs, (NatLitExpr, RealLitExpr)) and isinstance(rhs, (NatLitExpr, RealLitExpr)):
        return str(lhs.lhs.var), int(literal(lhs.rhs)), literal(rhs)
    return None


_FLIPPED = {Binop.LT: Binop.GT, Binop.LEQ: Binop.GEQ, Binop.EQ: Binop.EQ, Binop.GT: Binop.LT, Binop.GEQ: Binop.LEQ}


def _int_pred(op: Binop, c: Fraction) -> Tuple[Callable[[int], bool], int]:
    """Predicate on naturals for ``v op c`` and the threshold beyond which it is constant."""
    compare = COMPARISONS[op]
    return (lambda v: bool(compare(v, c))), max(0, math.floor(c) + 1)


def _shifted(poly: Num, i: int, shift: Callable[[Exp], int]) -> Num:
    """``poly`` with the exponent of variable ``i`` of each term increased by ``shift(exponent)``."""
    out: Num = {}
    for ex, c in poly.items():
        e2 = list(ex)
        e2[i] += shift(ex)
        out[tuple(e2)] = out.get(tuple(e2), 0) + c
    return {ex: c for ex, c in out.items() if c != 0}


def _point_mass(d: int, i: int, weights: Dict[int, Fraction]) -> Num:
    """The distribution of variable ``i`` with ``weights`` (value -> probability), the others 0."""
    out: Num = {}
    for k, w in weights.items():
        ee = [0] * d
        ee[i] = k
        out[tuple(ee)] = out.get(tuple(ee), 0) + w
    return out


def _sample_weights(name: str, args: List[Expr]) -> Dict[int, Fraction]:
    """The probabilities of a sampling call with finite support (``unif``, ``bernoulli``, ``binomial``)."""
    if name in ("unif", "unif_d"):
        lo, hi = int(eval_number(args[0])), int(eval_number(args[1]))
        return {k: Fraction(1, hi - lo + 1) for k in range(lo, hi + 1)}
    if name == "bernoulli":
        q = eval_number(args[0])
        return {0: 1 - q, 1: q}
    if name == "binomial":
        n, q = int(eval_number(args[0])), eval_number(args[1])
        return {k: Fraction(math.comb(n, k)) * q ** k * (1 - q) ** (n - k) for k in range(n + 1)}
    raise UnsupportedProgram(f"unsupported distribution {name}")


# ------------------------------------------------------------------------------------------- the calculus
class GFCalculus(ProductFormSeries):
    """Exact transformer semantics of loop-free statements on numerators over a fixed denominator (the series
    operations are those of :class:`~prodigy.distribution.product_form.ProductFormSeries`). The statements must be
    in the fragment of :func:`~prodigy.analysis.loops.invariants.bounds.fragment.check_fragment`."""

    # One closed-form restriction; the locals are the parts of its formula.
    # pylint: disable-next=too-many-locals
    def restrict_pred(self, poly: Num, i: int, pred: Callable[[int], bool], threshold: int, modulus: int) -> Num:
        """Restriction of ``P / D`` to the states whose ``i``-th component satisfies ``pred``, where ``pred(v)``
        depends only on ``v mod modulus`` for ``v >= threshold``; requires ``modulus | p_i`` if ``r_i != 0``."""
        r, p = self.den.r[i], self.den.p[i]
        if r == 0:
            return {e: c for e, c in poly.items() if pred(e[i])}
        if p % modulus != 0:
            raise UnsupportedProgram(
                f"the period {p} of variable {self.vars[i]} is not a multiple of the modulus {modulus} of a guard")
        n = degrees(poly, self.d)[i]
        bound = max(threshold + p, n + 1)
        cs = self.coeffs_along(poly, i, bound - 1)
        g = [cs[v] if pred(v) else {} for v in range(bound)]
        out: Num = {}
        for v in range(bound):
            q = g[v]
            if v - p >= 0:
                q = padd(q, pscale(g[v - p], -r))
            for e, c in q.items():
                e2 = list(e)
                e2[i] = v
                out[tuple(e2)] = out.get(tuple(e2), 0) + c
        return {e: c for e, c in out.items() if c != 0}

    def _marginal_out(self, poly: Num, i: int) -> Num:
        """Numerator over ``D`` of ``F(X_i = 1)`` (the marginal without variable ``i``)."""
        elim = self.eliminate(poly, i)
        if elim is None:
            raise UnsupportedProgram(
                f"cannot assign to {self.vars[i]}: the measure is infinite in this variable (rate {self.den.r[i]})")
        return self._over_full(elim, i)

    # ---------------------------------------------------------------- guards
    def restrict(self, poly: Num, guard: Expr) -> Num:
        """Restriction ``<P/D>_guard`` of the measure to the states satisfying ``guard``."""
        if not poly:
            return {}
        if isinstance(guard, BoolLitExpr):
            return poly if guard.value else {}
        if isinstance(guard, UnopExpr) and guard.operator == Unop.NEG:
            return padd(poly, pscale(self.restrict(poly, guard.expr), -1))
        if isinstance(guard, BinopExpr) and guard.operator == Binop.AND:
            return self.restrict(self.restrict(poly, guard.lhs), guard.rhs)
        if isinstance(guard, BinopExpr) and guard.operator == Binop.OR:
            left = self.restrict(poly, guard.lhs)
            both = self.restrict(left, guard.rhs)
            return padd(left, self.restrict(poly, guard.rhs), pscale(both, -1))
        if isinstance(guard, BinopExpr) and guard.operator in COMPARISONS:
            return self._compare(poly, guard)
        raise UnsupportedProgram(f"unsupported guard {guard}")

    def _compare(self, poly: Num, guard: BinopExpr) -> Num:
        """Restriction to a comparison: ``var % m = c``, or an affine comparison of one variable with a constant."""
        op = guard.operator
        for lhs, rhs in ((guard.lhs, guard.rhs), (guard.rhs, guard.lhs)):
            modulo = _modulo_guard(lhs, rhs)
            if modulo is not None and op == Binop.EQ:
                return self._restrict_modulo(poly, *modulo)
        left, right = _form(guard.lhs, self.vars), _form(guard.rhs, self.vars)
        if left is None or right is None:
            raise UnsupportedProgram(f"unsupported guard {guard}")
        difference = {name: left.get(name, ZERO) - right.get(name, ZERO) for name in set(left) | set(right)}
        names = [name for name, a in difference.items() if name != "" and a != 0]
        if len(names) > 1:
            raise UnsupportedProgram(f"unsupported guard {guard} (relates two variables)")
        b = -difference.get("", ZERO)                   # a * var  op  b
        if not names:
            return poly if COMPARISONS[op](0, b) else {}
        a = difference[names[0]]
        if a < 0:
            op = _FLIPPED[op]
        pred, thr = _int_pred(op, b / a)
        return self.restrict_pred(poly, self.idx[names[0]], pred, thr, 1)

    def _restrict_modulo(self, poly: Num, var: str, m: int, res: Fraction) -> Num:
        """Restriction to ``var % m = res``."""
        if res.denominator != 1:
            return {}
        residue = int(res)
        return self.restrict_pred(poly, self.idx[var], lambda v: v % m == residue, 0, m)

    # ---------------------------------------------------------------- statements
    def run(self, stmt: Stmt, poly: Num) -> Num:
        """Forward semantics of a loop-free statement on the measure ``P / D`` (unnormalised; ``observe`` removes
        the violating mass, ``abort`` diverges)."""
        if not isinstance(stmt, Sequence):
            return self._statement(stmt, poly) if poly else {}
        for instr in stmt:
            poly = self.run(instr, poly)
        return poly

    @functools.singledispatchmethod
    def _statement(self, stmt: Instr, poly: Num) -> Num:
        raise UnsupportedProgram(f"unsupported statement {stmt}")

    @_statement.register
    def _skip(self, _stmt: SkipInstr, poly: Num) -> Num:
        return poly

    @_statement.register
    def _abort(self, _stmt: AbortInstr, _poly: Num) -> Num:
        return {}

    @_statement.register
    def _observe(self, stmt: ObserveInstr, poly: Num) -> Num:
        return self.restrict(poly, stmt.cond)

    @_statement.register
    def _choice(self, stmt: ChoiceInstr, poly: Num) -> Num:
        prob = eval_number(stmt.prob)
        if not 0 <= prob <= 1:
            raise UnsupportedProgram(f"probability {prob} not in [0, 1]")
        return padd(pscale(self.run(stmt.lhs, poly), prob), pscale(self.run(stmt.rhs, poly), 1 - prob))

    @_statement.register
    def _if(self, stmt: IfInstr, poly: Num) -> Num:
        pt = self.restrict(poly, stmt.cond)
        pf = padd(poly, pscale(pt, -1))
        return padd(self.run(stmt.true, pt), self.run(stmt.false, pf))

    @_statement.register
    def _assignment(self, stmt: AsgnInstr, poly: Num) -> Num:
        return self.assign(str(stmt.lhs), stmt.rhs, poly)

    # ---------------------------------------------------------------- assignments, one method per shape (A4)
    def assign(self, var: str, e: Expr, poly: Num) -> Num:
        """``var := e`` for the assignment shapes of the calculus: sampling, decrement (monus), affine in one
        variable, and ``var`` plus a sum of other variables."""
        if var not in self.idx:
            raise UnsupportedProgram(f"unknown variable {var}")
        i = self.idx[var]
        if isinstance(e, FunctionCallExpr):
            return self._assign_sample(i, e, poly)
        dec = _decrement(e)
        if dec is not None and dec[0] == var:          # x := x - k  (monus)
            return self.decrement(poly, i, dec[1]) if dec[1] > 0 else poly
        aff = _affine(e, self.vars)
        if aff is not None:
            return self._assign_affine(i, e, aff, poly)
        sum_form = _sum_of_vars(e, self.vars)
        if sum_form is not None and sum_form[0].get(var) == 1:
            return self._assign_sum(i, e, sum_form, poly)
        raise UnsupportedProgram(f"unsupported assignment {var} := {e}")

    def _assign_affine(self, i: int, e: Expr, aff: Affine, poly: Num) -> Num:
        """``x := a * v + b``: a constant, an increment of ``x``, or a multiple of a variable without geometric
        factor."""
        var = self.vars[i]
        a, v, b = aff
        if v is None:                              # x := const
            if b.denominator != 1 or b < 0:
                raise UnsupportedProgram(f"assignment {var} := {b} is not natural-valued")
            return pshift(self._marginal_out(poly, i), i, int(b))
        if v == var and a == 1:                    # x := x + k  (k >= 0: subtractions never truncate here)
            if b.denominator != 1:
                raise UnsupportedProgram(f"non-integral increment in {var} := {e}")
            return pshift(poly, i, int(b))
        if v != var and a.denominator == 1 and a > 0 and b.denominator == 1 and b >= 0:
            # x := a*y + b  for a variable y without geometric factor: substitute X_y -> X_y X_x^a
            j = self.idx[v]
            if self.den.r[j] != 0:
                raise UnsupportedProgram(f"{var} := {e} needs a finite-support template in {v}")
            return _shifted(self._marginal_out(poly, i), i, lambda ex: int(a) * ex[j] + int(b))
        raise UnsupportedProgram(f"unsupported assignment {var} := {e}")

    def _assign_sum(self, i: int, e: Expr, sum_form: Tuple[Dict[str, Fraction], Fraction], poly: Num) -> Num:
        """``x := x + sum_j a_j y_j + b`` for variables ``y_j`` without geometric factor."""
        var = self.vars[i]
        coeffs, b = sum_form
        if b.denominator != 1 or b < 0:
            raise UnsupportedProgram(f"unsupported assignment {var} := {e}")
        shifts = {}
        for v, a in coeffs.items():
            if v == var:
                continue
            j = self.idx[v]
            if self.den.r[j] != 0 or a.denominator != 1 or a < 0:
                raise UnsupportedProgram(f"{var} := {e} needs finite-support templates in the added variables")
            shifts[j] = int(a)
        return _shifted(poly, i, lambda ex: sum(a * ex[j] for j, a in shifts.items()) + int(b))

    def _assign_sample(self, i: int, e: FunctionCallExpr, poly: Num) -> Num:
        """``x := geometric(q)`` (the factor ``1 - (1-q) X_i`` must be part of ``D``) or a sampling call with finite
        support."""
        var, name, args = self.vars[i], str(e.function), call_arguments(e)
        if name == "geometric":
            q = eval_number(args[0])
            if self.den.r[i] != 1 - q or self.den.p[i] != 1:
                raise UnsupportedProgram(
                    f"sampling {var} := geometric({q}) needs the rate {1 - q} and period 1 for {var} "
                    f"(the denominator has rate {self.den.r[i]} and period {self.den.p[i]})")
            # F(X_i = 1) * q / (1 - (1-q) X_i): the factor (1 - (1-q) X_i) is already part of D
            elim = self.eliminate(poly, i)
            if elim is None:
                raise UnsupportedProgram(f"the measure is infinite in {var}")
            return pscale(elim, q)
        if name not in ("unif", "unif_d", "bernoulli", "binomial"):
            raise UnsupportedProgram(f"unsupported assignment {var} := {e}")
        return pmul(self._marginal_out(poly, i), _point_mass(self.d, i, _sample_weights(name, args)))

    def decrement(self, poly: Num, i: int, k: int) -> Num:
        """``x_i := x_i - k`` with monus semantics (values below ``k`` become ``0``)."""
        high = self.restrict_pred(poly, i, lambda v: v >= k, k, 1)
        low = padd(poly, pscale(high, -1))
        high = pshift(high, i, -k)
        slices = self.coeffs_along(low, i, k - 1)
        low = self._over_full(padd(*slices) if slices else {}, i)
        return padd(high, low)


def directed_decimal(q: Union[int, float, Fraction], upward: bool, digits: int = 10) -> str:
    """Decimal string with ``digits`` significant digits rounded towards ``+inf`` (``upward``) or ``-inf``."""
    if q == math.inf:
        return "inf"
    q = Fraction(q)
    if q == 0:
        return "0"
    a = abs(q)
    e = 0
    while Fraction(10) ** e > a:
        e -= 1
    while Fraction(10) ** (e + 1) <= a:
        e += 1
    scale = Fraction(10) ** (digits - 1 - e)
    v = q * scale
    n = math.floor(v)
    if upward and n != v:
        n += 1
    s = str(abs(n))
    k = digits - 1 - e
    if k > 0:
        s = s.rjust(k + 1, "0")
        s = s[:-k] + "." + s[-k:]
        s = s.rstrip("0").rstrip(".")
    else:
        s = s + "0" * (-k)
    return ("-" if n < 0 else "") + s
