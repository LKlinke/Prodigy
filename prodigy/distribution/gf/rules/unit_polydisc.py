"""
Convergence of a generating function on the open unit polydisc (#276): criterion (A) of
:mod:`prodigy.analysis.loops.invariants.exact.series_identity`, which decides when a fixed point of the occupation-time
step on closed forms is a fixed point of the semantics on power series.

**Criterion (A): I converges on the open unit polydisc** U = ``{|x_i| < 1}``. For non-negative coefficients this
holds iff the diagonal f(t) = I(t, …, t) has radius of convergence ≥ 1, and by Pringsheim's theorem iff the reduced
denominator of f has no root in (0, 1). Then the closed-form equation is the equation of the power series, by
induction over the steps of the computation: each intermediate closed form equals its (non-negative) series on U.
The engines compute with linear combinations, products with generating functions that converge on the closed
polydisc (distributions), coefficient extraction (Taylor coefficients at 0, formal), and substitutions that map U
into its closure (monomials, roots of unity times variables, ``y ↦ y·D(x)`` for a distribution D). A substitution
that maps U into U keeps the equality. The only one that reaches the boundary is evaluating a variable at 1
(marginal): for real y ∈ [0, 1)^k and non-negative coefficients, monotone convergence (Abel) gives Σ_n a_n(y) =
lim_{x→1⁻} I(x, y), which is the closed form I(1, y) wherever its denominator does not vanish; so the marginal
series converges on a dense set of real points of [0, 1)^k, hence (domination by non-negative coefficients) on all
of U, and by the identity theorem equals the closed form there. If the denominator vanishes identically at x = 1,
the closed form is infinite or undefined and the engines stop with an error (``checked_marginal``, #242). At the
end, both sides of the equation are rational functions that equal convergent power series on U, so the series are
equal.
"""
from __future__ import annotations

from typing import Collection, Optional, Sequence, Union

import sympy

from prodigy.distribution.engine_text import parse_value
from prodigy.distribution.gf.rules.exp_polynomial import entire_exp_polynomial, independent_factors
from prodigy.distribution.gf.rules.log_polynomial import is_log_form

__all__ = ["converges_on_unit_polydisc"]


def converges_on_unit_polydisc(invariant: Union[str, sympy.Expr], variables: Sequence[str]) -> Optional[bool]:
    """Decides whether a generating function I with non-negative coefficients converges on the open unit
    polydisc, criterion (A) of :mod:`prodigy.analysis.loops.invariants.exact.series_identity` (proof in this
    module's docstring).

    Substitutes t for every variable; f(t) = I(t, …, t) has non-negative coefficients, and its radius of
    convergence is the smallest positive root of its reduced denominator q (Pringsheim). I converges on the open
    polydisc iff f converges on [0, 1), i.e. iff q has no root in (0, 1). A root at 1 is allowed (infinite mass,
    e.g. ``(1 + x)/(1 - x)``). An exponential polynomial ``A·exp(c·k) + B`` with polynomials A, B is entire and
    converges everywhere, and ``P + Q·log(1 - c·k)`` with c ≤ 1 has radius ≥ 1 in k (#323); a product of factors
    over disjoint variables converges where they do. Returns None when this cannot be decided (parameters, other
    forms, q(0) = 0).
    """
    try:
        expr = parse_value(invariant)
        factors = independent_factors(expr, list(variables))
        if factors is not None:  # a product over disjoint variables converges where its factors converge
            verdicts = [converges_on_unit_polydisc(factor, variables) for factor in factors]
            return True if all(v is True for v in verdicts) else None
        if entire_exp_polynomial(expr, list(variables)) or is_log_form(expr, list(variables)):
            return True
        return _rational_converges(expr, set(variables))
    except Exception:  # pylint: disable=broad-except
        return None


def _rational_converges(expr: sympy.Expr, names: Collection[str]) -> Optional[bool]:
    """Criterion (A) for a rational function without parameters: its diagonal ``f(t)`` has no pole in (0, 1)
    (:func:`converges_on_unit_polydisc`); None for other functions or a pole at 0."""
    if any(s.name not in names for s in expr.free_symbols):
        return None
    t = sympy.Symbol("t__radius", positive=True)
    f = sympy.cancel(sympy.together(expr.subs({s: t for s in expr.free_symbols})))
    if not f.is_rational_function(t):
        return None
    poly = sympy.Poly(sympy.fraction(f)[1], t)
    if poly.eval(0) == 0:
        return None
    one = sympy.Poly(t - 1, t)
    while not poly.is_zero and poly.degree() > 0 and poly.eval(1) == 0:
        poly = poly.quo(one)
    return poly.count_roots(0, 1) == 0
