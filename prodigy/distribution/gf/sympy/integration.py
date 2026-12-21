"""
Integration from 0 in one variable on the SymPy engine: the hook
:meth:`~prodigy.distribution.gf.hooks.PGFHooks._integral_from_zero` of
:class:`~prodigy.distribution.gf.sympy.engine.SympyGF` (#323, #237, #385; an engine hook by the decision of #611).

**The integration proposes, the derivative certifies.** :func:`integral_from_zero` writes the integrand as an
exponential polynomial (:func:`~prodigy.distribution.gf.rules.exp_polynomial.exp_polynomial_terms`) and integrates
each term ``k^n exp(c k)`` by a closed formula (repeated integration by parts); for other integrands it asks SymPy's
``integrate`` (e.g. a logarithm for a rational integrand) and, for a rational integrand, its partial fractions. An
answer of ``integrate`` that is conditional (``Piecewise``) is never used. The antiderivative is only a proposal: the
result G is accepted only if the exact checks prove

* ``∂G/∂k = J`` (an identity of closed forms, :func:`prodigy.distribution.gf.rules.equality.decide_equal`),
* ``G|_(k=0) = 0`` (an identity in the other variables), and
* G is analytic at the origin *by construction* (:func:`analytic_at_zero`).

Then G is the power series ``∫_0^k J``: both are analytic at the origin, have the same derivative in k there and
agree at ``k = 0``. The normalisation is the integration constant: a relation ``g + c = ∫ f`` (with an
antiderivative g of f) holds with the integral from 0 exactly for ``c = -g(0)``, since the integral from 0
vanishes at ``k = 0``; so ``G = g - g(0)`` is the only antiderivative that can be the integral from 0, and the check
``G(0) = 0`` is the check of that choice.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Collection, List, Optional, Tuple

import sympy

from prodigy.distribution.gf.rules.equality import decide_equal, sympify_symbolic_string
from prodigy.distribution.gf.rules.exp_polynomial import exp_polynomial_terms

def integration_limits(k: str) -> str:
    """Why :func:`integral_from_zero` found no integral in ``k``, for the message of the hook."""
    return (f"no antiderivative was found that passes the check (derivative, value 0 at {k} = 0, analytic at 0): "
            f"the SymPy engine integrates sums of terms {k}^n·exp(c·{k}) by a formula, rational functions whose "
            f"denominators split into linear factors in {k} by their partial fractions, and other integrands "
            f"without parameters with SymPy's integrate")


def _integral_of_term(n: int, c: sympy.Expr, k: sympy.Symbol) -> sympy.Expr:
    """``∫_0^k t^n exp(c t) dt`` by repeated integration by parts (a proposal, checked by the caller)."""
    if c == 0:
        return k ** (n + 1) / (n + 1)
    antiderivative = sympy.exp(c * k) * sum(
        (-1) ** j * sympy.Integer(math.factorial(n) // math.factorial(n - j)) * k ** (n - j) / c ** (j + 1)
        for j in range(n + 1))
    return antiderivative - (-1) ** n * sympy.Integer(math.factorial(n)) / c ** (n + 1)


def analytic_at_zero(expr: sympy.Expr, variables: Collection[sympy.Symbol]) -> bool:
    """Sufficient criterion: ``expr`` is analytic at the origin of ``variables`` *by construction*, for every
    value of the other symbols (parameters). Built from symbols and numbers with ``+``, ``·``, powers with natural
    exponents, powers with negative integer exponents of a base that is provably non-zero at the origin, ``exp``,
    and ``log`` of an argument that is a positive number at the origin. One kind of removable singularity is
    recognised: a product ``log(A)/M`` with a monomial M of variables, ``A = 1`` at the origin and ``(A - 1)/M``
    analytic, as ``log(1 + z)/z`` is analytic at ``z = 0`` (from the integrals of rational functions, #237).
    Others (``(exp(k) - 1)/k``) are not."""
    origin = {v: 0 for v in variables}
    symbols = set(variables)

    def log_over_monomial(node: sympy.Mul) -> bool:
        """``node`` is ``log(A)/M · R`` with the removable singularity above and an analytic rest R."""
        poles = [a for a in node.args if a.is_Pow and a.base in symbols and a.exp.is_Integer and a.exp < 0]
        logs = [a for a in node.args if isinstance(a, sympy.log)]
        if not poles or len(logs) != 1 or sympy.simplify(logs[0].args[0].subs(origin)) != 1:
            return False
        monomial = sympy.Mul(*(pole.base ** -pole.exp for pole in poles))
        rest = [a for a in node.args if a not in poles and a is not logs[0]]
        return check(sympy.cancel((logs[0].args[0] - 1) / monomial)) and all(check(a) for a in rest)

    def at_origin_nonzero(base: sympy.Expr) -> bool:
        value = sympy.simplify(base.subs(origin))
        return value.is_number and value.is_zero is False and value.is_finite is True

    def check_pow(node: sympy.Pow) -> bool:
        if not node.exp.is_Integer:
            return node.base.is_number and node.exp.is_number and node.is_finite is True
        return check(node.base) and (node.exp >= 0 or at_origin_nonzero(node.base))

    def check_log(node: sympy.log) -> bool:
        value = sympy.simplify(node.args[0].subs(origin))
        return check(node.args[0]) and value.is_number and value.is_positive is True

    rules: List[Tuple[type, Callable[[Any], bool]]] = [
        (sympy.Add, lambda node: all(check(arg) for arg in node.args)),
        (sympy.Mul, lambda node: all(check(arg) for arg in node.args) or log_over_monomial(node)),
        (sympy.Pow, check_pow),
        (sympy.exp, lambda node: check(node.args[0])),
        (sympy.log, check_log),
    ]

    def check(node: sympy.Expr) -> bool:
        if node.is_Symbol or node.is_Number or node.is_NumberSymbol:
            return node.is_finite is not False
        return next((rule(node) for kind, rule in rules if isinstance(node, kind)), False)

    return check(sympify_symbolic_string(expr))


def _cas_antiderivative(integrand: sympy.Expr, k: sympy.Symbol,
                        variables: Collection[sympy.Symbol]) -> Optional[sympy.Expr]:
    """An antiderivative of ``integrand`` in k from SymPy's ``integrate`` (a proposal), or None if SymPy finds none.
    Only for integrands without parameters (symbols outside ``variables``): with the parameters of a template,
    ``integrate`` can take very long."""
    names = {v.name for v in variables}
    if any(s.name not in names for s in integrand.free_symbols):
        return None
    try:
        result = sympy.integrate(integrand, k)
    except Exception:  # pylint: disable=broad-except
        return None
    if result.has(sympy.Integral, sympy.Piecewise):
        return None  # no antiderivative, or one that holds only under a condition (#611)
    # SymPy writes ∫ 1/(2 - k) as -log(k - 2), whose principal branch has its cut at the origin; log(-a) differs
    # from log(a) by a constant, so it is an antiderivative as well, and analytic where -a > 0
    origin = {v: 0 for v in variables}

    def flipped(argument: sympy.Expr) -> sympy.Expr:
        value = argument.subs(origin)
        return sympy.log(-argument) if value.is_number and value.is_negative is True else sympy.log(argument)

    return result.replace(sympy.log, flipped)


def _rational_antiderivative(integrand: sympy.Expr, k: sympy.Symbol,
                             variables: Collection[sympy.Symbol]) -> Optional[sympy.Expr]:
    """An antiderivative of a rational ``integrand`` in k whose coefficients may contain other symbols (parameters
    and the other variables), or None. The partial fractions in k (over the rational functions in the other
    symbols) must have denominators that are powers of linear polynomials in k; each term is integrated by its
    formula (``c/(a + b·k)^m`` and polynomials). A proposal only: :func:`integral_from_zero` certifies it. A
    logarithm is written ``log(P/P(0))`` (value 1 at the origin), the rational part has value 0 at ``k = 0``."""
    numerator, denominator = sympy.fraction(sympy.cancel(sympy.together(integrand)))
    if not (numerator.is_polynomial(k) and denominator.is_polynomial(k)) or sympy.degree(denominator, k) > 8:
        return None
    try:
        parts = sympy.apart(numerator / denominator, k)
    except (sympy.PolynomialError, NotImplementedError):
        return None
    result, logarithms = sympy.Integer(0), sympy.Integer(0)
    for term in sympy.Add.make_args(parts):
        integral = _partial_fraction_integral(term, k, variables)
        if integral is None:
            return None
        result, logarithms = result + integral[0], logarithms + integral[1]
    # the rational part with value 0 at k = 0, cancelled: its poles in the other variables cancel (#237)
    return sympy.cancel(result - result.subs(k, 0)) + logarithms


def _partial_fraction_integral(term: sympy.Expr, k: sympy.Symbol,
                               variables: Collection[sympy.Symbol]) -> Optional[Tuple[sympy.Expr, sympy.Expr]]:
    """The antiderivative of one partial fraction in k (a polynomial or ``c/(a + b·k)^m``) as its rational and its
    logarithmic part (:func:`_rational_antiderivative`), or None for another shape."""
    top, bottom = sympy.fraction(sympy.factor_terms(term))
    if not bottom.has(k):
        if not top.is_polynomial(k):
            return None
        return sympy.Poly(top, k).integrate().as_expr() / bottom, sympy.Integer(0)
    with_k = [(factor, power) for factor, power in sympy.factor_list(bottom, k)[1] if factor.has(k)]
    if top.has(k) or len(with_k) != 1 or sympy.degree(with_k[0][0], k) != 1:
        return None
    base, power = with_k[0]
    constant = term * base ** power  # free of k
    slope = sympy.diff(base, k)
    if power != 1:
        return constant / slope * base ** (1 - power) / (1 - power), sympy.Integer(0)
    # log(P/P(0)) differs from log(P) by a constant and is 1 at the origin (analytic_at_zero)
    value = base.subs({v: 0 for v in variables})
    if not (value.is_number and value.is_zero is False):
        return None
    return sympy.Integer(0), constant / slope * sympy.log(sympy.expand(base / value))


def integral_from_zero(integrand: sympy.Expr, k: sympy.Symbol,
                       variables: Collection[sympy.Symbol]) -> Optional[sympy.Expr]:
    """The power series ``∫_0^k J(t) dt`` of ``J = integrand`` as a closed form G, or None if no antiderivative is
    found or the result is not certified (module docstring: ``∂G/∂k = J``, ``G(0) = 0``, G analytic at the origin of
    ``variables``, which must contain k).

    The antiderivative g is proposed by the formula for exponential polynomials, otherwise by SymPy's ``integrate``
    (e.g. a logarithm for a rational integrand) and, if that is not certified, for a rational integrand by its
    partial fractions (:func:`_rational_antiderivative`, also with parameters). Its constant is fixed as in the
    module docstring: G = g - g(0)."""
    terms = exp_polynomial_terms(integrand, k)
    if terms is not None:
        return _certified(sympy.Add(*(coefficient * _integral_of_term(n, c, k)
                                      for (n, c), coefficient in terms.items())), integrand, k, variables)
    proposal = _cas_antiderivative(integrand, k, variables)
    certified = _certified(proposal, integrand, k, variables) if proposal is not None else None
    if certified is None:
        # e.g. a rational integrand of a second-order generating function, where SymPy's antiderivative has
        # logarithms of algebraic expressions that cannot be certified (#237)
        proposal = _rational_antiderivative(integrand, k, variables)
        certified = _certified(proposal, integrand, k, variables) if proposal is not None else None
    return certified


def _certified(antiderivative: sympy.Expr, integrand: sympy.Expr, k: sympy.Symbol,
               variables: Collection[sympy.Symbol]) -> Optional[sympy.Expr]:
    """``antiderivative - antiderivative(k = 0)`` if it is certified as the integral from 0 of ``integrand``
    (:func:`integral_from_zero`), otherwise None."""
    # the integration constant: the integral from 0 is the antiderivative with value 0 at k = 0
    at_zero = antiderivative.subs(k, 0)
    if at_zero.has(sympy.nan, sympy.zoo, sympy.oo, -sympy.oo):
        return None
    proposal = antiderivative - at_zero
    if decide_equal(sympy.diff(proposal, k), integrand, use_simplify=False) is not True:
        return None
    if decide_equal(proposal.subs(k, 0), sympy.Integer(0), use_simplify=False) is not True:
        return None
    if not analytic_at_zero(proposal, variables):
        return None
    return proposal


__all__: List[str] = ["integration_limits", "analytic_at_zero", "integral_from_zero"]
