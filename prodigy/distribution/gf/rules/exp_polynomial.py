"""
Exponential polynomials in one counter: their terms and non-negativity (#323).

A probabilistic choice whose probability is rational in a counter ``k`` acts on a generating function F as an
operator (:meth:`prodigy.distribution.distribution.Distribution.weighted`): ``1/(k + a)`` maps the coefficient
``f_n`` of ``k^n`` to ``f_n/(n + a)``, i.e. F to ``k^(-a) ∫_0^k t^(a-1) F(t) dt``. Generating functions with
such choices are no longer rational; the simplest closed forms are *exponential polynomials* in ``k``:
finite sums ``Σ r_(n,c)(w) · k^n · exp(c·k)`` with numbers ``c`` and coefficients ``r_(n,c)`` that do not depend
on ``k`` (``w`` are the other variables and the parameters). The Poisson generating function ``exp(λ(k - 1))``
is one. This module provides their terms (:func:`exp_polynomial_terms`, used by the integration of the SymPy
engine, :mod:`prodigy.distribution.gf.sympy.integration`) and what the occupation invariant certificates need.

**Non-negativity** of the coefficients is decided for ``A·exp(c·k) + B`` with polynomials A and B with rational
coefficients in the program variables and a rational ``c > 0`` (:func:`exp_polynomial_nonneg`): the coefficient
of ``w^α k^m`` is ``c^m/m! · r_α(m)`` plus the coefficient of B, where ``r_α(m) = Σ_j a_(α,j) c^(-j) m(m-1)…(m-j+1)``
is a polynomial in m; finitely many coefficients are checked directly, the rest by the sign of ``r_α`` beyond its
largest real root (Cauchy's bound). Such a function is entire, so its series converges everywhere and its mass is
its value at 1 (:func:`entire_exp_polynomial`).
"""
from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Set, Tuple

import sympy

from prodigy.distribution.gf.rules.equality import sympify_symbolic_string
from prodigy.language.expression_forms import eventually_nonneg
from prodigy.util.three_valued import all_three_valued

Terms = Dict[Tuple[int, sympy.Expr], sympy.Expr]
"""An exponential polynomial in one variable k: ``{(n, c): r}`` stands for ``Σ r · k^n · exp(c·k)``."""


def fraction_of(value: sympy.Basic) -> Fraction:
    """The exact :class:`~fractions.Fraction` of a SymPy rational number, built from its numerator and
    denominator instead of a round trip through its string form (#373); ValueError for anything else."""
    if not value.is_Rational:
        raise ValueError(f"{value} is not a rational number")
    rational = sympy.Rational(value)
    return Fraction(int(rational.p), int(rational.q))


def _affine_exponent(atom: sympy.Expr, k: sympy.Symbol) -> Optional[Tuple[sympy.Rational, sympy.Expr]]:
    """``(c, d)`` if ``atom`` is ``exp(c·k + d)`` with a rational c and d free of k, else None."""
    try:
        poly = sympy.Poly(sympy.expand(atom.args[0]), k)
    except sympy.PolynomialError:
        return None
    if poly.degree() > 1:
        return None
    coefficients = poly.all_coeffs()
    rate, offset = (coefficients[0], coefficients[1]) if len(coefficients) == 2 else (sympy.Integer(0), coefficients[0])
    if not rate.is_Rational:
        return None
    return sympy.Rational(rate), offset


def _power_of(monomial: sympy.Expr, z: sympy.Symbol) -> Optional[int]:
    """n if ``monomial`` is ``z^n`` with a natural n, else None."""
    shift = 0
    for factor in sympy.Mul.make_args(monomial):
        if factor == z:
            shift += 1
        elif isinstance(factor, sympy.Pow) and factor.base == z and factor.exp.is_Integer and factor.exp > 0:
            shift += int(factor.exp)
        elif factor != 1:
            return None
    return shift


def _exponentials_as_powers(expr: sympy.Expr, k: sympy.Symbol,
                            z: sympy.Symbol) -> Optional[Tuple[sympy.Expr, int]]:
    """``expr`` with every ``exp(c·k + d)`` replaced by ``exp(d)·z^(c·L)``, and the common denominator L of the
    rates c; None if an exponential is not affine in k with a rational rate."""
    exponents = {}
    for atom in expr.atoms(sympy.exp):
        if atom.has(k):
            affine = _affine_exponent(atom, k)
            if affine is None:
                return None
            exponents[atom] = affine
    common = math.lcm(1, *(int(rate.q) for rate, _ in exponents.values()))
    return expr.xreplace({atom: sympy.exp(offset) * z ** int(rate * common)
                          for atom, (rate, offset) in exponents.items()}), common


def exp_polynomial_terms(expr: sympy.Expr, k: sympy.Symbol) -> Optional[Terms]:
    """The terms of ``expr`` as an exponential polynomial in ``k`` (see :data:`Terms`), or None if it is none.

    The coefficients may be any expressions free of k (rational functions of the other variables, parameters).
    Terms with the same ``(n, c)`` are combined, so the decomposition is unique: the functions ``k^n exp(c k)``
    are linearly independent over the functions of the other variables. Computed by polynomial arithmetic: with
    ``z = exp(k/L)`` for a common denominator L of the rates, ``expr`` must be ``N(k, z)/(z^j·D)`` with a polynomial
    N and D free of k and z."""
    z = sympy.Dummy("z")
    substitution = _exponentials_as_powers(sympify_symbolic_string(expr), k, z)
    if substitution is None:
        return None
    substituted, common = substitution
    numerator, denominator = sympy.fraction(sympy.together(substituted))
    constant, dependent = denominator.as_independent(k, z, as_Add=False)
    shift = _power_of(dependent, z)
    if shift is None:
        return None
    try:
        poly = sympy.Poly(sympy.expand(numerator), k, z)
    except sympy.PolynomialError:
        return None
    if any(c.has(k) or c.has(z) for c in poly.coeffs()):
        return None
    return _collect_terms(poly, constant, shift, common)


def _collect_terms(poly: sympy.Poly, constant: sympy.Expr, shift: int, common: int) -> Terms:
    """The terms of ``poly(k, z)/(constant·z^shift)`` with ``z = exp(k/common)``, combined by ``(n, c)``
    (:func:`exp_polynomial_terms`)."""
    terms: Terms = defaultdict(lambda: sympy.Integer(0))
    for (n, m), coefficient in poly.terms():
        key = (int(n), sympy.Rational(int(m) - shift, common))
        terms[key] = terms[key] + coefficient / constant
    return {key: value for key, value in terms.items() if sympy.cancel(value) != 0}


def _polynomial_parts(expr: sympy.Expr, variables: Sequence[str]) \
        -> Optional[Tuple[sympy.Symbol, sympy.Expr, Dict[Tuple[int, ...], Dict[int, Fraction]],
                          Dict[Tuple[int, ...], Dict[int, Fraction]]]]:
    """``expr`` as ``A·exp(c·k) + B`` for one variable k, a rational ``c > 0`` and polynomials A, B with rational
    coefficients in ``variables``: (k, c, A, B), where A and B map the exponents of the other variables to the
    coefficients of the powers of k. None if ``expr`` has another form or contains parameters."""
    expr = sympify_symbolic_string(expr)
    names = set(variables)
    by_name = {s.name: s for s in expr.free_symbols}  # the symbols may carry assumptions
    candidates = {s for s in expr.free_symbols
                  if any(isinstance(a, sympy.exp) and a.has(s) for a in expr.atoms(sympy.exp))}
    # no parameters, at most one variable in an exponent, not a constant
    if not set(by_name) <= names or len(candidates) > 1 or not by_name:
        return None
    k = next(iter(candidates)) if candidates else by_name[sorted(by_name)[0]]
    terms = exp_polynomial_terms(expr, k)
    if terms is None:
        return None
    rates = {c for (_, c) in terms if c != 0}
    rate = next(iter(rates)) if rates else sympy.Integer(1)
    if len(rates) > 1 or not (rate.is_Rational and rate > 0):
        return None
    others = sorted((by_name.get(v, sympy.Symbol(v)) for v in names if v != k.name), key=lambda s: s.name)
    parts = _rational_parts(terms, others)
    return (k, rate, *parts) if parts is not None else None


def _rational_parts(terms: Terms, others: Sequence[sympy.Symbol]) \
        -> Optional[Tuple[Dict[Tuple[int, ...], Dict[int, Fraction]], Dict[Tuple[int, ...], Dict[int, Fraction]]]]:
    """The terms with and without ``exp(c·k)`` as maps from the exponents of ``others`` to the coefficients of the
    powers of k (:func:`_polynomial_parts`); None if a coefficient is not a polynomial with rational coefficients."""
    exp_part: Dict[Tuple[int, ...], Dict[int, Fraction]] = defaultdict(dict)
    plain_part: Dict[Tuple[int, ...], Dict[int, Fraction]] = defaultdict(dict)
    for (n, c), coefficient in terms.items():
        try:
            monomials = sympy.Poly(coefficient, *others).terms() if others else [((), coefficient)]
        except sympy.PolynomialError:
            return None
        for monomial, value in monomials:
            if not value.is_Rational:
                return None
            target = exp_part if c != 0 else plain_part
            target[monomial][n] = target[monomial].get(n, Fraction(0)) + fraction_of(value)
    return exp_part, plain_part


def entire_exp_polynomial(expr: sympy.Expr, variables: Sequence[str]) -> bool:
    """Whether ``expr`` is ``A·exp(c·k) + B`` with polynomials A, B (see :func:`exp_polynomial_nonneg`): an entire
    function, whose series converges everywhere."""
    return _polynomial_parts(expr, variables) is not None


def _coefficient(a: Dict[int, Fraction], b: Dict[int, Fraction], c: Fraction, m: int) -> Fraction:
    """The coefficient of ``k^m`` in ``A(k)·exp(c k) + B(k)``."""
    value = b.get(m, Fraction(0))
    for j, a_j in a.items():
        if j <= m:
            value += a_j * c ** (m - j) / math.factorial(m - j)
    return value


def _series_nonneg(a: Dict[int, Fraction], b: Dict[int, Fraction], c: Fraction) -> Optional[bool]:
    """Decides whether all coefficients of ``A(k)·exp(c k) + B(k)`` (c > 0) are non-negative."""
    a = {j: v for j, v in a.items() if v != 0}
    b = {j: v for j, v in b.items() if v != 0}
    head = max(list(a) + list(b) + [0])
    for m in range(head + 1):
        if _coefficient(a, b, c, m) < 0:
            return False
    if not a:
        return True
    # for m > head: coefficient = c^m/m! · r(m) with r(m) = Σ_j a_j c^(-j) m(m-1)…(m-j+1)
    m_symbol = sympy.Symbol("m")
    r = sympy.Poly(sum(sympy.Rational(v.numerator, v.denominator) / sympy.Rational(c.numerator, c.denominator) ** j
                       * sympy.ff(m_symbol, j) for j, v in a.items()), m_symbol)
    return eventually_nonneg([fraction_of(x) for x in r.all_coeffs()], head)


def exp_polynomial_nonneg(expr: sympy.Expr, variables: Sequence[str]) -> Optional[bool]:
    """Decides non-negativity of all coefficients of ``A·exp(c·k) + B`` (module docstring): True if all are
    non-negative, False if one is negative (both proven), None if ``expr`` has another form or the check is too
    long."""
    parts = _polynomial_parts(expr, variables)
    if parts is None:
        return None
    _, rate, exp_part, plain_part = parts
    c = fraction_of(rate)
    return all_three_valued(_series_nonneg(exp_part.get(monomial, {}), plain_part.get(monomial, {}), c)
                            for monomial in set(exp_part) | set(plain_part))


def _variable_groups(expr: sympy.Mul, names: Set[str]) -> Tuple[List[sympy.Expr], List[sympy.Expr]]:
    """The factors of ``expr`` grouped into products over pairwise disjoint sets of the variables ``names``, and the
    factors without variables."""
    groups: List[Tuple[Set[str], List[sympy.Expr]]] = []
    constants: List[sympy.Expr] = []
    for factor in expr.args:
        used = {s.name for s in factor.free_symbols} & names
        if not used:
            constants.append(factor)
            continue
        merged = [g for g in groups if g[0] & used]
        groups = [g for g in groups if not g[0] & used] + \
            [(set(used).union(*(g[0] for g in merged)), [f for g in merged for f in g[1]] + [factor])]
    return [sympy.Mul(*g[1]) for g in groups], constants


def independent_factors(expr: sympy.Expr, variables: Sequence[str]) -> Optional[List[sympy.Expr]]:
    """``expr`` as a product of at least two factors over pairwise disjoint sets of ``variables`` (e.g.
    ``exp(k/2)·ok`` times ``1/(2 - j)``), or None. Constants go with the first factor. The coefficients of such a
    product are products of coefficients of the factors, so it has non-negative coefficients if all factors have;
    it converges where all factors converge, and its mass is the product of their masses."""
    expr = sympify_symbolic_string(expr)
    if not isinstance(expr, sympy.Mul):
        return None
    names = set(variables)
    factors, constants = _variable_groups(expr, names)
    if len(factors) < 2:
        return None
    # a non-negative series that is not 0 at the origin is positive there: a factor negative at the origin is
    # negated, and its sign goes to the constant (GiNaC writes 1/(2 - j) as -(-2 + j)^(-1))
    # The constant goes to a factor that is 0 at the origin (whose sign is not fixed that way), if there is one.
    origin = {s: 0 for s in expr.free_symbols if s.name in names}
    target = 0
    for i, factor in enumerate(factors):
        value = factor.subs(origin)
        if value.is_number and value.is_negative is True:
            factors[i] = -factor
            constants.append(sympy.Integer(-1))
        elif value.is_number and value.is_zero is True:
            target = i
    factors[target] = sympy.Mul(*constants) * factors[target]
    return factors


def exp_polynomial_value_at_one(expr: sympy.Expr, variables: Sequence[str]) -> sympy.Expr:
    """``expr`` with every variable set to 1 (its mass, if it is an entire function with non-negative coefficients)."""
    expr = sympify_symbolic_string(expr)
    names = set(variables)
    return expr.subs({s: 1 for s in expr.free_symbols if s.name in names})


__all__: List[str] = ["exp_polynomial_terms", "entire_exp_polynomial", "exp_polynomial_nonneg",
                      "exp_polynomial_value_at_one", "independent_factors"]
