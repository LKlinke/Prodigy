"""
----------------------------------------
The forms of probabilities in the source
----------------------------------------

A probability that reads a program variable with infinitely many values cannot be computed by a case split over
its values. For two forms, the weighting has a closed form on the generating function
(:meth:`~prodigy.distribution.distribution.Distribution.weighted`): this module recognises them on the expression
itself, without the distribution and without any computer algebra (exact rational arithmetic only, as
:mod:`~prodigy.language.normal_form`).

- :func:`simple_fractions`: ``p = α + Σ_i β_i/(k + a_i)`` in one variable k, with rationals α, β_i and distinct
  natural numbers ``a_i ≥ 1`` (simple poles at negative integers), e.g. ``1/(k + 1)``, ``k/(k + 1)`` or
  ``(k + 3)/(2*k + 4) = 1/2 + 1/(k + 2)``. This is a property of the value of p as a function on the naturals
  (static semantics): the expression is read as a rational function ``N/D`` over ℚ, reduced, and the roots of D are
  found among the divisors of its constant term. :func:`is_probability_on_naturals` decides whether such a p is a
  probability for every natural k.
- :func:`quotient_of_variables`: ``p`` is literally ``x / n`` with two different variables (syntax).

Whether p is a probability in the *reachable* states depends on the distribution and is decided there.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import List, NamedTuple, Optional, Tuple

from prodigy.language.ast import Binop, BinopExpr, Expr, NatLitExpr, RealLitExpr, VarExpr

MAX_DIRECT_VALUES = 10_000
"""How many values :func:`eventually_nonneg` evaluates one by one before it gives up (``None``)."""

Polynomial = List[Fraction]
"""A polynomial in one variable over ℚ, lowest coefficient first, without trailing zeros (``[]`` is 0)."""


class SimpleFractions(NamedTuple):
    """A rational function ``constant + Σ β/(k + a)`` for ``(β, a)`` in ``terms`` (:func:`simple_fractions`)."""
    constant: Fraction
    terms: Tuple[Tuple[Fraction, int], ...]


def eventually_nonneg(coefficients: List[Fraction], head: int, strict: bool = False) -> Optional[bool]:
    """Decides ``r(m) ≥ 0`` (``r(m) > 0`` if ``strict``) for all integers ``m > head``, for the polynomial r with the
    ``coefficients`` (leading first): False if r is negative at some such m, None if that needs more than
    :data:`MAX_DIRECT_VALUES` evaluations. Beyond Cauchy's root bound ``1 + max |r_i/r_lead|``, r has the sign of its
    leading coefficient; below it, r is evaluated."""
    while coefficients and coefficients[0] == 0:
        coefficients = coefficients[1:]
    if not coefficients:
        return not strict
    if coefficients[0] < 0:
        return False  # r(m) < 0 for all large m
    bound = 1 + max((abs(x / coefficients[0]) for x in coefficients[1:]), default=Fraction(0))
    last = max(head, math.ceil(bound))
    if last - head > MAX_DIRECT_VALUES:
        return None
    for m in range(head + 1, last + 1):
        value = sum(x * m ** (len(coefficients) - 1 - i) for i, x in enumerate(coefficients))
        if value < 0 or (strict and value == 0):
            return False
    return True


# --- polynomials over ℚ ---------------------------------------------------------------------------------------

def _trim(p: Polynomial) -> Polynomial:
    while p and p[-1] == 0:
        p = p[:-1]
    return p


def _add(p: Polynomial, q: Polynomial) -> Polynomial:
    length = max(len(p), len(q))
    return _trim([(p[i] if i < len(p) else Fraction(0)) + (q[i] if i < len(q) else Fraction(0))
                  for i in range(length)])


def _scaled(p: Polynomial, c: Fraction) -> Polynomial:
    return _trim([c * x for x in p])


def _mul(p: Polynomial, q: Polynomial) -> Polynomial:
    if not p or not q:
        return []
    result = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            result[i + j] += x * y
    return _trim(result)


def _divmod(p: Polynomial, q: Polynomial) -> Tuple[Polynomial, Polynomial]:
    """Quotient and remainder of ``p / q`` (q not 0)."""
    remainder = list(p)
    quotient = [Fraction(0)] * max(len(p) - len(q) + 1, 0)
    while remainder and len(remainder) >= len(q):
        shift = len(remainder) - len(q)
        factor = remainder[-1] / q[-1]
        quotient[shift] = factor
        for i, c in enumerate(q):
            remainder[i + shift] -= factor * c
        remainder = _trim(remainder[:-1])  # the leading coefficient is 0 now
    return _trim(quotient), remainder


def _gcd(p: Polynomial, q: Polynomial) -> Polynomial:
    """The monic greatest common divisor (``[1]`` for coprime polynomials, p or q not 0)."""
    while q:
        p, q = q, _divmod(p, q)[1]
    return _scaled(p, 1 / p[-1])


def _value(p: Polynomial, x: Fraction) -> Fraction:
    value = Fraction(0)
    for c in reversed(p):
        value = value * x + c
    return value


def _derivative(p: Polynomial) -> Polynomial:
    return _trim([i * c for i, c in enumerate(p)][1:])


# --- rational functions in one variable -----------------------------------------------------------------------

RationalFunction = Tuple[Polynomial, Polynomial]
"""``N/D`` with D not 0."""


def _reduced(numerator: Polynomial, denominator: Polynomial) -> RationalFunction:
    """``N/D`` without common factors and with a monic denominator."""
    if not numerator:
        return [], [Fraction(1)]
    common = _gcd(numerator, denominator)
    numerator, denominator = _divmod(numerator, common)[0], _divmod(denominator, common)[0]
    lead = denominator[-1]
    return _scaled(numerator, 1 / lead), _scaled(denominator, 1 / lead)


def _nonneg_on_naturals(function: RationalFunction) -> bool:
    """Whether ``N(m)/D(m) ≥ 0`` for all naturals m, proven, for a reduced function whose denominator has one sign
    and no root on the naturals; False if that is not shown."""
    numerator, denominator = function
    for sign in (1, -1):
        if eventually_nonneg([sign * c for c in reversed(denominator)], -1, strict=True) is True:
            return eventually_nonneg([sign * c for c in reversed(numerator)], -1) is True
    return False


def _rational_function(expr: Expr, variable: str) -> Optional[RationalFunction]:
    """``expr`` (rationals, ``variable``, ``+ - * /`` and powers with natural exponents) as a reduced rational
    function in ``variable``, or None for anything else. A subtraction is accepted only if it is never negative on
    the naturals (in ``nat`` arithmetic it would be a monus otherwise)."""
    if isinstance(expr, NatLitExpr):
        return _reduced([Fraction(expr.value)], [Fraction(1)])
    if isinstance(expr, RealLitExpr):
        return _reduced([expr.to_fraction()], [Fraction(1)])
    if isinstance(expr, VarExpr):
        return ([Fraction(0), Fraction(1)], [Fraction(1)]) if expr.var == variable else None
    if not isinstance(expr, BinopExpr):
        return None
    if expr.operator == Binop.POWER:
        base = _rational_function(expr.lhs, variable)
        if base is None or not isinstance(expr.rhs, NatLitExpr):
            return None
        numerator, denominator = [Fraction(1)], [Fraction(1)]
        for _ in range(expr.rhs.value):
            numerator, denominator = _mul(numerator, base[0]), _mul(denominator, base[1])
        return _reduced(numerator, denominator)
    lhs, rhs = _rational_function(expr.lhs, variable), _rational_function(expr.rhs, variable)
    if lhs is None or rhs is None:
        return None
    (a, b), (c, d) = lhs, rhs
    if expr.operator == Binop.PLUS:
        return _reduced(_add(_mul(a, d), _mul(c, b)), _mul(b, d))
    if expr.operator == Binop.TIMES:
        return _reduced(_mul(a, c), _mul(b, d))
    if expr.operator == Binop.DIVIDE:
        return _reduced(_mul(a, d), _mul(b, c)) if c else None
    if expr.operator == Binop.MINUS:
        difference = _reduced(_add(_mul(a, d), _scaled(_mul(c, b), Fraction(-1))), _mul(b, d))
        return difference if _nonneg_on_naturals(difference) else None
    return None


def _divisors(n: int) -> List[int]:
    """The positive divisors of ``n > 0``."""
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return sorted(set(small + [n // d for d in small]))


def _negative_integer_roots(denominator: Polynomial) -> Optional[List[int]]:
    """The values ``a ≥ 1`` with ``D = c·Π (k + a)``, distinct, if D splits so; otherwise None."""
    scale = math.lcm(*(c.denominator for c in denominator))
    integral = [int(c * scale) for c in denominator]
    if integral[0] == 0:
        return None  # a root at 0
    roots: List[int] = []
    rest = list(denominator)
    for a in _divisors(abs(integral[0])):
        if len(rest) > 1 and _value(rest, Fraction(-a)) == 0:
            rest = _divmod(rest, [Fraction(a), Fraction(1)])[0]
            roots.append(a)
    return roots if len(rest) == 1 else None


def simple_fractions(expr: Expr, variable: str) -> Optional[SimpleFractions]:
    """``expr`` as ``α + Σ_i β_i/(k + a_i)`` in ``variable`` k (module docstring): rationals α and β_i ≠ 0, distinct
    naturals ``a_i ≥ 1`` in increasing order; None if ``expr`` reads another name or has another form (a pole at 0
    or at a non-integer, a double or complex pole, a numerator of higher degree than the denominator)."""
    function = _rational_function(expr, variable)
    if function is None:
        return None
    numerator, denominator = function
    if len(numerator) > len(denominator):
        return None
    roots = _negative_integer_roots(denominator)
    if roots is None:
        return None
    constant = numerator[-1] / denominator[-1] if len(numerator) == len(denominator) else Fraction(0)
    remainder = _add(numerator, _scaled(denominator, -constant))
    derivative = _derivative(denominator)
    terms = []
    for a in roots:
        beta = _value(remainder, Fraction(-a)) / _value(derivative, Fraction(-a))  # residue at a simple pole
        if beta != 0:
            terms.append((beta, a))
    return SimpleFractions(constant, tuple(terms))


def is_probability_on_naturals(fractions: SimpleFractions) -> bool:
    """Whether ``α + Σ β/(k + a)`` is in [0, 1] for every natural k, proven: with ``D = Π (k + a) > 0`` on the
    naturals and ``p = N/D``, ``N ≥ 0`` and ``D - N ≥ 0`` are decided by :func:`eventually_nonneg`."""
    denominator: Polynomial = [Fraction(1)]
    for _, a in fractions.terms:
        denominator = _mul(denominator, [Fraction(a), Fraction(1)])
    numerator = _scaled(denominator, fractions.constant)
    for beta, a in fractions.terms:
        numerator = _add(numerator, _scaled(_divmod(denominator, [Fraction(a), Fraction(1)])[0], beta))
    complement = _add(denominator, _scaled(numerator, Fraction(-1)))
    return all(eventually_nonneg(list(reversed(p)), -1) is True for p in (numerator, complement))


def quotient_of_variables(expr: Expr) -> Optional[Tuple[str, str]]:
    """``(x, n)`` if ``expr`` is literally ``x / n`` with two different variables or parameters x and n, else None."""
    if isinstance(expr, BinopExpr) and expr.operator == Binop.DIVIDE and isinstance(expr.lhs, VarExpr) \
            and isinstance(expr.rhs, VarExpr) and expr.lhs.var != expr.rhs.var:
        return expr.lhs.var, expr.rhs.var
    return None


__all__ = ["SimpleFractions", "eventually_nonneg", "is_probability_on_naturals", "quotient_of_variables",
           "simple_fractions"]
