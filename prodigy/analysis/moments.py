"""
The variance and the covariance of a distribution (#572, PR 8): derived queries, composed of the interface
(:meth:`~prodigy.distribution.distribution.Distribution.integral`,
:meth:`~prodigy.distribution.distribution.Distribution.mass`) and the arithmetic of results
(:mod:`prodigy.analysis.values`). They are no methods of the distribution: each is a formula in expected values, so
they live in the analysis, where the queries of a program (``Var[x]``) and, later, nested inference (``Var[d]`` of a
``dist`` value) can share them.

``label`` is the query as the program writes it (``Var[x]``, ``Cov[x, y]``); the messages start with it.
"""
from __future__ import annotations

from prodigy.analysis.values import difference, exact_and_float, is_non_finite, product, provably_equal
from prodigy.distribution import Distribution
from prodigy.distribution.errors import NonFiniteMarginalError
from prodigy.distribution.result import Result
from prodigy.language import Binop, BinopExpr, Expr, ExprClass, NatLitExpr, RealLitExpr
from prodigy.language.numeric import is_infinity


def variance(dist: Distribution, expression: Expr, label: str) -> Result:
    """``Var[e] = Ex[e * e] - Ex[e]^2`` (:func:`covariance` of ``e`` with itself); ``∞`` for an integrable ``e``
    with an infinite second moment."""
    return _spread(dist, expression, expression, label)


def covariance(dist: Distribution, first: Expr, second: Expr, label: str) -> Result:
    """
    ``Cov[a, b] = Ex[a * b] - Ex[a] * Ex[b]``, each ``Ex`` an exact derivative of the generating function. The
    distribution must have mass 1, provably (NotImplementedError otherwise: the moments of a sub-distribution, after
    an error, ``observe`` or non-termination, are not normalised), and the expected values of the operands must be
    finite (NonFiniteMarginalError).
    """
    return _spread(dist, first, second, label)


def _spread(dist: Distribution, first: Expr, second: Expr, label: str) -> Result:
    mass = dist.mass()
    if not provably_equal(mass, NatLitExpr(1)):
        raise NotImplementedError(
            f"{label} needs a distribution of mass 1, but the mass is {exact_and_float(mass)[0]} "
            "(an error, `observe` or non-termination removed some). Use Ex[…] for unnormalised moments.")
    same = first is second
    mean_first = dist.integral(first)
    mean_second = mean_first if same else dist.integral(second)
    mixed = dist.integral(BinopExpr(Binop.TIMES, first, second))
    for mean in [mean_first] if same else [mean_first, mean_second]:
        if is_non_finite(mean):
            raise NonFiniteMarginalError(
                f"{label} is undefined: the expected value of an operand is {exact_and_float(mean)[0]}.")
    if is_non_finite(mixed, infinity=True):
        raise NonFiniteMarginalError(f"{label} is undefined: a moment is not a number.")
    if isinstance(mixed, ExprClass) and is_infinity(mixed):
        if not same:
            raise NonFiniteMarginalError(f"{label} is undefined: the expected value of the product is infinite.")
        return RealLitExpr.infinity()  # an integrable variable with an infinite second moment
    return difference(mixed, product(mean_first, mean_second))
