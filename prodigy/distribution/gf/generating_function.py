"""
The class :class:`GeneratingFunction`: the shared logic of all engines of generating functions (#511), called
``PGF`` until v0.7.0 (#572; the old name warns until v0.8.0).
"""
from __future__ import annotations

from typing import Self, Sequence, Union

from prodigy.distribution.values import DistributionParam
from prodigy.distribution.gf.sampling import sampling_pgf
from prodigy.distribution.gf.updating import PGFUpdating
from prodigy.language import VarExpr
from prodigy.language.engine_text import engine_text_of
from prodigy.util.deprecation import module_getattr

ABSTRACT_MESSAGE = ("GeneratingFunction is the abstract type of signed generating functions and has no instances of "
                    "its own: build one with a backend, e.g. SympyGF(\"x/2\", \"x\") or "
                    "SympyGF.from_expr(\"x/2\", \"x\")")
"""Why ``GeneratingFunction(…)`` raises :class:`TypeError` (#572, design-measure.md §7.2)."""


class GeneratingFunction(PGFUpdating):  # pylint: disable=abstract-method  # the engines implement the hooks
    """
    A generating function: the shared logic of all engines; an engine (a backend, :class:`SympyGF` or
    :class:`GinacGF`) adds the CAS hooks. Its coefficients may have any sign; a probability generating function is
    one with non-negative coefficients.

    The factory of the common distributions (:class:`~prodigy.distribution.distribution.CommonDistributionsFactory`)
    is the engine class itself (decided in #511, e.g. ``SympyGF.geometric("x", "1/2")``): each distribution is
    built from the shared table :func:`~prodigy.distribution.gf.sampling.sampling_pgf` through the engine's
    :meth:`from_expr`, so all engines validate the parameters alike.

    The class itself has no instances: ``GeneratingFunction("x/2", "x")`` raises :class:`TypeError` naming
    ``SympyGF`` (the name was the alias of ``SympyGF`` until v0.7.0, #572).
    """

    def __new__(cls, *args: object, **kwargs: object) -> Self:
        del args, kwargs  # the backend's __init__ takes them
        if cls is GeneratingFunction:
            raise TypeError(ABSTRACT_MESSAGE)
        return super().__new__(cls)

    @classmethod
    def _sampling(cls, function: str, var: Union[str, VarExpr],
                  parameters: Sequence[DistributionParam]) -> GeneratingFunction:
        sample = sampling_pgf(function, parameters, engine_text_of(var))
        return cls.from_expr(sample.text, engine_text_of(var), closed=True, finite=sample.finite)

    @classmethod
    def geometric(cls, var: Union[str, VarExpr], p: DistributionParam) -> GeneratingFunction:
        return cls._sampling("geometric", var, [p])

    @classmethod
    def uniform(cls, var: Union[str, VarExpr], lower: DistributionParam,
                upper: DistributionParam) -> GeneratingFunction:
        return cls._sampling("unif", var, [lower, upper])

    @classmethod
    def bernoulli(cls, var: Union[str, VarExpr], p: DistributionParam) -> GeneratingFunction:
        return cls._sampling("bernoulli", var, [p])

    @classmethod
    def poisson(cls, var: Union[str, VarExpr], lam: DistributionParam) -> GeneratingFunction:
        return cls._sampling("poisson", var, [lam])

    @classmethod
    def log(cls, var: Union[str, VarExpr], p: DistributionParam) -> GeneratingFunction:
        return cls._sampling("logdist", var, [p])

    @classmethod
    def binomial(cls, var: Union[str, VarExpr], n: DistributionParam, p: DistributionParam) -> GeneratingFunction:
        return cls._sampling("binomial", var, [n, p])

    @classmethod
    def negative_binomial(cls, var: Union[str, VarExpr], r: DistributionParam,
                          p: DistributionParam) -> GeneratingFunction:
        return cls._sampling("negative_binomial", var, [r, p])


__all__ = ["GeneratingFunction"]

__getattr__ = module_getattr(__name__, {"PGF": "GeneratingFunction"}, since="v0.7.0", until="v0.8.0")
