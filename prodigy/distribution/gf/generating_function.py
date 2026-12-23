"""
The class :class:`GeneratingFunction`: the shared logic of all engines of generating functions (#511), called
``PGF`` until v0.7.0 (#572).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Self, Sequence, Tuple, Union

from prodigy.distribution.values import DistributionParam, Verdict
from prodigy.distribution.gf.rules.finite_measure import check_probability_generating_function
from prodigy.distribution.gf.sampling import check_arguments, sampling_pgf
from prodigy.distribution.gf.weighting import WeightingGF, sampling_arguments
from prodigy.distribution.measure import function_of
from prodigy.distribution.state_parts import expression_variables
from prodigy.language import Expr, FunctionCallExpr, NatLitExpr, VarExpr
from prodigy.language.engine_text import engine_text_of

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.distribution.measure import Measure

ABSTRACT_MESSAGE = ("GeneratingFunction is the abstract type of signed generating functions and has no instances of "
                    "its own: build one with a backend, e.g. SympyGF(\"x/2\", \"x\") or "
                    "SympyGF.parse(\"x/2\", \"x\")")
"""Why ``GeneratingFunction(…)`` raises :class:`TypeError` (#572, design-measure.md §7.2)."""


# pylint: disable-next=abstract-method,too-many-ancestors  # the engines implement the hooks; one class per layer
class GeneratingFunction(WeightingGF):
    """
    A generating function: the shared logic of all engines; an engine (a backend, :class:`SympyGF` or
    :class:`GinacGF`) adds the CAS hooks. Its coefficients may have any sign; a probability generating function is
    one with non-negative coefficients.

    The factory of the common distributions (:class:`~prodigy.distribution.distribution.CommonDistributionsFactory`)
    is the engine class itself (decided in #511, e.g. ``SympyGF.geometric("x", "1/2")``): each distribution is
    built from the shared table :func:`~prodigy.distribution.gf.sampling.sampling_pgf` through the engine's
    :meth:`parse`, so all engines validate the parameters alike.

    The class itself has no instances: ``GeneratingFunction("x/2", "x")`` raises :class:`TypeError` naming
    ``SympyGF`` (the name was the alias of ``SympyGF`` until v0.7.0, #572).
    """

    def __new__(cls, *args: object, **kwargs: object) -> Self:
        del args, kwargs  # the backend's __init__ takes them
        if cls is GeneratingFunction:
            raise TypeError(ABSTRACT_MESSAGE)
        return super().__new__(cls)

    def sample(self, variable: str, call: FunctionCallExpr) -> GeneratingFunction:
        variables = expression_variables(sampling_arguments(call)) & self.variables
        if variables:
            return self._sampled_state_dependent(variable, call, variables)
        check_arguments(call)
        function = call.function
        if function == "iid":
            dist, count = call.params[0]
            # the type checker only admits a program variable or a natural number as count
            if not isinstance(count, (VarExpr, NatLitExpr)):
                raise ValueError(f"The number of samples in {call} must be a program variable or a natural number, "
                                 f"got {count}.")
            return self.assign_iid_sum(variable, dist, count)
        if function == "sample_pgf":
            generating_function, pgf_variable = call.params[0]
            # the type checker only admits sampling in the assigned variable
            if pgf_variable != VarExpr(variable):
                raise ValueError(f"{call} samples a generating function in {pgf_variable}, but only sampling in the "
                                 f"assigned variable {variable} is supported.")
            return self._independent_draw(variable, self.parse(generating_function, variable))
        return self._independent_draw(variable, self._sampling(function, variable, call.params[0]))

    def sample_from(self, variable: str, distribution: Measure) -> GeneratingFunction:
        return self._independent_draw(variable, function_of(distribution, "a draw from a computed distribution"))

    def _independent_draw(self, variable: str, distribution: GeneratingFunction) -> GeneratingFunction:
        """:meth:`sample_from` for the generating function of the distribution."""
        if distribution.variables != {variable}:
            raise ValueError(f"A distribution of {variable} has the variable {variable} only, not "
                             f"{{{', '.join(sorted(distribution.variables))}}}.")
        rest = self._summed_out(variable) if variable in self.variables else self
        return rest.times(distribution)

    @classmethod
    def is_probability_generating_function(cls, function: Expr, variables: Tuple[str, ...],
                                           natural_parameters: Tuple[str, ...] = ()) -> Verdict[str]:
        return check_probability_generating_function(engine_text_of(function), variables, natural_parameters)

    @classmethod
    def _sampling(cls, function: str, var: Union[str, VarExpr],
                  parameters: Sequence[DistributionParam]) -> GeneratingFunction:
        sample = sampling_pgf(function, parameters, engine_text_of(var))
        return cls.parse(sample.text, engine_text_of(var), closed=True, finite=sample.finite)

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
