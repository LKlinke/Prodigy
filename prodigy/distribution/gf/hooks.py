"""
The engine hooks of the generating-function logic (#511, ``docs/source/architecture.md``): CAS operations on an
already planned case. A hook does not branch on the program, does not choose between cases and does not raise
"not implemented" by itself; :class:`~prodigy.distribution.gf.GeneratingFunction` decides.
"""
from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, AbstractSet, cast, Dict, List, Optional, Self, Sequence, Set, Union

import sympy

from prodigy.language import Binop, Expr, VarExpr
from prodigy.distribution.distribution import CommonDistributionsFactory, Distribution
if TYPE_CHECKING:  # pragma: no cover
    from prodigy.distribution.gf.generating_function import GeneratingFunction
from prodigy.distribution.result import Result
from prodigy.distribution.values import State


class PGFHooks(Distribution, CommonDistributionsFactory):
    """The operations that every engine of generating functions implements."""

    def _pgf(self) -> GeneratingFunction:
        """This object with the type of the whole logic: the layers of
        :class:`~prodigy.distribution.gf.generating_function.GeneratingFunction` are only instantiated through it."""
        return cast("GeneratingFunction", self)

    @abstractmethod
    def _series_expression(self) -> sympy.Expr:
        """
        The generating function as a SymPy expression, for the shared coefficient-sign checks (a default from
        the engine text is :meth:`prodigy.distribution.gf.base.PGFBase._series_expression`).
        """

    @abstractmethod
    def _value_at_one(self) -> str:
        """Engine hook: the closed form at 1 as engine text, without a convergence proof."""

    @abstractmethod
    def _mass_result(self) -> Result:
        """Engine hook of :meth:`mass`: the closed form at 1 as a result, without a convergence proof."""

    @abstractmethod
    def _non_negative_at_one(self) -> Optional[bool]:
        """Engine hook of :meth:`has_mass_at_most`: whether the closed form at 1 is non-negative, decided exactly
        (True, False), or None if the engine cannot decide it exactly (no numerical estimate). The caller has
        established that the value at 1 is the mass."""

    @abstractmethod
    def _parameter_solutions(self, parameters: Sequence[str]) -> List[Dict[str, str]]:
        """Engine hook of :meth:`parameter_proposals`: the solver's solutions in ``parameters`` (engine text) that make
        this function zero, unfiltered; ``NotImplementedError`` with the reason if the engine cannot solve the
        equations."""

    @abstractmethod
    def _substitute_parameters(self, values: Dict[str, str], parameters: AbstractSet[str]) -> GeneratingFunction:
        """Engine hook of :meth:`substitute_parameters`: this function with each parameter of ``values`` replaced by
        its value (engine text; no value mentions a replaced parameter), whose parameters are ``parameters``."""

    @abstractmethod
    def _normalize(self) -> GeneratingFunction:
        """Engine hook of :meth:`normalized`: divides by the closed form at 1, without a convergence proof."""

    @abstractmethod
    def _sympy_expression(self) -> sympy.Expr:
        """This generating function as a SymPy expression (for exact computations in SymPy)."""

    @abstractmethod
    def _from_sympy_expression(self, expression: sympy.Expr) -> GeneratingFunction:
        """A distribution of this engine with the variables and parameters of `self` from a SymPy
        expression."""

    @abstractmethod
    def _exhaustive_search(self, condition: Expr) -> GeneratingFunction:
        """
        Given that `self` is finite, iterates over `self` and returns the sum of all terms where
        the condition holds.
        """

    @abstractmethod
    def _restrict_relation(self, variable: str, relation: Binop, bound: int) -> GeneratingFunction:
        """
        The terms in which `variable` equals `bound` (`relation` is `Binop.EQ`), is at most `bound`
        (`Binop.LEQ`), greater than `bound` (`Binop.GT`) or at least `bound` (`Binop.GEQ`), for a natural number
        `bound`; `<` and the comparisons with other constants are normalised to these four by
        :meth:`~prodigy.distribution.gf.filtering.PGFFiltering._filter_constant` (#511, P4d; #614).
        """

    @abstractmethod
    def _restrict_residue(self, variable: str, modulus: str) -> Sequence[GeneratingFunction]:
        """
        Creates a list of subdistributions where at list index i, the `variable` is congruent i modulo `modulus`.
        """

    @abstractmethod
    def _find_symbols(self, expr: str) -> Set[str]:
        "Returns a set of all free symbols in the given expression."

    @abstractmethod
    def _update_var(self, updated_var: str,
                    assign_var: str | int) -> GeneratingFunction:
        """
        Applies the update `updated_var = assign_var` to this distribution.
        `assign_var` may be a variable or integer literal.
        """

    @abstractmethod
    def _update_sum(self, temp_var: str, first_summand: str | int,
                    second_summand: str | int) -> GeneratingFunction:
        """
        Applies the expression `temp_var = fist_summand + second_summand` to this distribution.
        """

    @abstractmethod
    def _update_scaled(self, temp_var: str, variable: str, factor: int) -> GeneratingFunction:
        """
        Engine hook of the update ``temp_var := variable * factor`` for a variable and a natural number: the
        substitution of ``variable`` by ``variable * temp_var^factor`` (exact on every distribution).
        """

    @abstractmethod
    def _termwise(self, binop: Binop, temp_var: str, left: str, right: str) -> Optional[GeneratingFunction]:
        """
        Engine hook of :meth:`~prodigy.distribution.gf.updating.PGFUpdating._binary_by_cases` on a finite
        distribution: ``temp_var := left binop right`` (``*``, ``/``, ``%``, ``**``; operands are variables or
        natural numbers) term by term, with :func:`~prodigy.distribution.gf.updating.binary_value` for the
        value of each term. None if the engine has no term-by-term operation for ``binop``; then the shared
        logic fixes the operands' values one by one. Raises the errors of ``binary_value``.
        """

    @abstractmethod
    def _update_subtraction(self, temp_var: str, sub_from: str | int,
                            sub: str | int) -> GeneratingFunction:
        """
        Applies the expression `temp_var = sub_from - sub` to this distribution, where the
        difference is never negative on the support (the caller ensures this, see
        :meth:`_update_monus`).
        """

    @abstractmethod
    def _compose_iid(self, sample: GeneratingFunction, count: Union[str, int], variable: str) -> GeneratingFunction:
        """
        Engine hook of :meth:`assign_iid_sum`: ``variable`` becomes the sum of ``count`` independent copies of
        ``sample`` (a generating function in ``variable`` of mass 1). With ``count`` a natural number ``n``:
        ``variable`` summed out, times ``sample^n``; with ``count == variable``: ``variable`` substituted by
        ``sample(variable)``; with another variable ``count``: ``variable`` summed out, then ``count`` substituted
        by ``count * sample(variable)``. The variables are those of this distribution (``sample`` may contain other
        variables of the state); its parameters gain those of ``sample``.
        """

    @abstractmethod
    def _keep(self, *variables: Union[str, VarExpr]) -> GeneratingFunction:
        """Engine hook of :meth:`marginal`: the closed form at 1 in every variable except `variables`, without a
        convergence proof."""

    @abstractmethod
    def _eliminate(self, *variables: Union[str, VarExpr]) -> GeneratingFunction:
        """Engine hook of :meth:`eliminate`: the closed form at 1 in `variables`, without a convergence proof."""

    @abstractmethod
    def _with_names(self, variables: AbstractSet[str], parameters: AbstractSet[str]) -> Self:
        """Engine hook of :meth:`with_variables` and :meth:`with_parameters`: the same generating function with
        exactly these (disjoint) variables and parameters."""

    @abstractmethod
    def _add(self, other: Self) -> GeneratingFunction:
        """Engine hook of the sum of two functions of this engine (``+``, :meth:`mix`); the names are compatible."""

    @abstractmethod
    def _subtract(self, other: Self) -> GeneratingFunction:
        """Engine hook of the difference of two functions of this engine (``-``, :meth:`split`, :meth:`condition`)."""

    @abstractmethod
    def _multiply(self, other: Self) -> GeneratingFunction:
        """Engine hook of the product of two functions of this engine (:meth:`times`, :meth:`scale`)."""

    @abstractmethod
    def _divide(self, other: Self) -> GeneratingFunction:
        """Engine hook of the quotient of two functions of this engine (:meth:`condition`, a scaling by ``1/c``)."""

    @abstractmethod
    def _integral_from_zero(self, variable: str) -> GeneratingFunction:
        """
        Engine hook of :meth:`~prodigy.distribution.distribution.Distribution.weighted` and of the state-dependent
        :meth:`~prodigy.distribution.distribution.Distribution.sample` (#611): this function J as an integrand, and
        the power series ``∫_0^variable J`` as a closed form, certified by the engine (its derivative in
        ``variable`` is J, its value at ``variable = 0`` is 0, and it is analytic at the origin). Raises
        ``NotImplementedError`` with the reason if the engine finds no certified integral; the caller names the
        construct and the integrand.
        """

    @abstractmethod
    def _euler_operator(self, variable: str) -> GeneratingFunction:
        """Engine hook of :meth:`~prodigy.distribution.distribution.Distribution.weighted` for a probability ``x/n``:
        ``variable·∂/∂variable`` of this function (exact; ``NotImplementedError`` with the reason if the engine
        cannot differentiate)."""

    @abstractmethod
    def _substitute_scaled(self, variable: str, factor: str) -> GeneratingFunction:
        """Engine hook of the state-dependent :meth:`~prodigy.distribution.distribution.Distribution.sample` of
        ``unif(0, n)``: this function with ``variable`` replaced by ``variable·factor``, for a variable ``factor`` of
        this function (exact; ``NotImplementedError`` with the reason if the engine cannot substitute)."""

    # The operations of the interface that return a distribution, with the type of the engines: the shared logic
    # applies the hooks above to their results.

    @abstractmethod
    def copy(self) -> GeneratingFunction:
        """ Returns a full copy of itself."""

    @abstractmethod
    def restrict(self, condition: Expr) -> GeneratingFunction:
        """ Filters the distribution such that only the parts which satisfy the `condition` are left."""

    @abstractmethod
    def restrict_to(self, state: State) -> GeneratingFunction:
        """The distribution restricted to the extensions of `state` (see :meth:`Distribution.restrict_to`)."""

    @abstractmethod
    def assign(self, variable: str, value: Expr, approximate: str | float | None = None) -> GeneratingFunction:
        """The distribution after ``variable := value`` (see :meth:`Distribution.assign`)."""

    @abstractmethod
    def marginal(self, *variables: Union[str, VarExpr]) -> GeneratingFunction:
        """The marginal distribution (see :meth:`Distribution.marginal`)."""

    @abstractmethod
    def eliminate(self, *variables: Union[str, VarExpr]) -> GeneratingFunction:
        """The distribution without `variables` (see :meth:`Distribution.eliminate`)."""

    @abstractmethod
    def finite_marginal(self, *variables: Union[str, VarExpr], proof: bool = True) -> GeneratingFunction:
        """The marginal for a case split (see :meth:`Distribution.finite_marginal`)."""

    @abstractmethod
    def finite_values(self, *variables: Union[str, VarExpr]) -> Optional[GeneratingFunction]:
        """The values of `variables` in the support (see :meth:`Distribution.finite_values`)."""

    @abstractmethod
    def _partial_sums_in(self, variable: str, probability_mass: str | float) -> GeneratingFunction:
        """The series in `variable` up to `probability_mass` (see :meth:`Distribution._partial_sums_in`)."""

    @classmethod
    @abstractmethod
    def from_expression(cls, expression: Expr, *variables: str) -> GeneratingFunction:
        """The function that ``expression`` writes (see :meth:`Distribution.from_expression`)."""

    @staticmethod
    @abstractmethod
    def parse(expression: Union[str, Expr], *variables: Union[str, VarExpr],
              **kwargs: Optional[bool]) -> GeneratingFunction:
        """ A distribution of this engine represented by the expression."""


def as_pgf(dist: Distribution) -> PGFHooks:
    """`dist` as a generating function, for the rules that compute on its closed form; every engine is one."""
    if not isinstance(dist, PGFHooks):
        raise TypeError(f"{type(dist).__name__} is not a generating function")
    return dist
