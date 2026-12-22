"""
What a measure and a generating function have in common (#572, ``docs/source/design-measure.md`` §4.2): the statements
of the language as methods.

Every statement is a linear map on the coefficients with a non-negative kernel. It is defined for coefficients of any
sign and maps non-negative ones to non-negative ones, so one instruction handler serves both types:

* a :class:`~prodigy.distribution.measure.Measure` is the state of a program (non-negative weights);
* a :class:`~prodigy.distribution.gf.generating_function.GeneratingFunction` is a candidate for a loop invariant, on
  which the check runs the loop body (coefficients of any sign).

:class:`Transformable` is the contract. The handlers are generic in :data:`T`, which is one of the two types: the
distribution and the violation mass of a state always have the same one, and mypy checks each handler for both.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, AbstractSet, FrozenSet, Protocol, Self, Tuple, TypeVar, Union

from prodigy.language import Expr, FunctionCallExpr, NatLitExpr, VarExpr
from prodigy.distribution.values import Difference, NegativeCoefficient, State, Verdict, Weight

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.distribution.gf.generating_function import GeneratingFunction
    from prodigy.distribution.measure import Measure

T = TypeVar("T", "Measure", "GeneratingFunction")
"""A measure or a generating function: what a statement runs on."""


class Transformable(Protocol):  # pylint: disable=too-many-public-methods  # the statements of the language
    """The statements as methods, the same map on coefficients for both types; the contract of each method is in
    :class:`~prodigy.distribution.distribution.Distribution`."""

    # -- names -----------------------------------------------------------------------------------------
    @property
    def variables(self) -> FrozenSet[str]:
        """The names of the variables."""

    @property
    def parameters(self) -> FrozenSet[str]:
        """The names of the parameters."""

    @property
    def symbols(self) -> FrozenSet[str]:
        """The names that occur."""

    def with_variables(self, *variables: str) -> Self:
        """The same coefficients with the variables ``variables``."""

    def with_parameters(self, *parameters: str) -> Self:
        """The same coefficients with the parameters ``parameters``."""

    def fresh_variable(self, avoid: AbstractSet[str] = frozenset()) -> str:
        """A name that is neither used here nor in ``avoid``."""

    # -- statements ------------------------------------------------------------------------------------
    def zero(self) -> Self:
        """Every coefficient 0, on the same names."""

    def restrict(self, condition: Expr) -> Self:
        """The states that satisfy ``condition``."""

    def restrict_to(self, state: State) -> Self:
        """The extensions of ``state``."""

    def split(self, guard: Expr) -> Tuple[Self, Self]:
        """The part where ``guard`` holds and the rest; they add up to the whole."""

    def outside(self, guard: Expr) -> Self:
        """The part where ``guard`` does not hold, computed as a difference."""

    def assign(self, variable: str, value: Expr) -> Self:
        """``variable := value``."""

    def assign_iid_sum(self, variable: Union[str, VarExpr], sampled: Expr, count: Union[VarExpr, NatLitExpr]) -> Self:
        """``variable := iid(sampled, count)``."""

    def sample(self, variable: str, call: FunctionCallExpr) -> Self:
        """``variable := call`` for a distribution of the language."""

    def sample_from(self, variable: str, distribution: Measure) -> Self:
        """``variable`` drawn from the computed ``distribution``."""

    def eliminate(self, *variables: Union[str, VarExpr]) -> Self:
        """``variables`` summed out."""

    def weighted(self, probability: Expr) -> Tuple[Self, Self]:
        """The two parts of a choice whose ``probability`` may read the state."""

    def mix(self, weight: Weight, other: Self) -> Self:
        """``weight * self + (1 - weight) * other``."""

    def scale(self, weight: Weight) -> Self:
        """Every coefficient times ``weight``."""

    def __add__(self, other: Self) -> Self:
        """The sum, coefficient by coefficient."""

    # -- questions -------------------------------------------------------------------------------------
    def is_literally_zero(self) -> bool:
        """Whether the expression is 0 as written."""

    def has_finite_support(self) -> bool:
        """Whether finitely many states have a coefficient."""

    def is_zero(self) -> Verdict[State]:
        """Whether every coefficient is 0."""

    def is_equal(self, other: Self, *, engine_only: bool = False) -> Verdict[Difference]:
        """Whether the coefficients agree."""

    def is_less_or_equal(self, other: Self) -> Verdict[NegativeCoefficient]:
        """Whether no coefficient is larger than in ``other``."""


__all__ = ["T", "Transformable"]
