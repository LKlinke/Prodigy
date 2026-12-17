"""
The values of the :class:`~prodigy.distribution.distribution.Distribution` interface (#511): states, the kind of
a marginal, the parameters of the common distributions and the verdict of a comparison.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from fractions import Fraction
from typing import (ClassVar, Dict, Generic, ItemsView, Iterable, Iterator, List, NamedTuple, NoReturn, Optional,
                    Protocol, Self, Tuple, TypeAlias, TypeVar, Union, final)

import sympy

from prodigy.language import Expr, ExprClass, NatLitExpr, RealLitExpr, Unop, UnopExpr


def canonical_order(items: Iterable[Tuple[str, State]]) -> List[Tuple[str, State]]:
    """
    The (probability, state) pairs of a finite distribution in the order in which every engine iterates
    them (#361): by the sum of the values, then by the values of the variables in the order of their names
    (the graded lexicographic order). The order depends only on the states, not on how an engine stores
    the terms.
    """
    def key(item: Tuple[str, State]) -> Tuple[int, Tuple[int, ...]]:
        values = tuple(value for _, value in sorted(item[1].items()))
        return sum(values), values
    return sorted(items, key=key)


class MarginalType(Enum):
    """ Specifies the type of marginalization. """
    INCLUDE = auto()
    EXCLUDE = auto()


DistributionParam = Union[str, Expr]


Weight = Union[int, Fraction, Expr]
"""A factor of :meth:`~prodigy.distribution.distribution.Distribution.scale` and the weight of
:meth:`~prodigy.distribution.distribution.Distribution.mix` (#572, design-measure.md §4.2): a number, or an expression
of the language in the parameters. No text and no floats: exact results never contain floats (decision 33)."""


def weight_expression(weight: Weight) -> Expr:
    """``weight`` as an expression of the language: a number as a literal (``3``, ``3/4``, ``-(1/2)``), an expression
    as it is. TypeError for anything else, e.g. text or a float."""
    if isinstance(weight, ExprClass):
        return weight
    if isinstance(weight, bool) or not isinstance(weight, (int, Fraction)):
        raise TypeError(f"A weight is a number or an expression of the language, not {type(weight).__name__} "
                        f"{weight!r}.")
    value = Fraction(weight)
    magnitude = abs(value)
    literal: Expr = NatLitExpr(magnitude.numerator) if magnitude.denominator == 1 else RealLitExpr(magnitude)
    return UnopExpr(Unop.MINUS, literal) if value < 0 else literal


Value = Union[int, sympy.Expr]
"""The value of an expression in a state (:meth:`Distribution.evaluate`): an engine's number (GiNaC's) or a
SymPy number or expression."""


@dataclass
class State:
    """Describes a state of a distribution, i.e., an assignment of variables to values"""

    valuations: Dict[str, int] = field(default_factory=dict)
    """The variable assignment of this state"""

    def __iter__(self) -> Iterator[str]:
        return self.valuations.__iter__()

    def __getitem__(self, item: str) -> int:
        return self.valuations.__getitem__(item)

    def __setitem__(self, key: str, value: int) -> None:
        self.valuations.__setitem__(key, value)

    def __str__(self) -> str:
        return self.valuations.__str__()

    def __hash__(self) -> int:
        # Order-independent, consistent with __eq__. A state must not change while it is used as a key.
        return hash(frozenset(self.valuations.items()))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, dict):
            return self.valuations == other
        if isinstance(other, State):
            return self.valuations == other.valuations
        return False

    def items(self) -> ItemsView[str, int]:
        """Provides a view on all (variable, value) pairs"""
        return self.valuations.items()

    def to_monomial(self) -> str:
        """
        Provides a string representation of this state in the form of a polynomial. If the state is empty, returns an
        empty string.

        For example, the variable assignment `{x: 3, y: 6}` gives rise to the string `x^3*y^6`.
        """
        if self.valuations:
            result = "*"
            addends = []
            for variable, value in self.valuations.items():
                addends.append(f"{variable}^{value}")
            return result.join(addends)
        return ""

    def copy(self) -> State:
        return State(valuations=self.valuations.copy())

    def extend(self, other: State) -> State:
        res = self.copy()
        for var, val in other.items():
            if var not in res.valuations:
                res[var] = val
            else:
                raise ValueError(f"Variable {var} already has a value")
        return res



W_co = TypeVar("W_co", covariant=True)


class _Verdict:
    """The common base of the three verdicts :class:`Proven`, :class:`Refuted` and :class:`Undecided` (#572,
    ``docs/source/design-measure.md`` §4.8). A verdict has no truth value: ``if verdict:``, ``not verdict`` and
    ``verdict and other`` raise ``TypeError``, because reading "undecided" as "no" (or as "yes") is a soundness
    bug. Read a verdict with ``match`` or with :attr:`proven`, :attr:`refuted` and :attr:`undecided`."""

    __slots__ = ()

    proven: ClassVar[bool]
    refuted: ClassVar[bool]
    undecided: ClassVar[bool]
    reason: str

    def __bool__(self) -> NoReturn:
        raise TypeError("a verdict is three-valued and has no truth value: use .proven, .refuted, .undecided or "
                        "match (case Proven(), case Refuted(witness=w), case Undecided(reason=r))")

    def because(self, more: str) -> Self:
        """The same verdict with ``more`` added to its reason."""
        return self.with_reason(f"{self.reason} {more}")

    def with_reason(self, reason: str) -> Self:
        """The same verdict (and witness) with the reason ``reason``."""
        raise NotImplementedError  # pragma: no cover  # each verdict class implements it


@final
@dataclass(frozen=True)
class Proven(_Verdict):
    """The property was proven; ``reason`` says how, in a sentence for the person who reads the result."""

    reason: str
    proven: ClassVar[bool] = True
    refuted: ClassVar[bool] = False
    undecided: ClassVar[bool] = False

    def with_reason(self, reason: str) -> Proven:
        return Proven(reason)


@final
@dataclass(frozen=True)
class Refuted(_Verdict, Generic[W_co]):
    """The opposite of the property was proven; ``witness`` is the evidence a reader can check (a state with a
    negative coefficient, a state where two measures differ, the argument why a series diverges), and ``reason``
    says how it was found. A refutation without a witness is undecided, so the witness is required."""

    reason: str
    witness: W_co
    proven: ClassVar[bool] = False
    refuted: ClassVar[bool] = True
    undecided: ClassVar[bool] = False

    def __post_init__(self) -> None:
        if self.witness is None:
            raise ValueError(f"a refutation needs a witness: {self.reason}")

    def with_reason(self, reason: str) -> Refuted[W_co]:
        return Refuted(reason, self.witness)


@final
@dataclass(frozen=True)
class Undecided(_Verdict):
    """Neither the property nor its opposite was proven; ``reason`` says why (which rule gave up, which construct
    is not implemented)."""

    reason: str
    proven: ClassVar[bool] = False
    refuted: ClassVar[bool] = False
    undecided: ClassVar[bool] = True

    def with_reason(self, reason: str) -> Undecided:
        return Undecided(reason)


Verdict = Union[Proven, Refuted[W_co], Undecided]
"""A three-valued decision with its reason (#572): :class:`Proven`, :class:`Refuted` with a witness of type ``W_co``, or
:class:`Undecided`. Read it with ``match`` or with ``.proven``, ``.refuted`` and ``.undecided``; it has no truth
value. The class methods ``Verdict.proven(…)``, ``Verdict.refuted(…)`` and ``Verdict.undecided(…)`` before v0.7.0 are
the constructors ``Proven(…)``, ``Refuted(…)`` and ``Undecided(…)``."""


@dataclass(frozen=True)
class Difference:
    """The witness of a refuted equality (:meth:`~prodigy.distribution.distribution.Distribution.is_equal`): the
    ``argument`` why the two functions differ (e.g. their difference cancels to a non-zero rational function), and,
    where one is known, a ``state`` whose coefficients differ."""

    argument: str
    state: Optional[Dict[str, int]] = None


@dataclass(frozen=True)
class NegativeCoefficient:
    """The witness of a refuted ``nonneg``: the ``state`` (variable to value) whose ``coefficient`` is proven
    negative, or, for a rule that refutes without computing a coefficient, only its ``argument``."""

    argument: str
    state: Optional[Dict[str, int]] = None
    coefficient: Optional[str] = None


NonnegVerdict: TypeAlias = Verdict[NegativeCoefficient]
"""The verdict of ``nonneg`` and ``leq`` (:mod:`prodigy.distribution.gf.rules.obligations`)."""


class MassVerdict(NamedTuple):
    """The verdict of ``finite_mass`` (:mod:`prodigy.distribution.gf.rules.obligations`) and the mass, which is set
    only when the verdict is proven. A refutation's witness is the argument why the series diverges at 1."""

    verdict: Verdict[str]
    value: Optional[sympy.Expr] = None


class PositivityRule(Protocol):  # pylint: disable=too-few-public-methods
    """A rule that decides whether a function has a power series with non-negative coefficients
    (:mod:`prodigy.distribution.gf.rules.positivity`): True, False or None (undecided)."""

    def is_positive(self, f: Union[str, sympy.Expr]) -> Optional[bool]:
        ...
