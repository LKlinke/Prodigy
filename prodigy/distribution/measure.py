"""
Measures: non-negative weights on the program states (#572, ``docs/source/design-measure.md`` §4.2).

A :class:`Measure` is the mathematical object: it gives every program state a non-negative weight. The states of a
program, the mass of the runs that violate an observation and the proven bounds of a loop are measures. How the weights
are held is another question. A generating function is one way, the only one there is today: :class:`GFMeasure`.

A :class:`~prodigy.distribution.gf.generating_function.GeneratingFunction` is a formula. It has a closed form, its
coefficients have any sign, and it can be subtracted, solved and rewritten; a candidate for a loop invariant is one. So
two things separate the types: a generating function need not be a measure (its sign), and a measure need not be held as
a generating function (its representation). Code that needs the formula of a measure asks for it with
:func:`function_of`, which says what is not implemented if there is none.

**How a measure comes into being.** Every way is in this module, and ``tests/test_measure_construction.py`` lists the
modules that may use the last two:

* *by definition*: :meth:`GFMeasure.one`, :meth:`GFMeasure.empty` and :meth:`GFMeasure.diagonal`;
* *by a statement* on a measure (:meth:`Measure.assign`, :meth:`Measure.split`, …), whose kernel is non-negative, and by
  the other operations of a measure (``condition``, ``marginal``, …);
* *by a conversion*, which runs a proof and may take time: :meth:`GFMeasure.from_function`,
  :meth:`GFMeasure.from_difference` and :meth:`GFMeasure.from_input` return the measure, or say why there is none
  (:class:`~prodigy.distribution.values.Refuted` with a witness, or
  :class:`~prodigy.distribution.values.Undecided`);
* *by the exact check of* ``linear-program-search``: :meth:`GFMeasure.from_checked_certificate`;
* *by the escape* :func:`as_unproven_measure`, for a function whose sign is undecided. The measure keeps the reason
  (:attr:`Measure.unproven_reason`), every measure computed from it has it too, and no result with a guarantee may
  come from it.

With parameters, "non-negative" means: for every admissible value of the parameters.
"""
from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import Enum
from fractions import Fraction
from typing import (TYPE_CHECKING, AbstractSet, ContextManager, FrozenSet, Iterator, Mapping, Optional, Sequence,
                    Tuple, Type, Union, final)

from prodigy.language import Expr, FunctionCallExpr, NatLitExpr, VarExpr
from prodigy.language.ast.types import Type as LanguageType
from prodigy.language.ast.walk import names_in
from prodigy.language.numeric import compare
from prodigy.distribution.errors import MassAboveOneError, declared_convergence, known_convergent_series
from prodigy.distribution.result import NotRepresentable, Result, operand
from prodigy.distribution.values import (Difference, NegativeCoefficient, PositivityRule, Proven, Refuted, State,
                                         Undecided, Verdict, Weight)

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.distribution.distribution import CommonDistributionsFactory
    from prodigy.distribution.gf.generating_function import GeneratingFunction


class MassKnowledge(Enum):
    """What is known about the mass of a measure (``docs/source/design-measure.md`` §4.7). The masses and expected
    values of a measure of finite mass need no new proof that their sums converge."""

    FINITE = "finite"
    UNKNOWN = "unknown"


class ParameterTypeError(ValueError):
    """Two proofs, or a proof and a program, give the same parameter different types, or one of them has it as a
    variable."""


class Measure(ABC):  # pylint: disable=too-many-public-methods  # the statements and the queries of the language
    """
    A measure on the program states: a non-negative weight for every state, of finite or infinite mass in total. It has
    the statements of the language as methods, each a linear map with a non-negative kernel, and the operations that
    make sense for non-negative weights only (a mass, a probability, conditioning). The instruction handlers, the
    queries and the proof rules take measures and nothing else; a generating function whose sign is not proven goes
    through a program in one place only (:func:`~prodigy.analysis.loops.invariants.exact.candidate.step_of_candidate`).

    The proof rules ask a measure how it compares with another one (:meth:`is_equal`, :meth:`is_less_or_equal`,
    :meth:`remainder`, :meth:`has_mass_at_most`, :meth:`mass_difference`); how the answer is found is a matter of the
    representation. There is no ``-`` and no product: their results need not be measures. An operation on two measures
    that are held in different ways may be not implemented.
    """

    # -- what the measure is ---------------------------------------------------------------------------
    @property
    @abstractmethod
    def proof(self) -> Optional[Proven]:
        """Why the weights are non-negative, if this measure comes straight from a conversion; ``None`` for one made
        by definition or computed from another measure."""

    @property
    @abstractmethod
    def unproven_reason(self) -> Optional[str]:
        """Why it is not proven that this is a measure (:func:`as_unproven_measure`), or ``None`` if it is one."""

    @property
    @abstractmethod
    def mass_knowledge(self) -> MassKnowledge:
        """Whether the mass is known to be finite."""

    @property
    @abstractmethod
    def parameter_types(self) -> Mapping[str, LanguageType]:
        """The types of the parameters for which this was proven to be a measure."""

    @abstractmethod
    def with_parameter_types(self, types: Mapping[str, LanguageType]) -> Measure:
        """This measure in a program whose parameters have ``types``. :class:`ParameterTypeError` if a parameter has
        another type in the proof of this measure."""

    @abstractmethod
    def with_finite_mass(self) -> Measure:
        """This measure, for a caller that knows a reason why the mass is finite (e.g. it lies below the output of a
        program on an input of finite mass)."""

    # -- names -----------------------------------------------------------------------------------------
    @property
    @abstractmethod
    def variables(self) -> FrozenSet[str]:
        """The names of the variables."""

    @property
    @abstractmethod
    def parameters(self) -> FrozenSet[str]:
        """The names of the parameters."""

    @property
    @abstractmethod
    def symbols(self) -> FrozenSet[str]:
        """The names that occur."""

    @abstractmethod
    def with_variables(self, *variables: str) -> Measure:
        """The same weights with the variables ``variables``. :class:`ParameterTypeError` if one of them is a parameter
        of this measure: the weights are non-negative for each of its values, which makes no measure on states that
        have it as a variable."""

    @abstractmethod
    def with_parameters(self, *parameters: str) -> Measure:
        """The same weights with the parameters ``parameters``."""

    @abstractmethod
    def fresh_variable(self, avoid: AbstractSet[str] = frozenset()) -> str:
        """A name that is neither used here nor in ``avoid``."""

    # -- statements ------------------------------------------------------------------------------------
    @abstractmethod
    def zero(self) -> Measure:
        """The zero measure on the same names."""

    @abstractmethod
    def restrict(self, condition: Expr) -> Measure:
        """The states that satisfy ``condition``."""

    @abstractmethod
    def restrict_to(self, state: State) -> Measure:
        """The extensions of ``state``."""

    @abstractmethod
    def split(self, guard: Expr) -> Tuple[Measure, Measure]:
        """The part where ``guard`` holds and the rest; they add up to the whole."""

    @abstractmethod
    def outside(self, guard: Expr) -> Measure:
        """The part where ``guard`` does not hold: the second part of :meth:`split`, on its own."""

    @abstractmethod
    def assign(self, variable: str, value: Expr) -> Measure:
        """``variable := value``."""

    @abstractmethod
    def assign_iid_sum(self, variable: Union[str, VarExpr], sampled: Expr,
                       count: Union[VarExpr, NatLitExpr]) -> Measure:
        """``variable := iid(sampled, count)``."""

    @abstractmethod
    def sample(self, variable: str, call: FunctionCallExpr) -> Measure:
        """``variable := call`` for a distribution of the language."""

    @abstractmethod
    def sample_from(self, variable: str, distribution: Measure) -> Measure:
        """``variable`` drawn from the computed ``distribution``, independently of the state."""

    @abstractmethod
    def eliminate(self, *variables: Union[str, VarExpr]) -> Measure:
        """``variables`` summed out."""

    @abstractmethod
    def weighted(self, probability: Expr) -> Tuple[Measure, Measure]:
        """The two parts of a choice whose ``probability`` may read the state."""

    @abstractmethod
    def mix(self, weight: Weight, other: Measure) -> Measure:
        """``weight * self + (1 - weight) * other`` for a probability ``weight``."""

    @abstractmethod
    def scale(self, weight: Weight) -> Measure:
        """Every weight times ``weight``; ValueError if ``weight`` is a negative number."""

    @abstractmethod
    def scale_by_mass(self, other: Measure) -> Measure:
        """Every weight times the mass of ``other``: the mass of an independent part that ``other`` stands for."""

    @abstractmethod
    def __add__(self, other: Measure) -> Measure:
        """The sum, state by state."""

    @abstractmethod
    def __truediv__(self, divisor: Weight) -> Measure:
        """Every weight divided by ``divisor``; ValueError if ``divisor`` is a negative number."""

    # -- operations of measures ------------------------------------------------------------------------
    @abstractmethod
    def condition(self, violation: Measure) -> Measure:
        """This measure conditioned on the runs that pass every ``observe``, divided by ``1 - violation``.
        :class:`~prodigy.distribution.errors.MassAboveOneError` if ``violation`` is provably more than 1 (the input was
        no sub-probability distribution, or the measures are upper bounds): then ``1 - violation`` is negative and no
        probability of a valid run."""

    @abstractmethod
    def normalized(self) -> Measure:
        """This measure divided by its mass."""

    @abstractmethod
    def marginal(self, *variables: Union[str, VarExpr]) -> Measure:
        """The marginal of ``variables``; the complement of :meth:`eliminate`."""

    @abstractmethod
    def finite_marginal(self, *variables: Union[str, VarExpr], proof: bool = True) -> Measure:
        """The marginal of ``variables``, for code that unfolds it into its states."""

    @abstractmethod
    def finite_values(self, *variables: Union[str, VarExpr]) -> Optional[Measure]:
        """The values of ``variables`` in the support, or ``None`` if they are infinitely many. Only the states are
        meaningful, not the weights."""

    # -- results ---------------------------------------------------------------------------------------
    @abstractmethod
    def mass(self) -> Result:
        """The sum of all weights."""

    @abstractmethod
    def mass_of(self, condition: Union[Expr, str]) -> Result:
        """The mass of the states that satisfy ``condition``."""

    @abstractmethod
    def integral(self, expression: Union[Expr, str]) -> Result:
        """The expected value of ``expression``: the sum of its values, weighted with the measure."""

    @abstractmethod
    def terms(self) -> Iterator[Tuple[Result, State]]:
        """The (weight, state) pairs, each state at most once."""

    @abstractmethod
    def mass_difference(self, other: Measure) -> Result:
        """``|self| - |other|`` for two measures of finite mass; negative if ``other`` has more."""

    # -- questions -------------------------------------------------------------------------------------
    @abstractmethod
    def is_literally_zero(self) -> bool:
        """Whether this is seen to be the zero measure without a proof; ``False`` says nothing."""

    @abstractmethod
    def has_finite_support(self) -> bool:
        """Whether finitely many states have a weight."""

    @abstractmethod
    def has_finite_mass(self) -> Verdict[str]:
        """Whether the mass is finite; runs a proof."""

    @abstractmethod
    def is_zero(self) -> Verdict[State]:
        """Whether every weight is 0."""

    @abstractmethod
    def is_equal(self, other: Measure, *, quick: bool = False) -> Verdict[Difference]:
        """Whether the weights agree. ``quick`` asks only for what is seen at once, for a caller that goes on if the
        answer is undecided; it refutes nothing."""

    @abstractmethod
    def is_less_or_equal(self, other: Measure) -> Verdict[NegativeCoefficient]:
        """Whether no weight is larger than in ``other``: whether ``other`` dominates this measure. The witness of a
        refutation is a state and the negative rest ``other - self`` there."""

    @abstractmethod
    def remainder(self, smaller: Measure) -> Conversion:
        """What is left of this measure without ``smaller``, if ``smaller`` is proven to be dominated by it
        (:meth:`is_less_or_equal`, which this decides); otherwise that verdict."""

    @abstractmethod
    def has_mass_at_most(self, other: Measure) -> Verdict[str]:
        """Whether ``|self| <= |other|``, for two finite masses; undecided if one is not a finite number, or if
        parameters leave it open."""

    @abstractmethod
    def representation_converges(self) -> Verdict[str]:
        """Whether what is decided and computed on the representation holds for the weights: an equation or an order
        that the representation satisfies, and a finite value for the mass. This holds by itself if the weights are
        held one by one; other representations have to prove it."""


@dataclass(frozen=True)
class _Known:
    """What a measure knows about itself beyond its weights. A statement keeps it: it moves finite mass, needs the
    parameter types of its input, and proves nothing about an unproven one."""

    mass: MassKnowledge = MassKnowledge.UNKNOWN
    parameter_types: Mapping[str, LanguageType] = field(default_factory=dict)
    unproven: Optional[str] = None

    def joined(self, other: _Known) -> _Known:
        """What is known about a measure computed from two."""
        if self == other:
            return self
        finite = self.mass is other.mass is MassKnowledge.FINITE
        return _Known(MassKnowledge.FINITE if finite else MassKnowledge.UNKNOWN,
                      _joined_types(self.parameter_types, other.parameter_types),
                      self.unproven if self.unproven is not None else other.unproven)


def _joined_types(first: Mapping[str, LanguageType], second: Mapping[str, LanguageType]) -> Mapping[str, LanguageType]:
    for name in sorted(first.keys() & second.keys()):
        if first[name] != second[name]:
            raise ParameterTypeError(f"The parameter {name} has the type {first[name]} in the proof that the input is "
                                     f"a distribution, and {second[name]} here.")
    return {**first, **second}


_FINITE = _Known(MassKnowledge.FINITE)


@final
class GFMeasure(Measure):  # pylint: disable=too-many-public-methods
    """
    A measure held as a generating function: the weight of a state is its coefficient. A statement applies the method of
    the function with the same contract (:class:`~prodigy.distribution.distribution.Distribution`), and two measures are
    compared by subtracting their functions and deciding the sign or the zero of the difference. An operation with a
    measure that is held in another way is not implemented (:func:`function_of`).

    The constructor checks nothing, so only this module calls it; the module documentation lists the ways to a measure.
    """

    __slots__ = ("_function", "_known", "_proof")

    def __init__(self, function: GeneratingFunction, known: _Known, proof: Optional[Proven] = None) -> None:
        self._function = function
        self._known = known
        self._proof = proof

    # -- by definition ---------------------------------------------------------------------------------
    @classmethod
    def one(cls, factory: Type[CommonDistributionsFactory], *variables: str) -> GFMeasure:
        """Every variable is 0 with probability 1: where a program starts."""
        return cls(factory.one(*variables), _FINITE)

    @classmethod
    def empty(cls, factory: Type[CommonDistributionsFactory], *variables: str) -> GFMeasure:
        """The zero measure on ``variables``: no run has violated an observation."""
        return cls(factory.parse("0", *variables), _FINITE)

    @classmethod
    def diagonal(cls, factory: Type[CommonDistributionsFactory], marks: Mapping[str, str],
                 boolean: AbstractSet[str] = frozenset()) -> GFMeasure:
        """
        The measure with weight 1 in every state in which each mark has the value of its variable, and 0 elsewhere:
        the test distribution of the equivalence check, which stands for every input at once. ``marks`` maps each mark
        to its variable; the variables in ``boolean`` take the values 0 and 1 only. The factor of a variable ``x`` with
        the mark ``s`` is ``1/(1 - s*x)``, or ``1 + s*x`` for a Boolean.
        """
        factors = [f"(1 + {mark}*{variable})" if variable in boolean else f"1/(1 - {mark}*{variable})"
                   for mark, variable in marks.items()]
        known = _FINITE if set(marks.values()) <= boolean else _Known()
        return cls(factory.parse(" * ".join(factors) or "1", *marks.values(), *marks), known)

    # -- by a conversion -------------------------------------------------------------------------------
    @classmethod
    def from_function(cls, function: GeneratingFunction, rule: Optional[PositivityRule] = None) -> Conversion:
        """``function`` as a measure if all its coefficients are proven non-negative. Runs the proof
        ``function.is_non_negative(rule)`` (``rule`` is its optional last rule), which may take time."""
        verdict = function.is_non_negative(rule)
        return cls(function, _Known(), verdict) if isinstance(verdict, Proven) else verdict

    @classmethod
    def from_difference(cls, larger: GeneratingFunction, smaller: GeneratingFunction) -> Conversion:
        """``larger - smaller`` as a measure if ``smaller`` is proven to lie below ``larger`` in every state. Runs the
        proof ``smaller.is_less_or_equal(larger)``, which may take time."""
        verdict = smaller.is_less_or_equal(larger)
        return cls(larger - smaller, _Known(), verdict) if isinstance(verdict, Proven) else verdict

    @classmethod
    def from_input(cls, function: GeneratingFunction, text: str, variables: Sequence[str],
                   parameter_types: Mapping[str, LanguageType]) -> Union[GFMeasure, Refuted[str], Undecided]:
        """``function`` as the input of a program: a measure of finite mass if this is proven
        (:func:`~prodigy.distribution.gf.rules.finite_measure.check_input_expression`) for ``text``, the plain text of
        ``function``, on ``variables``, with parameters of ``parameter_types``. The measure remembers the types."""
        # pylint: disable=import-outside-toplevel  # the rules import the interface of this package
        from prodigy.distribution.gf.rules.finite_measure import check_input_expression
        verdict = check_input_expression(text, variables, parameter_types)
        if not isinstance(verdict, Proven):
            return verdict
        return cls(function, _Known(MassKnowledge.FINITE, dict(parameter_types)), verdict)

    @classmethod
    def from_checked_certificate(cls, function: GeneratingFunction, check: str) -> GFMeasure:
        """The exit part of a certificate of ``linear-program-search`` as a measure of finite mass. The exact checker
        of that strategy (:mod:`prodigy.analysis.loops.invariants.bounds.egcalc`) has proven both on its own
        representation; ``check`` says how. Only that strategy may call this."""
        return cls(function, _FINITE, Proven(check))

    # -- what the measure is ---------------------------------------------------------------------------
    @property
    def generating_function(self) -> GeneratingFunction:
        return self._function

    @property
    def proof(self) -> Optional[Proven]:
        return self._proof

    @property
    def unproven_reason(self) -> Optional[str]:
        return self._known.unproven

    @property
    def mass_knowledge(self) -> MassKnowledge:
        return self._known.mass

    @property
    def parameter_types(self) -> Mapping[str, LanguageType]:
        return self._known.parameter_types

    def with_parameter_types(self, types: Mapping[str, LanguageType]) -> GFMeasure:
        joined = _joined_types(self._known.parameter_types, types)
        return GFMeasure(self._function, replace(self._known, parameter_types=joined), self._proof)

    def with_finite_mass(self) -> GFMeasure:
        return GFMeasure(self._function, replace(self._known, mass=MassKnowledge.FINITE), self._proof)

    def _image(self, function: GeneratingFunction, *others: Measure) -> GFMeasure:
        """``function``, computed from this measure (and ``others``) by a map with a non-negative kernel. Only the
        methods of this class call it."""
        known = self._known
        for other in others:
            known = known.joined(_Known(other.mass_knowledge, other.parameter_types, other.unproven_reason))
        return GFMeasure(function, known)

    def _evaluation(self, *others: Measure) -> ContextManager[None]:
        """The context of a computation that evaluates the function (or its difference to ``others``) at 1. A power
        series with non-negative coefficients and finite mass converges absolutely there (Abel), so it needs no new
        proof of convergence, and neither does the difference of two of them.
        Inside an analysis, :func:`~prodigy.distribution.errors.known_convergent_series` decides instead."""
        finite = all(measure.mass_knowledge is MassKnowledge.FINITE for measure in (self, *others))
        if finite and declared_convergence() is None:
            return known_convergent_series(True)
        return contextlib.nullcontext()

    # -- names -----------------------------------------------------------------------------------------
    @property
    def variables(self) -> FrozenSet[str]:
        return self._function.variables

    @property
    def parameters(self) -> FrozenSet[str]:
        return self._function.parameters

    @property
    def symbols(self) -> FrozenSet[str]:
        return self._function.symbols

    def with_variables(self, *variables: str) -> GFMeasure:
        reused = sorted(self._function.parameters.intersection(variables))
        if reused and self._known.unproven is None:
            raise ParameterTypeError(f"{', '.join(reused)} is a parameter in the proof that this is a measure, and a "
                                     "variable here")
        return self._image(self._function.with_variables(*variables))

    def with_parameters(self, *parameters: str) -> GFMeasure:
        return self._image(self._function.with_parameters(*parameters))

    def fresh_variable(self, avoid: AbstractSet[str] = frozenset()) -> str:
        return self._function.fresh_variable(avoid)

    # -- statements ------------------------------------------------------------------------------------
    def zero(self) -> GFMeasure:
        return GFMeasure(self._function.zero(), replace(self._known, mass=MassKnowledge.FINITE))

    def restrict(self, condition: Expr) -> GFMeasure:
        with self._evaluation():
            return self._image(self._function.restrict(condition))

    def restrict_to(self, state: State) -> GFMeasure:
        return self._image(self._function.restrict_to(state))

    def split(self, guard: Expr) -> Tuple[GFMeasure, GFMeasure]:
        with self._evaluation():
            satisfied, rest = self._function.split(guard)
        return self._image(satisfied), self._image(rest)

    def outside(self, guard: Expr) -> GFMeasure:
        # computed as f - [guard] f, which keeps the other weights as they are
        with self._evaluation():
            return self._image(self._function.outside(guard))

    def assign(self, variable: str, value: Expr) -> GFMeasure:
        with self._evaluation():
            return self._image(self._function.assign(variable, value))

    def assign_iid_sum(self, variable: Union[str, VarExpr], sampled: Expr,
                       count: Union[VarExpr, NatLitExpr]) -> GFMeasure:
        with self._evaluation():
            return self._image(self._function.assign_iid_sum(variable, sampled, count))

    def sample(self, variable: str, call: FunctionCallExpr) -> GFMeasure:
        with self._evaluation():
            return self._image(self._function.sample(variable, call))

    def sample_from(self, variable: str, distribution: Measure) -> GFMeasure:
        with self._evaluation():
            return self._image(self._function.sample_from(variable, distribution), distribution)

    def eliminate(self, *variables: Union[str, VarExpr]) -> GFMeasure:
        with self._evaluation():
            return self._image(self._function.eliminate(*variables))

    def weighted(self, probability: Expr) -> Tuple[GFMeasure, GFMeasure]:
        with self._evaluation():
            chosen, rest = self._function.weighted(probability)
        return self._image(chosen), self._image(rest)

    def mix(self, weight: Weight, other: Measure) -> GFMeasure:
        return self._image(self._function.mix(weight, function_of(other, "a choice")), other)

    def scale(self, weight: Weight) -> GFMeasure:
        self._require_non_negative(weight, "scaled")
        return self._image(self._function.scale(weight))

    def scale_by_mass(self, other: Measure) -> GFMeasure:
        return self._image(self._function.scale(operand(other.mass())), other)

    def __add__(self, other: Measure) -> GFMeasure:
        if not isinstance(other, Measure):
            return NotImplemented
        return self._image(self._function + function_of(other, "a sum"), other)

    def __truediv__(self, divisor: Weight) -> GFMeasure:
        self._require_non_negative(divisor, "divided")
        return self._image(self._function / divisor)

    def _require_non_negative(self, weight: Weight, what: str) -> None:
        """ValueError if ``weight`` is a negative number. An expression in the parameters is non-negative for their
        admissible values, which the callers know and this does not check; and the weights of an unproven measure may
        have any sign, so its parts may as well."""
        if self._known.unproven is not None:
            return
        if isinstance(weight, (int, Fraction)):
            negative = weight < 0
        else:
            negative = not names_in(weight) and compare(weight, NatLitExpr(0)) == -1
        if negative:
            raise ValueError(f"A measure is {what} by a non-negative number, not by {weight}")

    # -- operations of measures ------------------------------------------------------------------------
    def condition(self, violation: Measure) -> GFMeasure:
        proven = self.unproven_reason is None and violation.unproven_reason is None
        if proven and not violation.is_literally_zero() and not violation.symbols:
            violated = violation.mass()
            if not isinstance(violated, NotRepresentable) and compare(violated, NatLitExpr(1)) == 1:
                raise MassAboveOneError(f"The runs that violate an observation have the mass {violation}, more than 1, "
                                        "so the conditional distribution is undefined.")
        return self._image(self._function.condition(function_of(violation, "conditioning")), violation)

    def normalized(self) -> GFMeasure:
        with self._evaluation():
            return self._image(self._function.normalized())

    def marginal(self, *variables: Union[str, VarExpr]) -> GFMeasure:
        with self._evaluation():
            return self._image(self._function.marginal(*variables))

    def finite_marginal(self, *variables: Union[str, VarExpr], proof: bool = True) -> GFMeasure:
        with self._evaluation():
            return self._image(self._function.finite_marginal(*variables, proof=proof))

    def finite_values(self, *variables: Union[str, VarExpr]) -> Optional[GFMeasure]:
        # the coefficients are series in the other variables, which are parameters here: non-negative for the
        # values in [0, 1) that a series in them is evaluated at
        values = self._function.finite_values(*variables)
        return None if values is None else self._image(values)

    # -- results ---------------------------------------------------------------------------------------
    def mass(self) -> Result:
        with self._evaluation():
            return self._function.mass()

    def mass_of(self, condition: Union[Expr, str]) -> Result:
        with self._evaluation():
            return self._function.mass_of(condition)

    def integral(self, expression: Union[Expr, str]) -> Result:
        with self._evaluation():
            return self._function.integral(expression)

    def terms(self) -> Iterator[Tuple[Result, State]]:
        return self._function.terms()

    def __iter__(self) -> Iterator[Tuple[str, State]]:
        """:meth:`terms` with the weights as text of the engine."""
        return iter(self._function)

    def mass_difference(self, other: Measure) -> Result:
        # the value at 1 of the difference: one question to the engine, no arithmetic on masses
        difference = self._function - function_of(other, "a difference of masses")
        with self._evaluation(other):
            return difference.value_at_one()

    # -- questions -------------------------------------------------------------------------------------
    def is_literally_zero(self) -> bool:
        return self._function.is_literally_zero()

    def has_finite_support(self) -> bool:
        return self._function.has_finite_support()

    def has_finite_mass(self) -> Verdict[str]:
        return self._function.has_finite_mass()

    def is_zero(self) -> Verdict[State]:
        return self._function.is_zero()

    def is_equal(self, other: Measure, *, quick: bool = False) -> Verdict[Difference]:
        return self._function.is_equal(function_of(other, "a comparison"), quick=quick)

    def is_less_or_equal(self, other: Measure) -> Verdict[NegativeCoefficient]:
        return self._function.is_less_or_equal(function_of(other, "a comparison"))

    def remainder(self, smaller: Measure) -> Conversion:
        return GFMeasure.from_difference(self._function, function_of(smaller, "a comparison"))

    def has_mass_at_most(self, other: Measure) -> Verdict[str]:
        return self._function.has_mass_at_most(function_of(other, "a comparison of masses"))

    def representation_converges(self) -> Verdict[str]:
        # the criterion and its proof: prodigy.distribution.gf.rules.unit_polydisc
        return self._function.converges_on_unit_polydisc()

    # -- Python ----------------------------------------------------------------------------------------
    def __eq__(self, other: object) -> bool:
        """Structural equality of the functions; :meth:`is_equal` decides whether two measures are the same."""
        return isinstance(other, GFMeasure) and self._function == other.generating_function

    def __hash__(self) -> int:
        return hash(self._function)

    def __str__(self) -> str:
        return str(self._function)

    def __repr__(self) -> str:
        return f"GFMeasure({self._function!s})"


Conversion = Union[Measure, Refuted[NegativeCoefficient], Undecided]
"""The answer of a conversion: the measure, or why there is none."""


def as_unproven_measure(function: GeneratingFunction, reason: str) -> GFMeasure:
    """
    ``function`` where a measure is needed, although its sign is undecided for the ``reason``: the escape for the step
    of a candidate, which runs a loop body on its formula, and for a result that is shown without a guarantee. The
    result, and every measure computed from it, says so (:attr:`Measure.unproven_reason`); the caller gives no guarantee
    for it. ``tests/test_measure_construction.py`` lists the callers.
    """
    return GFMeasure(function, _Known(unproven=reason))


def sign_verdict(conversion: Conversion) -> Verdict[NegativeCoefficient]:
    """The answer of a conversion as the verdict on the sign: the proof of a measure, or why there is none."""
    if not isinstance(conversion, Measure):
        return conversion
    assert conversion.proof is not None, "only a measure that comes straight from a conversion has a proof"
    return conversion.proof


def function_of(value: Union[Measure, GeneratingFunction], operation: str) -> GeneratingFunction:
    """The generating function of a measure, for an ``operation`` that works on the formula; a generating function is
    returned as it is. ``NotImplementedError``, naming the operation, if the measure is held in another way."""
    if isinstance(value, GFMeasure):
        return value.generating_function
    if isinstance(value, Measure):
        raise NotImplementedError(f"{operation[0].upper()}{operation[1:]} is not implemented for a measure that is "
                                  "not held as a generating function")
    return value


__all__ = ["Conversion", "GFMeasure", "MassKnowledge", "Measure", "ParameterTypeError", "as_unproven_measure",
           "function_of", "sign_verdict"]
