"""
The :class:`Distribution` interface and the :class:`CommonDistributionsFactory` (#511). The values, errors and
generating-function helpers that this module defined before are re-exported until the end of v0.7.0.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import (AbstractSet, Dict, FrozenSet, Generator, Iterator, List, Mapping, Optional, Self, Tuple, Type,
                    Union, assert_never)

from prodigy.language import Expr, FunctionCallExpr, NatLitExpr, VarExpr
from prodigy.language.engine_text import engine_text_of
from prodigy.language.normal_form import is_zero
from prodigy.distribution.result import INFINITY_SPELLINGS, NotRepresentable, Result, infinity
from prodigy.distribution.errors import (NonFiniteMarginalError, NotAnIntegerError, UndecidedComparisonError,
                                         ZeroDivisorError, known_convergent_series)
from prodigy.distribution.values import (DistributionParam, Difference, NegativeCoefficient,
                                         NonnegVerdict, PositivityRule, Proven, Refuted, State, Undecided, Value,
                                         Verdict, Weight, canonical_order)
# re-exported from their new modules until the end of v0.7.0 (#511)
from prodigy.distribution.terms import constant_value

# Spellings of non-finite values (nan, infinity, complex infinity, unevaluated limits) in the engines'
# string forms; a program variable or parameter of the same name is not one of them
_NON_FINITE_NAMES = frozenset({"nan", "NaN", "zoo", "oo", "inf", "Inf", "infinity", "Infinity",
                               "ComplexInfinity", "UnsignedInfinity", "Limit"})


Operand = Union["Distribution", Weight]
"""The other operand of the arithmetic of distributions (design-measure.md §4.9): a distribution of the same engine,
or a weight (a number or an expression in the parameters) for ``*`` and ``/``. Text and floats are no operands since
v0.7.0 (#572, decision 33): ``d * "p"`` is ``d * VarExpr("p")`` or ``d * parse_ppy_expr("p")``."""


StrictOrderWitness = Union[NegativeCoefficient, Proven]
"""The witness of a refuted ``a < b``: a state where ``a <= b`` fails, or the proof that ``a`` and ``b`` are equal."""



class Distribution(ABC):  # pylint: disable=too-many-public-methods  # the semantic interface of all engines
    """
    The semantic interface of a distribution (#511, ``docs/source/architecture.md``): the operations of the
    semantics (restrict, assign, marginal, probabilities, expectations, normalisation, approximation and the
    comparisons). It does not mention generating functions; their shared logic is
    :class:`prodigy.distribution.gf.GeneratingFunction`, and the engines implement it.
    """

    # declared to be a non-negative measure with finite mass (:meth:`declare_finite_measure`, #398)
    _declared_finite_measure: bool = False

    def declare_finite_measure(self) -> Distribution:
        """
        Declares that this object is a power series with non-negative coefficients and finite mass, e.g. an
        output of :func:`~prodigy.analysis.session.compute_discrete_distribution` (from a validated input), and
        returns it. Its evaluations at 1 (:meth:`marginal`, :meth:`mass`, :meth:`mass_of`, :meth:`integral`) then
        skip the convergence proof, as inside an analysis (:func:`known_convergent_series`). The declaration belongs
        to this object only: distributions computed from it are not declared.
        """
        self._declared_finite_measure = True
        return self

    @staticmethod
    @abstractmethod
    def factory() -> Type[CommonDistributionsFactory]:
        """Returns a factory for this subclass of distribution"""

    @abstractmethod
    def __add__(self, other: Distribution) -> Distribution:
        """ The addition of two distributions. """

    @abstractmethod
    def __sub__(self, other: Distribution) -> Distribution:
        """ The subtraction of two distributions. """

    @abstractmethod
    def __mul__(self, other: Operand) -> Distribution:
        """:meth:`times` for a distribution, :meth:`scale` for a weight."""

    @abstractmethod
    def __rmul__(self, other: Weight) -> Distribution:
        """:meth:`scale`: ``c * f`` is ``f * c``."""

    @abstractmethod
    def __truediv__(self, other: Weight) -> Distribution:
        """:meth:`scale` by ``1 / other`` for a weight; a distribution is not divided by a function (TypeError, see
        :meth:`condition`)."""

    # ====== Equality and order (#572, docs/source/design-measure.md §4.8, §4.9 and §5.1) ======

    @abstractmethod
    def __eq__(self, other: object) -> bool:
        """
        Structural equality: the same engine, the same variables and parameters and the identical canonical
        expression. It never raises and agrees with :meth:`__hash__`, so distributions work as dict keys, in sets and
        with ``in``. Two different forms of one function are not ``==``; semantic equality is :meth:`is_equal`.
        """

    @abstractmethod
    def __hash__(self) -> int:
        """The hash of the structure that :meth:`__eq__` compares; a distribution must not change while it is a key."""

    @abstractmethod
    def _provably_equal(self, other: object) -> bool:
        """
        Engine hook of :meth:`is_equal` and :meth:`is_zero`: True only if the engine proves ``self`` and ``other``
        equal as functions with its own means (cancellation on SymPy, its canonical form on GiNaC); False means "not
        shown equal". This was ``==`` before v0.7.0.
        """

    @abstractmethod
    def is_equal(self, other: object, *, engine_only: bool = False) -> Verdict[Difference]:
        """
        Semantic equality, three-valued: proven if ``self`` and ``other`` are provably the same function; refuted if
        they provably differ (e.g. their difference is a non-zero rational function with rational coefficients),
        with the argument as the :class:`~prodigy.distribution.values.Difference`; undecided otherwise.

        The default proves equality with :meth:`_provably_equal` and otherwise decides on the string forms with
        SymPy's exact cancellation (:func:`prodigy.distribution.gf.rules.equality.decide_equal_strings`).

        ``engine_only=True`` is the cheap, incomplete form of the same question: only the engine's own comparison
        (:meth:`_provably_equal`, which ``==`` was before v0.7.0) is asked, so the verdict is proven or undecided, never
        refuted, and no SymPy fallback runs. It is for checks in iterations whose "not shown equal" only means "go on",
        such as the fixed-point stop of the iteration of ``lower_bound_by_iteration``
        (:func:`prodigy.analysis.loops.rules.lower_bound_by_iteration._fixed_point`): a proof there is as sound as the
        full check's, and a missed one costs an iteration, whereas the fallback costs a SymPy cancellation in every
        step.
        """

    def _engine_text(self) -> str:
        """
        The engine's expression as text that its ``parse`` reads back, independent of the printing flags
        (``str`` of a SymPy generating function is LaTeX while ``latex_output`` is active, #445).
        """
        return engine_text_of(self)

    @abstractmethod
    def is_less_or_equal(self, other: Distribution) -> NonnegVerdict:
        """
        Three-valued ``self ⪯ other`` (every coefficient of ``other - self`` is non-negative), with the reason (how it
        was decided; the caller names the two sides) and, for a refutation, a state whose coefficient in
        ``other - self`` is proven negative; see :func:`prodigy.distribution.gf.rules.obligations.leq`. Written
        ``self <= other`` or ``other >= self``.

        :raises TypeError: if `other` is of another engine or has other variables or parameters.
        """

    @abstractmethod
    def is_non_negative(self, rule: Optional[PositivityRule] = None) -> NonnegVerdict:
        """
        Three-valued: every coefficient of the generating function is non-negative (a refutation carries a state
        with a negative coefficient, or the argument of the rule that refuted it); ``rule`` is the positivity rule
        configured as the candidate filter of the synthesis. See
        :func:`prodigy.distribution.gf.rules.obligations.decide_nonneg`.
        """

    @abstractmethod
    def has_finite_mass(self) -> Verdict[str]:
        """
        Three-valued: the generating function, whose coefficients the caller has proven non-negative, has finite
        mass; a refutation's witness is the argument why the series diverges at 1. Only the verdict: the value is
        :meth:`mass`, once the verdict is proven. See
        :func:`prodigy.distribution.gf.rules.obligations.decide_finite_mass`.
        """

    @abstractmethod
    def converges_on_unit_polydisc(self) -> Verdict[str]:
        """
        Three-valued: the power series of the generating function, whose coefficients the caller has proven
        non-negative, converges on the *open* unit polydisc ``{|x_i| < 1}`` (criterion (A) of the series identity,
        #276; :mod:`prodigy.distribution.gf.rules.unit_polydisc`). A pole at 1 is allowed (infinite mass). Refuted
        only with a pole of the diagonal in ``(0, 1)``.
        """

    @abstractmethod
    def has_mass_at_most(self, other: Distribution) -> Verdict[str]:
        """
        Three-valued ``|self| <= |other|``: the total masses (values at 1), unlike the coefficient-wise
        :meth:`is_less_or_equal`. Undecided unless both masses are finite numbers and the sign of
        ``|other| - |self|`` is decided exactly (no numerical estimate); a refutation's witness says that the value at
        1 of ``other - self`` is negative.

        :raises TypeError: if `other` is of another engine or has other variables or parameters.
        """

    @abstractmethod
    def parameter_proposals(self, other: Distribution) -> List[Dict[str, Result]]:
        """
        Values of the parameters of `self` that the engine's solver proposes for ``self = other``: each a mapping
        from parameter names to results in these parameters only, not all zero. Proposals are no proofs (the
        solver may miss solutions or return spurious ones); the caller decides each one with an exact check.

        :raises TypeError: if `other` is of another engine.
        :raises NotImplementedError: with the reason, if the engine cannot solve the equations.
        """

    @abstractmethod
    def substitute_parameters(self, values: Mapping[str, Result]) -> Self:
        """
        `self` with its parameters replaced by `values` (results in the parameters); the names that remain are the
        parameters of the result.

        :raises NotImplementedError: if a value mentions a parameter that is replaced too (no simultaneous
            substitution) or is not representable.
        """

    def __le__(self, other: Distribution) -> NonnegVerdict:
        """``self <= other`` is :meth:`is_less_or_equal`: a verdict, because distributions are only partially
        ordered. A sort, ``min`` or ``max`` over distributions therefore raises ``TypeError``."""
        return self.is_less_or_equal(other)

    def __ge__(self, other: Distribution) -> NonnegVerdict:
        """``self >= other`` is ``other <= self``."""
        return other.is_less_or_equal(self)

    def __lt__(self, other: Distribution) -> Verdict[StrictOrderWitness]:
        """
        ``self < other``: ``self <= other`` and not equal. Proven if both parts are proven; refuted if ``self <=
        other`` is refuted (its :class:`~prodigy.distribution.values.NegativeCoefficient` is the witness) or
        equality is proven (the proof of equality is the witness); undecided otherwise.
        """
        less_equal = self.is_less_or_equal(other)
        if not less_equal.proven:
            return less_equal
        equal = self.is_equal(other)
        match equal:
            case Proven():
                return Refuted(f"{less_equal.reason}, but they are equal: {equal.reason}", equal)
            case Refuted():
                return Proven(f"{less_equal.reason}, and they differ: {equal.reason}")
            case Undecided():
                return Undecided(f"{less_equal.reason}, but equality is not decided: {equal.reason}")
            case _:
                assert_never(equal)

    def __gt__(self, other: Distribution) -> Verdict[StrictOrderWitness]:
        """``self > other`` is ``other < self``."""
        return other.__lt__(self)

    @abstractmethod
    def __str__(self) -> str:
        """ The string representation of a distribution. """

    @abstractmethod
    def __iter__(self) -> Iterator[Tuple[str, State]]:
        """
        Returns an iterator that iterates over the (probability, state) pairs of the distribution.

        Contract (all engines, #444): each state occurs at most once, with its full coefficient (the sum of
        all terms of the generating function with this monomial, also when the coefficient contains
        parameters, e.g. `1-p` for x = 0 in `p*x + (1-p)`). A finite distribution yields no state whose
        coefficient is zero; an infinite one may (it enumerates the monomials). Callers (case splits,
        filters, the result tables) take the yielded probability as Pr[state] and may rely on this.

        A finite distribution yields its states in the order of :func:`canonical_order` on all engines
        (#361); GiNaC's order of terms changed between runs (#418).
        """

    @abstractmethod
    def copy(self) -> Distribution:
        """ Returns a full copy of itself."""

    def _native_coefficients(self, variable: str) -> Optional[Iterator[str]]:
        """
        Engine hook of :func:`prodigy.distribution.gf.coefficient_stream.marginal_stream` (#405): the
        coefficients Pr[variable = 0], Pr[variable = 1], ... of this univariate distribution with infinite
        support, computed by the engine itself one at a time, or None (the default), in which case the shared
        logic expands the generating function as a SymPy expression.
        """
        # pylint: disable=unused-argument
        return None

    @abstractmethod
    def mass_of(self, condition: Union[Expr, str]) -> Result:
        """
        The mass of the states that satisfy `condition` (``Pr[condition]``), as an expression of the language.

        :param condition: The condition, as an AST or in the ``.ppy`` syntax.
        """

    @abstractmethod
    def _query_marginal(self, expression: Expr, error: NotImplementedError) -> Distribution:
        """
        The marginal of the variables of `expression` for a query (`Pr`, `Ex`) that could not be computed on
        this distribution with `error`: the query only depends on these variables, and on the marginal
        e.g. `x < y` may be computable when it is not on the joint distribution (x and y independent,
        but dependent given another variable, as after `z := x - y`). Raises `error` if the marginal has
        all variables of this distribution or is not a finite measure.
        """

    @abstractmethod
    def mass(self) -> Result:
        """
        The probability mass of the distribution, the closed form at 1, as an expression of the language. Outside
        an analysis (:func:`known_convergent_series`), raises `NonFiniteMarginalError` if it is not proven that
        this value is the sum of the series (#398).
        """

    @abstractmethod
    def value_at_one(self) -> Result:
        """
        The value of the closed form at 1, the sum of the coefficients where the series converges there (also for
        coefficients of any sign); for a measure it is :meth:`mass`.
        """

    @abstractmethod
    def integral(self, expression: Union[Expr, str]) -> Result:
        """
        The expected value of `expression`, ``Σ_σ μ(σ)·expression(σ)``, as an expression of the language. Floor
        divisions and subtractions of natural numbers (truncated at 0) are computed into fresh variables first,
        exactly as an assignment of them (:meth:`_without_computed_terms`), so every engine gives the same value and
        no engine simplifies `n - 7 + 7` to `n` before the subtraction is truncated.

        The moments are derivatives of the closed form at 1. Outside an analysis
        (:func:`known_convergent_series`), raises `NonFiniteMarginalError` if it is not proven that the
        series converges there (#398); then the derivatives of the closed form are those of the series.
        """

    @abstractmethod
    def to_expression(self) -> Result:
        """The closed form as an expression of the language, as the engine holds it (not simplified)."""

    @abstractmethod
    def canonical(self) -> Self:
        """
        This function in the engine's canonical form: one fraction with expanded numerator and denominator and no
        common factor. Only the output uses it, right before printing (:mod:`prodigy.distribution.printing`).
        """

    @classmethod
    @abstractmethod
    def from_expression(cls, expression: Expr, *variables: str) -> Self:
        """
        A result (or any arithmetic expression of the language) as a function of this engine in ``variables``
        (every other name is a parameter), without going through text of another engine.
        """

    def constant(self, value: Result) -> Self:
        """
        The result ``value`` (a number, or an expression in the parameters) as a function of this engine on the
        variables of this one, to compute with it (``error + violated.constant(part.mass())``). A result that the
        language cannot write cannot go back into an engine: then NotImplementedError names its construct.
        """
        if isinstance(value, NotRepresentable):
            raise NotImplementedError(f"Computing with a value that is {value} is not implemented.")
        return self.from_expression(value, *self.variables)

    # ====== The linear maps of the semantics (#572, PR 8, docs/source/design-measure.md §4.2 and §4.9) ======
    # Each is a linear map on the coefficients; the handlers of the statements call only these and the operators.

    @abstractmethod
    def zero(self) -> Distribution:
        """The zero function on the variables and parameters of this one: every coefficient 0 (``scale(0)``). It is
        the result of ``abort``, the error of a program without ``observe``, and the start of a sum."""

    @abstractmethod
    def scale(self, weight: Weight) -> Distribution:
        """
        Every coefficient multiplied by ``weight`` (``f * weight``): a number, or an expression in the parameters;
        ValueError if it contains a variable of this function (a factor that depends on the state is no scaling).
        ``weight`` must be non-negative for a measure; it is not checked here (#572, PR 11, ``Measure``).
        """

    @abstractmethod
    def mix(self, weight: Weight, other: Distribution) -> Distribution:
        """
        The probabilistic choice ``weight * self + (1 - weight) * other`` (``{self} [weight] {other}``), coefficient by
        coefficient. ``weight`` is a probability in the parameters (see :meth:`scale`); it is not checked here.
        """

    @abstractmethod
    def split(self, guard: Expr) -> Tuple[Distribution, Distribution]:
        """
        The part that satisfies ``guard`` and the rest: ``([guard] f, f - [guard] f)``, so that the two add up to this
        function (the branches of ``if`` and ``observe``). The rest has the coefficients of the states where
        ``guard`` does not hold.
        """

    @abstractmethod
    def times(self, other: Distribution) -> Distribution:
        """The product of two functions of the same engine (``f * g``): the distribution of independent variables when
        their variables are disjoint, e.g. a marginal times the distribution of a sampled variable."""

    @abstractmethod
    def weighted(self, probability: Expr) -> Tuple[Distribution, Distribution]:
        """
        The two parts ``(σ ↦ p(σ)·f(σ), σ ↦ (1 - p(σ))·f(σ))`` of this function for a ``probability`` p that may read
        its variables (the branches of the choice ``{...} [p] {...}``); they add up to this function. p must be a
        probability in every state of the support: otherwise :class:`~prodigy.distribution.errors.NotAProbabilityError`
        names a state as the witness. Computed by a case split over the values of the variables in p if they take
        finitely many values, and as an operator on the generating function for ``α + Σ β/(k + a)`` in one variable
        and for ``x/n`` (:mod:`prodigy.language.expression_forms`); ``NotImplementedError`` otherwise.
        """

    @abstractmethod
    def sample(self, variable: str, call: FunctionCallExpr) -> Distribution:
        """
        ``variable := call`` for a distribution of the language (``geometric(1/2)``, ``iid(bernoulli(p), n)``,
        ``sample_pgf(G, x)``): ``variable`` is summed out and the distribution of ``call`` is multiplied in (``iid``
        sums ``n`` independent samples). ValueError names an argument outside the range of its distribution
        (``bernoulli(3/2)``). Arguments may read variables of this function (``bernoulli(1/k)``): then by a case split
        over their values, ``bernoulli(p)`` as :meth:`weighted`, and ``unif(0, n)`` for infinitely many values of n by
        an operator on the generating function. Whether a generating function given to ``sample_pgf`` or ``iid`` is a
        probability generating function is :meth:`is_probability_generating_function`.
        """

    @classmethod
    @abstractmethod
    def is_probability_generating_function(cls, function: Expr, variables: Tuple[str, ...],
                                           natural_parameters: Tuple[str, ...] = ()) -> Verdict[str]:
        """
        Whether the closed form ``function`` is a probability generating function in ``variables``: a power series
        at 0 with non-negative coefficients and mass 1 (#424), the condition on the argument ``G`` of
        ``sample_pgf(G, x)`` and ``iid(G, n)``. Every other name is a parameter, ``natural_parameters`` those of type
        ``nat``. Refuted with the reason as witness (e.g. a mass other than 1), or undecided with the reason.
        """

    @abstractmethod
    def condition(self, violation: Distribution) -> Distribution:
        """
        This function conditioned on the runs that pass every ``observe``: divided by ``1 - violation``, where
        ``violation`` is the probability of violating an observation (a number, or a function of the second-order
        variables, then the division is by that function). Raises
        :class:`~prodigy.distribution.errors.ZeroConditioningError` if both this function and ``1 - violation`` are
        provably 0, or if this function is provably 0 and the mass of ``1 - violation`` is not shown to be positive
        (#248): the conditional distribution is undefined then.
        """

    def terms(self) -> Iterator[Tuple[Result, State]]:
        """The (coefficient, state) pairs of :meth:`__iter__`, the coefficients as results."""
        for text, state in self:
            yield self.read_result(text), state

    def read_result(self, text: str) -> Result:
        """A value in engine text (a coefficient or mass that this engine, or the shared logic, wrote), as a
        result with the names of this function. The engines' spellings of infinity (``Infinity``, ``oo``, …) are
        ``∞``, never a name."""
        stripped = text.strip()
        if stripped in INFINITY_SPELLINGS:
            return infinity()
        if stripped.startswith("-") and stripped[1:].strip() in INFINITY_SPELLINGS:
            return infinity(positive=False)
        return self.result_of_text(text, self.variables | self.parameters)

    @classmethod
    @abstractmethod
    def result_of_text(cls, text: str, names: AbstractSet[str] = frozenset()) -> Result:
        """
        Engine hook: a value in engine text, read by this engine and converted into a result. ``names`` are the
        program's names (``pi`` is not representable where it is one of them).
        """

    @abstractmethod
    def normalized(self) -> Distribution:
        """
        Normalizes the probability mass of the distribution: divides by the closed form at 1. Outside an
        analysis (:func:`known_convergent_series`), raises `NonFiniteMarginalError` if it is not proven that
        this value is the sum of the series (#427).
        """

    @property
    @abstractmethod
    def variables(self) -> FrozenSet[str]:
        """The names of the variables of this distribution."""

    @property
    @abstractmethod
    def parameters(self) -> FrozenSet[str]:
        """The names of the parameters of this distribution."""

    @abstractmethod
    def restrict_to(self, state: State) -> Distribution:
        """
        Filters the distribution such that only the specified state is left. If the state does not contain
        assignments for all variables of the distribution, the resulting distribution contains all extensions of the
        state.
        """

    @abstractmethod
    def restrict(self, condition: Expr) -> Distribution:
        """ Filters the distribution such that only the parts which satisfy the `condition` are left."""

    @abstractmethod
    def _without_computed_terms(self, expression: Expr) -> Tuple[Distribution, Expr, List[str]]:
        """
        Replaces every floor division `e // q` and every subtraction `a - b` of natural-number
        expressions (monus) in `expression` by its value: a literal if the term is constant, else a
        fresh variable `t` with the update `t := term` applied to this distribution. So guards and
        queries (`Pr[...]`, `Ex[...]`) evaluate these terms exactly as an assignment does, on every
        engine, and no engine simplifies e.g. `(n - 7) + 7` to `n` before the subtraction is
        truncated. Returns the extended distribution, the expression without these terms and the
        fresh variables (each a function of the state, so they can be marginalised out afterwards).
        """

    @abstractmethod
    def coefficientwise_product(self, other: Distribution) -> Distribution:
        """
        Computes the Hadamard product of the distributions, i.e., the point-wise product of the probabilities.
        """

    @property
    @abstractmethod
    def symbols(self) -> FrozenSet[str]:
        """The names that occur in this distribution (a subset of ``variables | parameters``)."""

    @staticmethod
    @abstractmethod
    def value_in(expression: str, state: State) -> Value:
        """ Evaluates the expression in a given state. """

    @classmethod
    @abstractmethod
    def holds_in(cls, condition: Expr, state: State) -> bool:
        """Evaluates whether the condition holds in the specified state."""

    @abstractmethod
    def is_literally_zero(self) -> bool:
        """Whether the engine's expression is literally 0 (no proof that another form is 0, see :meth:`is_zero`)."""

    def is_zero(self) -> Verdict[State]:
        """
        Whether this is provably the zero measure: :meth:`is_literally_zero`, or equal to it by the engine's proof of
        equality (:meth:`_provably_equal`). Proven or undecided ("not shown zero"); it does not search for a state
        with a non-zero coefficient, so it never refutes.

        A case split over :meth:`finite_values` may meet a value whose coefficient is zero but not
        simplified to 0; an update that fails on such a part (e.g. a divisor 0 in a state that does
        not occur) is skipped instead of raising (#256).
        """
        try:
            if self.is_literally_zero():
                return Proven("the expression is 0")
            if self._provably_equal(self.zero()):
                return Proven("the expression is provably 0")
        except ValueError as error:
            return Undecided(f"not shown zero: {error}")
        return Undecided("not shown zero")

    @abstractmethod
    def has_finite_support(self) -> bool:
        """Whether the distribution has finite support (a polynomial)."""

    @abstractmethod
    def assign(self, variable: str, value: Expr, approximate: str | float | None = None) -> Distribution:
        """ The distribution after the assignment ``variable := value``.

            Subtraction is truncated at 0 (monus, `a - b = max(a - b, 0)`) in every intermediate result, e.g.
            `(n - 7) + 7` is 7 for `n = 5` (see :meth:`_update_monus`).

            Some operations are illegal and will cause this function to raise an error. These operations include
            division that may cause a variable to have a value that is not an integer, and certain operations on
            infinite generating functions if the variables involved have an infinite marginal (such as multiplication
            of two variables) and approximation is disabled.

            Every intermediate result that depends on a variable must be a natural number. A constant that is not a
            natural number may therefore only be a factor or a divisor: `p/q * e` is evaluated as `(p * e) / q` and
            is subject to the same divisibility check as a division, which is exact for infinite marginals of rational
            generating functions as well. Any other use, such as `x + 1/2`, raises an error.

            The `approximate` parameter is used to determine up to which precision unilateral approximation should be
            performed if an update is not possible on infinite distributions.

            Parameters are not allowed in `value`.
        """

    @abstractmethod
    def finite_values(self, *variables: Union[str, VarExpr]) -> Optional[Distribution]:
        """
        The values of `variables` in the support of this measure as a finite distribution over
        `variables` (each of its states is such a value), or None if the variables take infinitely
        many values (or finiteness is not decided).

        Unlike :meth:`marginal`, this sums nothing out: the other variables stay symbols (parameters)
        in the coefficients, so it is defined for measures with infinite mass as well (#249). The
        coefficient of a value of `variables` is a power series in the other variables, which is zero
        if and only if no state of the measure has this value (for signed measures as well). The
        coefficients are therefore not probabilities; only the states are meaningful. A coefficient
        that the engine does not simplify to zero adds a state without mass, which is harmless for a
        case split over the states.
        """

    @abstractmethod
    def fresh_variable(self, avoid: AbstractSet[str] = frozenset()) -> str:
        """
        Returns a str that is the name of neither an existing variable nor an existing
        parameter of this distribution nor contained in `avoid`.
        """

    @abstractmethod
    def assign_iid_sum(self, variable: Union[str, VarExpr], sampled: Expr,
                       count: Union[VarExpr, NatLitExpr]) -> Distribution:
        """
        The distribution after `variable := iid(sampled, count)`, the sum of `count` independent samples of `sampled`.

        The old value of `variable` is summed out (set to 1), or, if `count` is `variable`, composed with the
        generating function of `sampled`, which converges where the series in `variable` converges
        absolutely at 1. Outside an analysis (:func:`known_convergent_series`), raises `NonFiniteMarginalError`
        if this is not proven (#427).
        """

    @abstractmethod
    def marginal(self, *variables: Union[str, VarExpr]) -> Distribution:
        """
        The marginal distribution of the given variables: every other variable is summed out. The complement is
        :meth:`eliminate`.

        Outside an analysis (:func:`known_convergent_series`), raises `NonFiniteMarginalError` if it is
        not proven that the closed form at 1 in the summed-out variables is the sum of the series (#398).

        :param variables: A list of variables for which the marginal distribution should be computed. If this list is
            empty or contains symbols that are not known variables of this distribution, this function will raise an
            exception.

        :return: The marginal distribution.
        """

    @abstractmethod
    def eliminate(self, *variables: Union[str, VarExpr]) -> Distribution:
        """
        The distribution of the other variables: the given ones are summed out. Same conditions and errors as
        :meth:`marginal`, but all variables may be given (none, if there are none): the result is then the total,
        a function without variables. NotImplementedError if the language cannot write that total.
        """

    @abstractmethod
    def finite_marginal(self, *variables: Union[str, VarExpr], proof: bool = True) -> Distribution:
        """
        The marginal of `variables` for code that unfolds it into its states,
        e.g. a filter or update that does a case split over the values of these variables.

        Raises `NonFiniteMarginalError` if the marginal is not a finite measure (infinite mass, see
        :class:`NonFiniteMarginalError`): then its terms do not tell which values the variables take,
        and unfolding it would give a wrong result (#242). With `proof` (the default), also if it is
        not proven that the closed form is the sum of the series (#393); without, only a non-finite
        value is detected, for callers that use the marginal only to choose their error.
        """

    def has_infinite_value(self) -> bool:
        """
        Whether this function contains a non-finite value (`nan`, ∞, complex infinity) or an
        unevaluated limit. Engines override this with a check on their expression; this default scans
        the string form (program variables and parameters are never taken for such a value).
        """
        tokens = set(re.findall(r"[A-Za-z_]\w*", engine_text_of(self)))
        names = self.variables | self.parameters
        return "∞" in engine_text_of(self) or bool((tokens & _NON_FINITE_NAMES) - names)

    @abstractmethod
    def with_variables(self, *variables: str) -> Self:
        """
        The distribution with the variables `variables`; the receiver is not changed.

        The same on all engines (#361): every name that occurs in the generating function stays a
        variable or a parameter. A parameter named in `variables` becomes a variable. A variable that
        is not named becomes a parameter if it occurs, and is dropped otherwise. No variables at all is
        allowed (the marginal that sums out every variable has none).
        """

    @abstractmethod
    def with_parameters(self, *parameters: str) -> Self:
        """
        The distribution with the parameters `parameters`; the receiver is not changed.

        The same on all engines (#361): raises `ValueError` if a name is a variable. A parameter
        that is not named becomes a variable if it occurs, and is dropped otherwise.
        """

    @abstractmethod
    def partial_sums(
            self,
            threshold: Union[str, int]) -> Generator[Distribution, None, None]:
        """
        The partial sums of the series until their probability mass reaches `threshold`, a number in engine text
        (might not terminate for a threshold equal to the mass of an infinite distribution). A count of states is
        refused (`TypeError`), see :meth:`~prodigy.distribution.gf.base.PGFBase.approximate`.

        :param threshold: The probability mass to reach.

        :return: The approximated (truncated) probability distributions, one more state each.
        """

    @abstractmethod
    def _partial_sums_in(self, variable: str, probability_mass: str | float) -> Distribution:
        """
        Approximates the distribution in one variable via its series expansion, up until the specified probability
        mass is reached.
        """

    def some_state(self) -> Tuple[State, Result]:
        """A state of this distribution whose coefficient is not shown to be 0, and its coefficient."""
        for coefficient, state in self.terms():
            if isinstance(coefficient, NotRepresentable) or not is_zero(coefficient):
                return state, coefficient

        raise ValueError("There is no state with probability > 0")


class CommonDistributionsFactory(ABC):
    """ Abstract Factory Class implementing a Factory for common distributions."""

    @staticmethod
    @abstractmethod
    def geometric(var: Union[str, VarExpr],
                  p: DistributionParam) -> Distribution:
        """ A geometric distribution with success probability `p`, i.e., `p + p*(1-p)*x + p*(1-p)^2*x^2 + ...`."""

    @staticmethod
    @abstractmethod
    def uniform(var: Union[str, VarExpr], lower: DistributionParam,
                upper: DistributionParam) -> Distribution:
        """ A uniform distribution with bounds [`lower`,`upper`]."""

    @staticmethod
    @abstractmethod
    def bernoulli(var: Union[str, VarExpr],
                  p: DistributionParam) -> Distribution:
        """ A bernoulli distribution with parameter `p`."""

    @staticmethod
    @abstractmethod
    def poisson(var: Union[str, VarExpr],
                lam: DistributionParam) -> Distribution:
        """ A poisson distribution with parameter `lam`."""

    @staticmethod
    @abstractmethod
    def log(var: Union[str, VarExpr], p: DistributionParam) -> Distribution:
        """ A logarithmic distribution with parameter `p`."""

    @staticmethod
    @abstractmethod
    def binomial(var: Union[str, VarExpr], n: DistributionParam,
                 p: DistributionParam) -> Distribution:
        """ A binomial distribution with parameters `n` and `p`."""

    @staticmethod
    @abstractmethod
    def negative_binomial(var: Union[str, VarExpr], r: DistributionParam,
                          p: DistributionParam) -> Distribution:
        """ A negative binomial distribution: the number of failures before the `r`-th success with success
        probability `p`, i.e., `(p / (1 - (1-p)*x))^r`. It is the sum of `r` independent samples of
        :meth:`geometric` with parameter `p`."""

    @staticmethod
    @abstractmethod
    def one(*variables: Union[str, VarExpr]) -> Distribution:
        """ A distribution where all variables are initialized with 0."""

    @staticmethod
    @abstractmethod
    def parse(expression: Union[str, Expr], *variables: Union[str, VarExpr],
              **kwargs: Optional[bool]) -> Distribution:
        """The function on ``variables`` that ``expression`` (engine text, or an expression of the language) writes;
        every other name is a parameter."""

    @classmethod
    @abstractmethod
    def from_expression(cls, expression: Expr, *variables: str) -> Distribution:
        """The function that the expression of the language ``expression`` (a result, or a closed form printed in
        ``.ppy``) writes, on ``variables`` (:meth:`Distribution.from_expression`)."""


__all__ = ["CommonDistributionsFactory", "Distribution", "DistributionParam", "NonFiniteMarginalError",
           "NotAnIntegerError", "Operand", "State", "StrictOrderWitness", "UndecidedComparisonError", "Value",
           "ZeroDivisorError", "canonical_order", "constant_value", "known_convergent_series"]
