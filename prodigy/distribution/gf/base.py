"""
The shared logic of generating functions, first layer (#511): names, comparisons, probability mass, supports,
marginals and the convergence proofs of every evaluation at 1.
"""
from __future__ import annotations

import contextlib
from fractions import Fraction
import operator
from typing import (TYPE_CHECKING, AbstractSet, cast, ContextManager, Dict, FrozenSet, Generator, List, Mapping,
                    Optional, Self, Set, Tuple, Union)

import sympy

from prodigy.language import Binop, BinopExpr, Expr, ExprClass, NatLitExpr, RealLitExpr, Unop, UnopExpr, VarExpr
from prodigy.language.ast.walk import names_in
from prodigy.language.engine_text import engine_text_of, to_engine_text
from prodigy.language.normal_form import is_zero as is_zero_expression, subexpressions
from prodigy.language.numeric import compare
from prodigy.distribution.distribution import Distribution, Operand
if TYPE_CHECKING:  # pragma: no cover
    from prodigy.distribution.gf.generating_function import GeneratingFunction
from prodigy.distribution.errors import (NonFiniteMarginalError, ZeroConditioningError, declared_convergence,
                                         known_convergent_series)
from prodigy.distribution.result import NotRepresentable, Result
from prodigy.distribution.values import (Difference, NonnegVerdict, PositivityRule, Proven, Refuted,
                                         State, Undecided, Value, Verdict, Weight, weight_expression)
from prodigy.distribution.terms import is_true, state_value
from prodigy.distribution.gf.messages import with_terms
from prodigy.distribution.gf.hooks import PGFHooks
from prodigy.distribution.engine_text import parse_engine_text, sympy_text
from prodigy.distribution.gf.rules.convergence import marginal_obstacle
from prodigy.distribution.gf.rules.value_at_one import _substitute_one
from prodigy.distribution.gf.rules.equality import decide_equal_strings, equality_verdict, sympify_distribution_string
from prodigy.distribution.gf.rules.obligations import decide_finite_mass, decide_nonneg, leq
from prodigy.distribution.gf.rules.unit_polydisc import converges_on_unit_polydisc
from prodigy.distribution.gf.rules.finite_measure import check_input_expression
from prodigy.distribution.gf.rules.hadamard import rational_hadamard_product


_COMPARISONS = {Binop.EQ: operator.eq, Binop.LEQ: operator.le, Binop.LT: operator.lt, Binop.GT: operator.gt,
                Binop.GEQ: operator.ge}
"""The comparisons of conditions, evaluated by :meth:`PGFBase.holds_in`."""


def _exact_number(text: str, what: str) -> sympy.Rational:
    """The exact rational number that the engine text `text` denotes; ValueError naming `what` otherwise."""
    value = sympy.nsimplify(parse_engine_text(text, set()), rational=True)
    if not isinstance(value, sympy.Rational):
        raise ValueError(f"{what} {text} is not a number, so approximate cannot compare it")
    return value


def _contains_infinity(value: Expr) -> bool:
    return any(isinstance(node, RealLitExpr) and node.is_infinite() for node in subexpressions(value))


def _is_weight(value: object) -> bool:
    """Whether ``value`` is a :data:`~prodigy.distribution.values.Weight` (a bool is no number here)."""
    return isinstance(value, (int, Fraction, ExprClass)) and not isinstance(value, bool)


class PGFBase(PGFHooks):  # pylint: disable=abstract-method  # a layer of GeneratingFunction
    """Names, comparisons, supports, marginals and convergence proofs of generating functions."""

    def _declared_context(self) -> ContextManager[None]:
        """The context of an evaluation of this object: :func:`known_convergent_series` if it is declared."""
        return known_convergent_series(True) if self._declared_finite_measure else contextlib.nullcontext()

    def _require_compatible_names(self, other: GeneratingFunction) -> None:
        """
        Raises `ArithmeticError` if a name is a variable of one operand of an arithmetic operation and a
        parameter of the other: the result would have to treat it as both (the same on all engines, #361).
        """
        clash = (self.variables & other.parameters) | (self.parameters & other.variables)
        if clash:
            raise ArithmeticError(f"Name clash: {', '.join(sorted(clash))} is a variable of one distribution and a "
                                  f"parameter of the other.")

    def is_equal(self, other: object, *, engine_only: bool = False) -> Verdict[Difference]:
        if self._provably_equal(other):
            return Proven("the engine proves them equal")
        if engine_only:
            return Undecided("the engine's own comparison does not show them equal")
        if not isinstance(other, Distribution):
            return Undecided(f"{type(other).__name__} is no distribution")
        names = self.variables | self.parameters | other.variables | other.parameters
        return equality_verdict(decide_equal_strings(engine_text_of(self), engine_text_of(other), names))

    def _series_expression(self) -> sympy.Expr:
        """
        The generating function as a SymPy expression, for the shared coefficient-sign checks. Engines whose
        generating function already is a SymPy expression override this hook.
        """
        return sympify_distribution_string(self)


    def _require_comparable(self, other: object) -> GeneratingFunction:
        if not isinstance(other, Distribution) or type(other) is not type(self):
            raise TypeError(f"Incomparable types {type(self)} and {type(other)}.")
        if self.variables != other.variables or self.parameters != other.parameters:
            raise TypeError(
                f"Incomparable distributions: variables {sorted(self.variables)} and parameters "
                f"{sorted(self.parameters)} differ from variables {sorted(other.variables)} and "
                f"parameters {sorted(other.parameters)}.")
        return cast("GeneratingFunction", other)  # of the class of self

    def is_less_or_equal(self, other: Distribution) -> NonnegVerdict:
        other = self._require_comparable(other)
        return leq(self, other, sorted(self.variables))

    def is_non_negative(self, rule: Optional[PositivityRule] = None) -> NonnegVerdict:
        return decide_nonneg(self, sorted(self.variables), rule=rule)

    def has_finite_mass(self) -> Verdict[str]:
        return decide_finite_mass(self, sorted(self.variables))

    def converges_on_unit_polydisc(self) -> Verdict[str]:
        converges = converges_on_unit_polydisc(self._engine_text(), sorted(self.variables))
        if converges is True:
            return Proven("converges on the open unit polydisc")
        if converges is False:
            return Refuted("the diagonal has a pole in (0, 1)",
                           "the reduced denominator of f(t) = F(t, …, t) has a root in (0, 1)")
        return Undecided("convergence on the open unit polydisc is not decided")

    def has_mass_at_most(self, other: Distribution) -> Verdict[str]:
        """The case analysis of :meth:`~prodigy.distribution.distribution.Distribution.has_mass_at_most`, shared by
        the engines: both masses must be finite numbers (then the value at 1 of ``other - self`` is
        ``|other| - |self|``); the engine decides the sign of that value (:meth:`_non_negative_at_one`)."""
        other = self._require_comparable(other)
        for side, measure in (("the first measure", self), ("the second measure", other)):
            try:
                mass = measure.mass()
            except NonFiniteMarginalError as error:
                return Undecided(f"the mass of {side} is not a finite number: {error}")
            if isinstance(mass, NotRepresentable) or _contains_infinity(mass):
                return Undecided(f"the mass of {side} is not a finite number")
        match (other - self)._non_negative_at_one():  # pylint: disable=protected-access
            case True:
                return Proven("the difference of the masses is non-negative")
            case False:
                return Refuted("the difference of the masses is negative",
                               "the value at 1 of the second measure minus the first is negative")
            case _:
                return Undecided("the sign of the difference of the masses is not decided exactly")

    def parameter_proposals(self, other: Distribution) -> List[Dict[str, Result]]:
        """The case analysis of :meth:`~prodigy.distribution.distribution.Distribution.parameter_proposals`, shared by
        the engines: no parameters, nothing to solve; the engine's solver (:meth:`_parameter_solutions`) proposes
        values that make ``self - other`` zero, and only those in the parameters of ``self``, representable and not
        all zero are kept."""
        if not isinstance(other, Distribution) or type(other) is not type(self):
            raise TypeError(f"Incomparable types {type(self)} and {type(other)}.")
        parameters = sorted(self.parameters)
        if not parameters:
            return []
        proposals = []
        for solution in (self - other)._parameter_solutions(parameters):  # pylint: disable=protected-access
            values = {name: self.read_result(text) for name, text in solution.items()}
            expressions = [value for value in values.values() if not isinstance(value, NotRepresentable)]
            if len(expressions) == len(values) and names_in(*expressions) <= set(parameters) \
                    and not all(is_zero_expression(value) for value in expressions):
                proposals.append(values)
        return proposals

    def substitute_parameters(self, values: Mapping[str, Result]) -> Self:
        """The case analysis of :meth:`~prodigy.distribution.distribution.Distribution.substitute_parameters`, shared
        by the engines; the engine substitutes (:meth:`_substitute_parameters`)."""
        expressions: Dict[str, Expr] = {}
        for name, value in values.items():
            if isinstance(value, NotRepresentable):
                raise NotImplementedError(f"the value of the parameter {name} is not representable: {value}")
            expressions[name] = value
        mentioned = names_in(*expressions.values()) if expressions else set()
        if mentioned & set(expressions):
            raise NotImplementedError(f"the values mention the replaced parameters "
                                      f"{sorted(mentioned & set(expressions))} (no simultaneous substitution)")
        parameters = (self.parameters - set(expressions)) | (mentioned - self.variables)
        texts = {name: to_engine_text(value) for name, value in expressions.items()}
        return cast(Self, self._substitute_parameters(texts, parameters))

    def partial_sums(self, threshold: Union[str, int]) -> Generator[GeneratingFunction, None, None]:
        """
        The partial sums of the series, one more state each, in the order of :meth:`__iter__`, until their mass
        reaches `threshold` (#487, on every engine). The threshold is a probability mass only: a number in engine
        text such as `"0.99"` or `"99/100"`, read exactly. A count of states (an `int`, which only SymPy accepted
        before) is refused: which states come first depends on the engine's order of an infinite multivariate
        function and on the zero coefficients an infinite function may yield, whereas the mass says what the
        approximation is good for; the first `n` states are `itertools.islice(dist, n)`.

        Raises `ValueError` if the threshold is not a number or exceeds the mass of the distribution (it would never
        be reached), or if the mass or a coefficient is not a number (parameters).
        """
        if not isinstance(threshold, str):
            raise TypeError(f"The threshold of partial_sums is a probability mass in engine text (e.g. \"0.99\"), not "
                            f"{type(threshold).__name__}; the first n states are itertools.islice(dist, n)")
        target = _exact_number(threshold, "The threshold")
        mass = _exact_number(self._value_at_one(), "The probability mass")
        if target > mass:
            raise ValueError(f"The threshold {threshold} exceeds the probability mass {mass} of {self}")
        return self._partial_sums(target)

    def _partial_sums(self, target: sympy.Rational) -> Generator[GeneratingFunction, None, None]:
        """:meth:`partial_sums` after its checks (a generator, so that the checks run when it is called)."""
        terms: List[str] = []
        reached = sympy.Integer(0)
        names = self.variables | self.parameters
        for probability, state in self:
            if reached >= target:
                return
            coefficient = parse_engine_text(probability, names)
            if coefficient == 0:
                continue
            reached += _exact_number(probability, "A coefficient")
            monomial = state.to_monomial()
            terms.append(f"({probability})*{monomial}" if monomial else f"({probability})")
            yield self.parse(" + ".join(terms), *self.variables, finite=True)

    def coefficientwise_product(self, other: Distribution) -> GeneratingFunction:
        """The termwise product of the coefficients of two univariate rational functions in the same variable
        (:mod:`~prodigy.distribution.gf.rules.hadamard`, #487 on every engine)."""
        if not isinstance(other, PGFBase):
            raise TypeError(f"Cannot compute the Hadamard product, where {other=} is of type {type(other)}.")
        if len(self.variables) > 1 or other.variables != self.variables:
            raise NotImplementedError("Only univariate distributions in the same variable are supported for the "
                                      "Hadamard product.")
        (name,) = self.variables
        left, right = self._sympy_expression(), other._sympy_expression()  # pylint: disable=protected-access
        variable = next((symbol for symbol in left.free_symbols if str(symbol) == name), sympy.Symbol(name))
        right = right.xreplace({symbol: variable for symbol in right.free_symbols if str(symbol) == name})
        return self._from_sympy_expression(rational_hadamard_product(left, right, variable))

    # The linear maps of the semantics (#572, PR 8): the shared logic of every engine, on the hooks _add, _subtract,
    # _multiply and _divide

    def _same_engine(self, other: Distribution, operation: str) -> GeneratingFunction:
        """``other`` as a function of this engine with compatible names; TypeError for another engine or type."""
        if type(other) is not type(self):
            raise TypeError(f"The {operation} of {type(self).__name__} and {type(other).__name__} is not defined: both "
                            f"must be functions of the same engine.")
        self._require_compatible_names(cast("GeneratingFunction", other))
        return cast("GeneratingFunction", other)

    def _weight(self, weight: Weight) -> GeneratingFunction:
        """``weight`` (:data:`~prodigy.distribution.values.Weight`) as a constant function of this engine on its
        variables; ValueError if it reads a variable of this function."""
        expression = weight_expression(weight)
        variables = sorted(names_in(expression) & self.variables)
        if variables:
            raise ValueError(f"The weight {expression} depends on the variable{'s' if len(variables) > 1 else ''} "
                             f"{', '.join(variables)}; a weight is a number or an expression in the parameters.")
        # "": a function without variables has none, so a name in the weight is a parameter there as well
        return self._pgf().from_expression(expression, "", *self.variables)

    def zero(self) -> GeneratingFunction:
        return self.scale(0)

    # The operators are shorthand for the named methods (design-measure.md §4.9): `f + g`, `f - g`, `f * g` of two
    # functions of one engine, `f * c`, `c * f` and `f / c` for a weight `c` (a number or an expression in the
    # parameters). Text and floats are no operands (decision 33): Python raises TypeError.

    def __add__(self, other: Distribution) -> GeneratingFunction:
        if not isinstance(other, Distribution):
            return NotImplemented
        return self._add(self._same_engine(other, "sum"))

    def __sub__(self, other: Distribution) -> GeneratingFunction:
        if not isinstance(other, Distribution):
            return NotImplemented
        return self._subtract(self._same_engine(other, "difference"))

    def __mul__(self, other: Operand) -> GeneratingFunction:
        if isinstance(other, Distribution):
            return self.times(other)
        if _is_weight(other):
            return self.scale(other)
        return NotImplemented

    def __rmul__(self, other: Weight) -> GeneratingFunction:
        return self.scale(other) if _is_weight(other) else NotImplemented

    def __truediv__(self, other: Weight) -> GeneratingFunction:
        if isinstance(other, (int, Fraction)) and not isinstance(other, bool):
            return self.scale(1 / Fraction(other))
        if isinstance(other, ExprClass):
            return self.scale(BinopExpr(Binop.DIVIDE, NatLitExpr(1), other))
        if isinstance(other, Distribution):
            raise TypeError("A distribution is not divided by a function: the division by the probability of the "
                            "valid runs is `condition`.")
        return NotImplemented

    def scale(self, weight: Weight) -> GeneratingFunction:
        return self._multiply(self._weight(weight))

    def mix(self, weight: Weight, other: Distribution) -> GeneratingFunction:
        second = self._same_engine(other, "mixture")
        expression = weight_expression(weight)
        complement = BinopExpr(Binop.MINUS, NatLitExpr(1), expression)
        return self.scale(expression)._add(second.scale(complement))  # pylint: disable=protected-access

    def times(self, other: Distribution) -> GeneratingFunction:
        return self._multiply(self._same_engine(other, "product"))

    def condition(self, violation: Distribution) -> GeneratingFunction:
        violated = self._same_engine(violation, "conditioning")
        one = cast("GeneratingFunction", self.one(*violated.variables))
        valid = one._subtract(violated)  # pylint: disable=protected-access
        if self.is_zero().proven:
            # Each is compared to the zero function on its own variables and parameters (#248).
            if valid.is_zero().proven:
                raise ZeroConditioningError()
            # Nothing terminates without violating an observation: the result is the zero measure only if the
            # probability of a valid run is positive (the remaining runs diverge). If an engine cannot show that
            # (e.g. an unsimplified sum of roots of unity that is in fact 1 - 1), dividing by it would report 0 as
            # an exact result for a program without semantics (#248).
            mass = valid.mass()
            if isinstance(mass, NotRepresentable) or compare(mass, NatLitExpr(0)) != 1:
                raise ZeroConditioningError()
        return self._divide(valid)

    def mass(self) -> Result:
        self._require_convergent_evaluation(set(), "The probability mass")
        return self._mass_result()

    def value_at_one(self) -> Result:
        # the same evaluation as mass until measures and signed functions are separate classes (#572, PR 11)
        self._require_convergent_evaluation(set(), "The value at 1")
        return self._mass_result()

    def normalized(self) -> GeneratingFunction:
        if self.is_literally_zero():
            # SymPy raised a bare ZeroDivisionError, GiNaC its own division error (#361)
            raise ZeroDivisionError("Cannot normalize the zero distribution: its probability mass is 0")
        self._require_convergent_evaluation(set(), "The normalization")
        return self._normalize()

    @property
    def symbols(self) -> FrozenSet[str]:
        return frozenset(self._find_symbols(engine_text_of(self)))

    @classmethod
    def holds_in(cls, condition: Expr, state: State) -> bool:

        if isinstance(condition, UnopExpr) and condition.operator == Unop.NEG:
            return not cls.holds_in(condition.expr, state)
        if isinstance(condition, VarExpr):
            return cls.holds_in(is_true(condition), state)
        if not isinstance(condition, BinopExpr):
            raise AssertionError(
                f"Expression must be an (in-)equation or negation, was {condition}"
            )

        op = condition.operator
        if op in (Binop.EQ, Binop.LEQ, Binop.LT, Binop.GT, Binop.GEQ):
            # exactly, with truncated subtraction, if both sides are numbers in this state
            left, right = state_value(condition.lhs, state), state_value(condition.rhs, state)
            lhs: Union[Fraction, Value]
            rhs: Union[Fraction, Value]
            if left is not None and right is not None:
                lhs, rhs = left, right
            else:
                lhs = cls.value_in(engine_text_of(condition.lhs), state)
                rhs = cls.value_in(engine_text_of(condition.rhs), state)
            return bool(_COMPARISONS[op](lhs, rhs))
        if op in (Binop.OR, Binop.AND):
            # `or` and `and` evaluate the right side only if needed
            left_holds = cls.holds_in(condition.lhs, state)
            if left_holds == (op == Binop.OR):
                return left_holds
            return cls.holds_in(condition.rhs, state)
        raise AssertionError(f"Unexpected condition type. {condition}")

    @staticmethod
    def _unique_states(values: Distribution) -> List[State]:
        """
        The states of `values` (a :meth:`finite_values` or a marginal) for a case split, each once.
        The iteration lists each state once (the contract of :meth:`__iter__`; GiNaC listed a state
        once per term before #444, and a case split counted its part twice); this guards a case split
        against an engine that breaks the contract.
        """
        states: Dict[Tuple[Tuple[str, int], ...], State] = {}
        for _, state in values:
            states.setdefault(tuple(sorted(state.valuations.items())), state)
        return list(states.values())

    def finite_values(self, *variables: Union[str, VarExpr]) -> Optional[GeneratingFunction]:
        names = [engine_text_of(var) for var in variables]
        support = self.parse(self._engine_text(), *names)
        return support if support.has_finite_support() else None

    def marginal(self, *variables: Union[str, VarExpr]) -> GeneratingFunction:
        kept = self._named_variables(*variables)
        return self._convergent_marginal(self._keep(*variables), kept)

    def eliminate(self, *variables: Union[str, VarExpr]) -> GeneratingFunction:
        if {str(var) for var in variables} == self.variables:
            return self._total()
        return self._summed_out(*variables)

    def _summed_out(self, *variables: Union[str, VarExpr]) -> GeneratingFunction:
        """:meth:`eliminate` in the engine, also for every variable: the total need not be written in the language."""
        kept = self.variables - self._named_variables(*variables)
        return self._convergent_marginal(self._eliminate(*variables), kept)

    def _total(self) -> GeneratingFunction:
        """The value at 1 as a function without variables."""
        total = self.mass()
        if isinstance(total, NotRepresentable):
            raise NotImplementedError(f"A mass that is {total} is not implemented here.")
        return self._pgf().from_expression(total, "")  # "": no variables, so a name in the total is a parameter

    def _named_variables(self, *variables: Union[str, VarExpr]) -> Set[str]:
        """The names of ``variables``; ValueError if there are none, or if one is no variable of this function."""
        named = {str(var) for var in variables}
        if not named:
            raise ValueError("No variables were provided")
        if not named <= self.variables:
            # GiNaC returned the mass as the marginal of a name that is not a variable (#361)
            raise ValueError(f"Unknown variable(s): {{{', '.join(sorted(named - self.variables))}}}")
        return named

    def _convergent_marginal(self, marginal: GeneratingFunction, kept: AbstractSet[str]) -> GeneratingFunction:
        """``marginal``, the closed form of the marginal of ``kept``, once it is shown to be the sum of its series."""
        self._require_convergent_evaluation(kept, f"The marginal of {', '.join(sorted(kept)) or 'no variable'}")
        return marginal

    def finite_marginal(self, *variables: Union[str, VarExpr], proof: bool = True) -> GeneratingFunction:
        names = ", ".join(engine_text_of(var) for var in variables)
        try:
            marginal = self._keep(*variables)
        except ZeroDivisionError as exc:
            raise NonFiniteMarginalError(
                f"The marginal of {names} is undefined (division by zero) in {self}") from exc
        except ValueError as exc:
            # e.g. GiNaC: power::eval(): division by zero
            if "division by zero" not in engine_text_of(exc):
                raise
            raise NonFiniteMarginalError(
                f"The marginal of {names} is undefined (division by zero) in {self}") from exc
        self._require_finite_values(marginal, *variables)
        if proof:
            self._require_convergent_marginal(marginal, *variables)
        return marginal

    def _require_finite_values(self, marginal: GeneratingFunction, *variables: Union[str, VarExpr]) -> None:
        """Raises `NonFiniteMarginalError` if `marginal`, the marginal of `variables`, is not finite."""
        if marginal.has_infinite_value():
            names = ", ".join(engine_text_of(var) for var in variables)
            raise NonFiniteMarginalError(
                f"The marginal of {names} is {marginal}, not a finite measure: {self} has infinite "
                f"mass, so a case split over the values of {names} is not computable.")

    def _require_convergent_marginal(self, marginal: GeneratingFunction, *variables: Union[str, VarExpr]) -> None:
        """
        Raises `NonFiniteMarginalError` if it is not proven that `marginal`, the closed form of this
        generating function at 1 in the variables other than `variables`, is the sum of its series
        (#393): a series that diverges at 1 can have a closed form with a finite value there, e.g.
        `1/((1 - 2x)(1 - y))` at x = 1. The decision is :func:`marginal_obstacle`; a finite support
        (a polynomial) sums finitely many terms and needs no check, and neither do the distributions of
        a program analysis (:func:`known_convergent_series`).
        """
        if declared_convergence():
            return
        kept = {str(var) for var in variables}
        obstacle = self._convergence_obstacle(kept)
        if obstacle is not None:
            names = ", ".join(engine_text_of(var) for var in variables)
            summed = ", ".join(sorted(self.variables - kept))
            raise NonFiniteMarginalError(
                f"The marginal of {names} is not proven to be a finite measure: summing out "
                f"{summed} may diverge, as {obstacle}; its closed form {marginal} "
                f"need not be the sum of the series of {self}.")

    def _require_convergent_evaluation(self, kept: AbstractSet[str], what: str,
                                       terms: Optional[Dict[str, str]] = None) -> None:
        """
        The convergence proof of the public entry points that evaluate this generating function at 1 in
        the variables other than `kept` (#398): outside an analysis (:func:`known_convergent_series` not
        declared), raises `NonFiniteMarginalError` naming `what` if :func:`marginal_obstacle` does not
        prove that the closed form there is the sum of the series. Inside analyses this is a context
        lookup only. `terms` maps summed variables that the program did not write (the temporary variable of
        a term like `x - 1`, #425) to the term as written; the message names the terms.
        """
        if declared_convergence() is not None or self._declared_finite_measure:
            return
        obstacle = self._convergence_obstacle(kept)
        if obstacle is not None:
            terms = terms or {}
            summed_variables = sorted(self.variables - kept)
            summed = ", ".join(terms.get(name, name) for name in summed_variables)
            raise NonFiniteMarginalError(with_terms(
                f"{what} is not proven to converge: it sets {summed} to 1 in {self}, and the series "
                f"need not converge there, as {obstacle}. Prodigy does not report the value of the "
                "closed form, which need not be the sum of the series.", terms))

    def _convergence_obstacle(self, kept: AbstractSet[str]) -> Optional[str]:
        """
        Why it is not proven that summing out every variable except `kept` gives the sum of the series, or
        None if it is: a finite support or nothing summed out, :func:`marginal_obstacle`, or (#398) the proof
        that the analysis requires of its inputs (#296): non-negative coefficients and finite mass. Then the
        series converges absolutely on the closed unit polydisc, and its sums are the values of the closed form
        there (Abel), also where the closed form is not analytic at 1, as for ``(1 - sqrt(1 - x^2))/x``.
        """
        summed = self.variables - kept
        if not summed or self.has_finite_support():
            return None
        obstacle = marginal_obstacle(self._sympy_expression(), summed, kept & self.variables)
        if obstacle is not None and self._is_proven_finite_measure():
            return None
        return obstacle

    def _is_proven_finite_measure(self) -> bool:
        """Whether this is proven to be a power series with non-negative coefficients and finite mass, by the
        check of input distributions (:func:`~prodigy.distribution.gf.rules.finite_measure.check_input_expression`)."""
        text = engine_text_of(self._sympy_expression()).replace("**", "^")
        return check_input_expression(text, sorted(self.variables)).proven

    def _expected_value_of(self, expression: Union[Expr, str]) -> str:
        """The expected value of `expression` (see :meth:`integral`) by :meth:`_series_expected_value`
        on the engine's marginal; an engine may compute it itself first."""
        return self._series_expected_value(expression)

    def _series_expected_value(self, expression: Union[Expr, str], function: Optional[sympy.Expr] = None) -> str:
        """
        The expected value of the polynomial `expression` in the variables and parameters: for each term
        ``c * x1^k1 * … * xm^km``, ``c`` times the value at 1 of ``(x1 d/dx1)^k1 … (xm d/dxm)^km`` applied to the
        marginal of ``x1, …, xm`` (the moments of a generating function). The value at 1 is the limit from below
        (Abel's theorem, :func:`~prodigy.distribution.gf.rules.value_at_one._substitute_one`), so an infinite
        moment is ∞. The marginal is the engine's (:meth:`_keep`), or, with `function` (this distribution as
        a SymPy expression), the other variables of `function` summed out by their values at 1.
        """
        expr = parse_engine_text(engine_text_of(expression), rational=True).ratsimp().expand()
        if not expr.is_polynomial():
            raise NotImplementedError("Expected Value only computable for polynomial expressions.")
        names = {symbol.name for symbol in expr.free_symbols}
        variables = sorted(names & self.variables)
        if not variables:
            return sympy_text(expr)
        if not names <= self.variables | self.parameters:
            raise ValueError(f"Cannot compute expected value of {expression} because it contains unknown symbols")
        if function is None:
            marginal = self._keep(*variables)._sympy_expression()  # pylint: disable=protected-access
        else:
            marginal = function
            for symbol in sorted(function.free_symbols, key=lambda s: s.name):
                if symbol.name in self.variables and symbol.name not in variables:
                    marginal = _substitute_one(marginal, symbol)
        symbols = {symbol.name: symbol for symbol in marginal.free_symbols}
        expr = expr.xreplace({symbol: symbols[symbol.name] for symbol in expr.free_symbols if symbol.name in symbols})
        generators = [symbols.get(name, sympy.Symbol(name)) for name in variables]
        expected_value = sympy.Integer(0)
        for exponents, coefficient in sympy.Poly(expr, *generators).terms():
            moment = marginal
            for symbol, exponent in zip(generators, exponents):
                for _ in range(exponent):
                    moment = moment.diff(symbol) * symbol
                moment = _substitute_one(moment, symbol)
            # subtractions of natural numbers are computed before (monus, integral), so a negative
            # summand is a negative coefficient of the (rational) expression itself
            expected_value += coefficient * moment
        if expected_value == sympy.oo:
            return engine_text_of(RealLitExpr.infinity())
        return sympy_text(expected_value)

    def with_variables(self, *variables: str) -> Self:
        new_variables = set(variables)
        dropped = (self.variables - new_variables) & self.symbols
        return self._with_names(new_variables, (self.parameters - new_variables) | dropped)

    def with_parameters(self, *parameters: str) -> Self:
        new_parameters = set(parameters)
        clash = new_parameters & self.variables
        if clash:
            raise ValueError(f"Indeterminate(s) {', '.join(sorted(clash))} cannot be parameters and variables at "
                             f"the same time.")
        dropped = (self.parameters - new_parameters) & self.symbols
        return self._with_names(self.variables | dropped, new_parameters)
