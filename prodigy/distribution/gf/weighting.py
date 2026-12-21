"""
The shared logic of generating functions, fourth layer (#572, PR 9): probabilities and sampling arguments that read
program variables (:meth:`WeightingGF.weighted`, the state-dependent part of
:meth:`~prodigy.distribution.gf.generating_function.GeneratingFunction.sample`).

The case analysis is shared; the engines only integrate, differentiate and substitute (the hooks
:meth:`~prodigy.distribution.gf.hooks.PGFHooks._integral_from_zero`, ``_euler_operator`` and
``_substitute_scaled``, decided in #611). The cases of ``weighted(p)``, in this order:

1. ``p`` reads no program variable: ``(p·G, (1 - p)·G)``.
2. ``p = α + Σ_i β_i/(k + a_i)`` in one program variable k with infinitely many values, a probability for every
   natural k (:func:`~prodigy.language.expression_forms.simple_fractions`, #323). Weighting the coefficient ``g_n``
   of ``k^n`` with ``p(n)`` is the operator ``p(θ)`` with the Euler operator ``θ = k·∂/∂k``:
   ``p(θ) G = α·G + Σ_i β_i·k^(-a_i) ∫_0^k t^(a_i - 1) G(t) dt``, since ``∫_0^k t^(n+a-1) dt = k^(n+a)/(n+a)``.
3. ``p = x/n`` with two program variables with infinitely many values (#237): the coefficient of ``x^a n^b`` is
   weighted with ``a/b``, i.e. ``θ_x`` followed by ``1/θ_n``. It is defined when no reachable state has ``n = 0`` or
   ``x > n``, which is decided on the filtered parts of G (:meth:`WeightingGF._require_admissible`); then ``G/n``
   is a power series and the weighted part is ``x·∂/∂x ∫_0^n G(t)/t dt``. The two operators act on different
   variables and commute on power series; integrating first is 2-20 times faster on SymPy (the derivative squares
   the denominator of the integrand) and makes the integral the first step that can fail.
4. Otherwise a case split over the values of the program variables in ``p``
   (:func:`~prodigy.distribution.state_parts.state_parts`), ``NotImplementedError`` for infinitely many.

The second part is always ``G`` minus the first, so every operator needs one integral. ``x = unif(0, n)`` for a
program variable n with infinitely many values uses ``1/(θ + 1)`` in n (#385, :meth:`WeightingGF._uniform_up_to`).

**Removable singularities.** The closed form of ``k^(-a) ∫_0^k …`` is ``F/k^a`` with an F whose series starts at
``k^a``; so the closed form has a removable singularity at ``k = 0``, while its series is an ordinary power series.
The engines treat a closed form as its Taylor series at the origin; where an engine instead substitutes ``k = 0``,
both numerator and denominator vanish, so it gets an undefined value, never a wrong finite one, which Prodigy
reports as undefined instead of as a result (#259).
"""
from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Callable, List, Optional, Set, Tuple, Union

from prodigy.language import Binop, BinopExpr, Expr, FunctionCallExpr, NatLitExpr, VarExpr
from prodigy.language.expression_forms import (SimpleFractions, is_probability_on_naturals, quotient_of_variables,
                                               simple_fractions)
from prodigy.language.normal_form import NotArithmetic, normal_form
from prodigy.language.ppy_printer import expr_to_ppy
from prodigy.distribution.errors import NotAProbabilityError
from prodigy.distribution.result import NotRepresentable
from prodigy.distribution.state_parts import (StatePart, checked_probability, expression_variables, instantiate,
                                              nonzero_state, state_parts)
from prodigy.distribution.terms import constant_value
from prodigy.distribution.values import MarginalType, State
from prodigy.distribution.gf.updating import PGFUpdating
from prodigy.util.order import default_monomial_iterator
if TYPE_CHECKING:  # pragma: no cover
    from prodigy.distribution.gf.generating_function import GeneratingFunction

WITNESS_PAIRS = 45
"""How many values of (x, n) the search for a witness of a probability ``x/n`` that is not admissible tries
(all pairs up to total degree 8)."""

INTEGRAND_LENGTH = 200
"""How many characters of an integrand a "not implemented" message prints."""

OperatorForm = Union[Tuple[str, SimpleFractions], Tuple[str, str]]
"""The form of a probability that :meth:`WeightingGF.weighted` applies as an operator: ``(k, simple fractions)``
(case 2 of the module docstring) or ``(x, n)`` for ``x/n`` (case 3)."""


def _degree(pairs: int) -> int:
    """The total degree up to which the first ``pairs`` values of two variables reach."""
    degree = 0
    while (degree + 1) * (degree + 2) // 2 < pairs:
        degree += 1
    return degree


def choice_construct(probability: Expr) -> str:
    """How messages name the probability of a choice (also of ``bernoulli(p)``, which is that choice)."""
    return f"The probability {probability} of the probabilistic choice"


def sampling_arguments(call: FunctionCallExpr) -> List[Expr]:
    """
    The arguments of a sampling call that are parameters of the sampled distribution, e.g. ``p`` of
    ``bernoulli(p)``. The count of ``iid(d, n)`` is not one: it may be a program variable (the distribution of the sum
    of ``n`` samples is computed for all values of ``n`` at once). A generating function given to ``sample_pgf`` or
    ``iid`` is not one either: its variables are the variables of the generating function, not program variables.
    """
    if call.function == "sample_pgf":
        return []
    if call.function == "iid":
        dist = call.params[0][0]
        return sampling_arguments(dist) if isinstance(dist, FunctionCallExpr) else []
    return list(call.params[0])


def _instantiated_call(call: FunctionCallExpr, state: State) -> FunctionCallExpr:
    """``call`` with the program variables of ``state`` in its distribution arguments replaced by their values."""
    if call.function == "iid":
        dist, count = call.params[0]
        if isinstance(dist, FunctionCallExpr):
            dist = _instantiated_call(dist, state)
        return FunctionCallExpr(call.function, ([dist, count], call.params[1]))
    return FunctionCallExpr(call.function, ([instantiate(arg, state) for arg in call.params[0]], call.params[1]))


class WeightingGF(PGFUpdating):  # pylint: disable=abstract-method  # a layer of GeneratingFunction
    """Probabilities and sampling arguments that read program variables (module docstring)."""

    def weighted(self, probability: Expr) -> Tuple[GeneratingFunction, GeneratingFunction]:
        construct = choice_construct(probability)
        variables = expression_variables([probability]) & self.get_variables()
        if not variables:
            checked_probability(probability, construct)
            return self.scale(probability), self.scale(BinopExpr(Binop.MINUS, NatLitExpr(1), probability))
        form = self._operator_form(probability, variables)
        if form is not None:
            return self._weighted_by_operator(form, construct)
        left = self.zero()
        for part in state_parts(self, variables, construct):
            value = instantiate(probability, part.state)
            checked_probability(value, construct, part)
            left = left + part.distribution.scale(value)
        return left, self - left

    def _operator_form(self, probability: Expr, variables: Set[str]) -> Optional[OperatorForm]:
        """The form of ``probability`` if :meth:`weighted` applies it as an operator (cases 2 and 3 of the module
        docstring: the form, and infinitely many values of its variables), otherwise None."""
        if self.is_literally_zero():
            return None
        if len(variables) == 1:
            counter = next(iter(variables))
            fractions = simple_fractions(probability, counter)
            if fractions is not None and fractions.terms and is_probability_on_naturals(fractions) \
                    and self.finite_support(counter) is None:
                return counter, fractions
        quotient = quotient_of_variables(probability)
        if quotient is not None and set(quotient) == variables and self.finite_support(*sorted(variables)) is None:
            return quotient
        return None

    def _weighted_by_operator(self, form: OperatorForm,
                              construct: str) -> Tuple[GeneratingFunction, GeneratingFunction]:
        """The two parts of this function for a probability of an operator form (:meth:`_operator_form`)."""
        if isinstance(form[1], SimpleFractions):
            left = self._weighted_by_simple_fractions(form[0], form[1], construct)
        else:
            left = self._weighted_by_quotient(form[0], form[1], construct)
        return left, self - left

    def _monomial(self, variable: str, exponent: int) -> GeneratingFunction:
        """``variable^exponent`` as a function of this engine on the names of this function."""
        power = BinopExpr(Binop.POWER, VarExpr(variable), NatLitExpr(exponent))
        return self._pgf().from_expression(power, *self.get_variables())

    def _integral(self, integrand: GeneratingFunction, variable: str, construct: str, what: str,
                  how: str) -> GeneratingFunction:
        """``∫_0^variable integrand`` from the engine; ``NotImplementedError`` naming ``construct``, ``what`` it
        depends on, ``how`` it is computed and the integrand (printed in the program's syntax) otherwise."""
        try:
            return integrand._integral_from_zero(variable)  # pylint: disable=protected-access
        except NotImplementedError as error:
            raise NotImplementedError(
                f"{construct} depends on {what}, which can take infinitely many values here. {how}, which needs "
                f"the integral from 0 of {_printed(integrand)} in {variable}. This integral is not implemented "
                f"here: {error}.") from error

    def _weighted_by_simple_fractions(self, counter: str, fractions: SimpleFractions,
                                      construct: str) -> GeneratingFunction:
        """``p(θ) G`` for ``p = α + Σ β/(k + a)`` (case 2 of the module docstring)."""
        how = (f"Prodigy applies a probability α + Σ β/({counter} + a) as an operator on the generating "
               f"function")
        left = self.scale(fractions.constant)
        for beta, shift in fractions.terms:
            integrand = self._multiply(self._monomial(counter, shift - 1)) if shift > 1 else self._pgf()
            integral = self._integral(integrand, counter, construct, f"the program variable {counter}", how)
            left = left + integral._divide(self._monomial(counter, shift)).scale(beta)  # pylint: disable=protected-access
        return left

    def _weighted_by_quotient(self, numerator: str, denominator: str, construct: str) -> GeneratingFunction:
        """The part weighted with ``x/n`` (case 3 of the module docstring); ``NotAProbabilityError`` if ``x/n`` is
        not a probability in a reachable state."""
        x, n = numerator, denominator
        self._require_admissible(x, n, BinopExpr(Binop.EQ, VarExpr(n), NatLitExpr(0)), construct)
        self._require_admissible(x, n, BinopExpr(Binop.GT, VarExpr(x), VarExpr(n)), construct)
        how = f"Prodigy applies the probability {x}/{n} as the operator {x}·∂/∂{x} ∫_0^{n} G(t)/t dt on the " \
              f"generating function G"
        integral = self._integral(self._divide(self._monomial(n, 1)), n, construct,
                                  f"the program variables {x} and {n}", how)
        return _declining(construct, lambda: integral._euler_operator(x))  # pylint: disable=protected-access

    def _require_admissible(self, numerator: str, denominator: str, condition: Expr, construct: str) -> None:
        """
        Checks that no state of this function satisfies ``condition`` (``n = 0`` or ``x > n``), in which ``x/n`` is
        not a probability. The part ``G_B`` of the function where the condition holds is computed with the
        comparison filters (as a formal power series, also with infinite mass) and decided by its coefficients:

        - ``G_B`` is provably zero: nothing to do;
        - ``G_B`` has a non-zero coefficient (:func:`~prodigy.distribution.state_parts.nonzero_state`): the
          probability is not admissible in a reachable state, which is an error of the whole program
          (:class:`~prodigy.distribution.errors.NotAProbabilityError`), with that state as the witness, worded as
          for finitely many values;
        - neither: ``NotImplementedError`` saying what could not be decided.
        """
        x, n = numerator, denominator
        prefix = (f"{construct}: Prodigy could not decide whether {x}/{n} is a probability in every reachable "
                  f"state")
        try:
            part = self.filter(condition)
        except NotImplementedError as error:
            raise NotImplementedError(f"{prefix}: the comparison {condition} is not implemented here ({error})."
                                      ) from error
        if part.is_zero().proven:
            return
        # the witness: values of (x, n) in B, by total degree, extended by values of the other variables with a
        # non-zero coefficient (in a second-order generating function, the other variables pair with x and n)
        state = None
        for x_value, n_value in itertools.islice(default_monomial_iterator(2), WITNESS_PAIRS):
            if n_value == 0 or x_value > n_value:
                state = nonzero_state(part, State({x: x_value, n: n_value}))
                if state is not None:
                    break
        if state is None:
            raise NotImplementedError(
                f"{prefix}: the part of the distribution where {condition} is not shown to be zero, and no state with "
                f"a non-zero coefficient was found in it (values of {x} and {n} up to total degree "
                f"{_degree(WITNESS_PAIRS)}).")
        values = State({x: state[x], n: state[n]})
        expression = BinopExpr(Binop.DIVIDE, VarExpr(x), VarExpr(n))
        checked_probability(instantiate(expression, values), construct, StatePart(values, self.filter_state(values)))
        raise NotAProbabilityError(  # pragma: no cover  # checked_probability raises
            f"{construct} is not a probability in the reachable state {values}.")

    def _sampled_state_dependent(self, variable: str, call: FunctionCallExpr,
                                 variables: Set[str]) -> GeneratingFunction:
        """
        ``variable := call`` whose distribution arguments read the program ``variables`` of this function, e.g.
        ``x = bernoulli(1/k)``. ``bernoulli(p)`` with an operator form of p is the choice ``{x = 1} [p] {x = 0}``
        (:meth:`weighted`; p is evaluated before the assignment); ``unif(0, n)`` with infinitely many values of n
        is :meth:`_uniform_up_to`; otherwise a case split over the values of ``variables``, sampling with the
        arguments' values in each part.
        """
        if call.function == "bernoulli":
            probability = call.params[0][0]
            form = self._operator_form(probability, variables)
            if form is not None:
                left, right = self._weighted_by_operator(form, choice_construct(probability))
                return left.update(_assignment(variable, 1)) + right.update(_assignment(variable, 0))
        construct = f"The distribution {call}"
        if call.function in ("unif", "unif_d") and not self.is_literally_zero() \
                and self.finite_support(*sorted(variables)) is None:
            start, end = call.params[0]
            if expression_variables([start]) or constant_value(start) != 0 or not isinstance(end, VarExpr):
                self.checked_marginal(*sorted(variables))
                names = ", ".join(sorted(variables))
                raise NotImplementedError(
                    f"{construct} depends on the program variable(s) {names}, which can take infinitely many values "
                    f"here. For infinitely many values, Prodigy computes only unif(0, n) with a program variable n as "
                    f"upper bound; other bounds (a lower bound other than 0, an expression as bound) are not "
                    f"implemented.")
            return self._uniform_up_to(variable, end.var, construct)
        result = self.zero()
        for part in state_parts(self, variables, construct):
            try:
                sampled = part.distribution.sample(variable, _instantiated_call(call, part.state))
            except ValueError as error:
                raise ValueError(f"{construct} is not defined in {part.describe()}: {error}") from error
            result = result + sampled
        return result

    def _uniform_up_to(self, variable: str, bound: str, construct: str) -> GeneratingFunction:
        """
        ``variable = unif(0, bound)`` for a program variable ``bound`` that takes infinitely many values (#385).

        With x = ``variable``, n = ``bound`` and G with x marginalised, a term ``n^k`` becomes
        ``n^k (1 + x + … + x^k)/(k + 1)``. Appending the geometric sum is the substitution
        ``H = (G(n) - x·G(n·x))/(1 - x)``, and the weight ``1/(k + 1)`` is the operator ``1/(θ + 1)``:
        ``F = (1/n) ∫_0^n H(t) dt``. Since ``∫_0^n x·G(t·x) dt = I(n·x)`` for ``I = ∫_0^n G``, only the integral I
        is needed: ``F = (I(n) - I(n·x)) / (n (1 - x))``, an identity in I (so nothing else needs a certificate
        once I is certified by the engine). As ``n·F`` vanishes at n = 0, the division by n is exact: the term
        ``n^0`` of F is the term ``n^0`` of G (``unif(0, 0)`` is ``x = 0``). The closed form has removable
        singularities at n = 0 and x = 1 (module docstring); its series is an ordinary power series.
        """
        if variable == bound:
            raise NotImplementedError(
                f"{construct} assigns to its own upper bound {bound}, which can take infinitely many values here; "
                f"Prodigy computes unif(0, n) for infinitely many values of n only if n is another variable.")
        names = self.get_variables() | {variable}
        marginal = self.marginal(variable, method=MarginalType.EXCLUDE).set_variables(*sorted(names))
        how = f"Prodigy computes unif(0, {bound}) with the operator 1/({bound} + 1) on the generating function"
        integral = self._integral(marginal, bound, construct, f"the program variable {bound}", how)
        scaled = _declining(construct, lambda: integral._substitute_scaled(bound, variable))  # pylint: disable=protected-access
        denominator = BinopExpr(Binop.TIMES, VarExpr(bound), BinopExpr(Binop.MINUS, NatLitExpr(1), VarExpr(variable)))
        return (integral - scaled)._divide(  # pylint: disable=protected-access
            self._pgf().from_expression(denominator, *sorted(names)))


def _assignment(variable: str, value: int) -> Expr:
    return BinopExpr(Binop.EQ, VarExpr(variable), NatLitExpr(value))


def _declining(construct: str, operation: Callable[[], GeneratingFunction]) -> GeneratingFunction:
    """``operation()``; an engine's ``NotImplementedError`` names ``construct``."""
    try:
        return operation()
    except NotImplementedError as error:
        raise NotImplementedError(f"{construct} is not implemented here: {error}.") from error


def _printed(function: GeneratingFunction) -> str:
    """``function`` in the program's syntax (normal form, :mod:`prodigy.language.normal_form`), shortened."""
    expression = function.to_expression()
    if isinstance(expression, NotRepresentable):
        text = str(function)
    else:
        try:
            text = expr_to_ppy(normal_form(expression))
        except NotArithmetic:
            text = expr_to_ppy(expression)
    return text if len(text) <= INTEGRAND_LENGTH else text[:INTEGRAND_LENGTH] + " …"


__all__ = ["WeightingGF", "choice_construct", "sampling_arguments"]
