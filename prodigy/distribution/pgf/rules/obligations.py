"""
The proof obligations of the loop rules on generating functions (#552, ``docs/source/loop-rules.md`` §2), each
decided by one chain of rules: :func:`decide_nonneg` (all coefficients are non-negative), :func:`decide_finite_mass`
(the mass of a function with non-negative coefficients is finite, and its value) and :func:`leq` (coefficient-wise
order).

Every rule of a chain is sound for its class: it answers only with a proof, ``True`` (proven) or ``False``
(refuted, with a witness), and ``None`` where its class does not contain the function or its check is undecided.
So the order of the rules only changes the cost, never the verdict, and a rule added to a chain can only make a
verdict stronger (``None`` becomes ``True`` or ``False``). Cheap rules and complete classes come first. An
exception inside a rule (a computer algebra call that fails) makes that rule undecided; the chain goes on.

**nonneg**, in this order:

1. *Product form*: ``P / prod_i (1 - r_i X_i^{p_i})`` with rational ``r_i >= 0`` has non-negative coefficients iff
   the coefficients in a finite box are non-negative (:class:`~.product_form.ProductFormSeries`). Decides both ways,
   with the first negative coefficient as the witness. Polynomials without parameters are of this form.
2. *Polynomial*: the coefficients are read (with parameters, a coefficient counts only if its sign holds for every
   real value of the parameters, :func:`~prodigy.distribution.pgf.rules.coefficient_signs.sign`). Decides both
   ways for a polynomial whose coefficient signs are decided; after step 1 this adds the polynomials with
   parameters.
3. *By construction*: sums, products and ``1/(c - R)`` of non-negative parts
   (:func:`~prodigy.distribution.pgf.rules.coefficient_signs.nonneg_by_construction`). Proves only ``True``.
4. *Exp/log polynomial*: ``A·exp(c·k) + B`` and ``P + Q·log(1 - c·k)`` with polynomials A, B, P, Q (#323) are
   decided coefficient-wise (:func:`~.exp_polynomial.exp_polynomial_nonneg`, :func:`~.log_polynomial.log_form_nonneg`).
5. *Independent factors*: the coefficients of a product over disjoint variables are products of the coefficients of
   the factors, so the product is non-negative if every factor is (this chain on each factor). Proves only ``True``.
6. *Rational-function rules* (:mod:`prodigy.distribution.pgf.rules.positivity`):
   :class:`~.positivity.rational_function.RationalFunctionDenomSign`, then the rule configured as the filter of
   synthesis candidates, if it is another one. All of them are sound (their docstrings); a refutation by such a rule
   names the rule as its argument.
7. *Finite measure*: the proofs of :func:`~prodigy.distribution.pgf.rules.finite_measure.check_series` (fractional
   powers, monomial substitutions, shifts, univariate rational functions with a unique dominant simple pole, #431)
   show non-negative coefficients and a finite mass. Proves only ``True``; its refutations may concern the mass and
   have no witness state.

If no rule decides the function as given, the rules read it once more *in lowest terms*, as one fraction of
polynomials (:func:`~prodigy.distribution.pgf.rules.value_at_one._cancel`, the cancellation both engines share): a
difference of two closed forms, e.g. ``I - Ψ(I)``, is a sum that only cancelling turns into the product form or a
polynomial. The rules read the given form first: cancelling merges the sums of non-negative parts that the rule "by
construction" reads, and the verdicts and reasons on the given form stay as they are.

For a function that comes with its distribution (:meth:`ClosedForm.of` a distribution of an engine), two steps read
the coefficients that the engine computes, after the rules on the closed form: a finite distribution is decided by
all its coefficients (both ways), an infinite one is refuted by a proven negative coefficient among its first
:data:`SEARCH_COEFFICIENTS` (only ``False``, with that state as the witness; expanding a series costs much more than
the closed-form rules, so this comes last). A refutation by a rule that names no state (the dominant root rule, the
log form) gets the state of the first negative coefficient found there as its witness.

**finite_mass**, for a function with non-negative coefficients (the caller has proven this), in this order:
product form (exact: a rate ``r_i >= 1`` with a non-zero tail gives an infinite mass), independent factors (the
product of the masses), an entire exponential polynomial (its value at 1), the log form
(:func:`~.log_polynomial.log_form_mass`), and Pringsheim's theorem for a rational function: ``f(t) = F(t, …, t)`` has
the same mass, its radius of convergence is its least positive singularity, so the mass is finite iff the reduced
denominator of ``f`` has no root in ``(0, 1]``, and then it is ``f(1)``. The value is returned only with ``True``.

**leq**: ``f ⪯ g`` iff ``g - f`` has non-negative coefficients; :func:`leq` is that verdict with a reason that names
both sides. For two distributions, the engine computes ``g - f`` (its arithmetic gives the closed form the rules
read), ``f = g`` (:meth:`~prodigy.distribution.distribution.Distribution.decide_equal`) proves it first, and an
undecided difference is still proven for a finite ``f`` below a non-negative infinite ``g`` that dominates it on the
finite support of ``f`` (:func:`dominates_finite`). ``<=`` on distributions
(:meth:`~prodigy.distribution.distribution.Distribution.decide_le_verdict`) is this obligation.

Coefficients that contain parameters count only if their sign holds for every real value of the parameters
(:func:`~prodigy.distribution.pgf.rules.coefficient_signs.sign`); a SymPy relational is never used as a truth value.
"""
from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field
from typing import Callable, Collection, Iterable, List, Optional, Sequence, Tuple, Union

import sympy

from prodigy.language.operations import state_to_equality_expression
from prodigy.distribution.distribution import Distribution
from prodigy.distribution.engine_text import parse_value, sympy_text
from prodigy.distribution.pgf.rules.coefficient_signs import nonneg_by_construction, series_form, sign
from prodigy.distribution.pgf.rules.equality import sympify_distribution, sympify_symbolic_string
from prodigy.distribution.pgf.rules.finite_measure import check_series
from prodigy.distribution.pgf.rules.exp_polynomial import (entire_exp_polynomial, exp_polynomial_nonneg,
                                                           exp_polynomial_value_at_one, independent_factors)
from prodigy.distribution.pgf.rules.log_polynomial import log_form_mass, log_form_nonneg
from prodigy.distribution.pgf.rules.positivity.rational_function import RationalFunctionDenomSign
from prodigy.distribution.pgf.rules.product_form import ProductFormSeries, to_product_form
from prodigy.distribution.pgf.rules.value_at_one import _cancel
from prodigy.distribution.values import MassVerdict, NegativeCoefficient, NonnegVerdict, PositivityRule, State, Verdict

__all__ = ["ClosedForm", "Coefficient", "MassVerdict", "NegativeCoefficient", "NonnegVerdict", "SEARCH_COEFFICIENTS",
           "decide_finite_mass", "decide_nonneg", "dominates_finite", "leq"]

SEARCH_COEFFICIENTS = 20
"""How many coefficients of an infinite series are searched for a negative one."""

Coefficient = Union[str, sympy.Expr]
"""A coefficient as an engine gives it: a string in the engine's syntax or a SymPy expression."""


@dataclass(frozen=True)
class ClosedForm:
    """A generating function as the rules read it: its ``text`` (engine text) and its SymPy ``expression`` with
    plain symbols (``sympy.Symbol(name)``, the symbols of the rules). Use :meth:`of`."""

    source: Union[str, sympy.Expr]
    """What the caller gave: engine text or a SymPy expression."""
    expression: sympy.Expr = field(compare=False)
    distribution: Optional[Distribution] = field(default=None, compare=False)
    """The distribution of an engine that the function is, if the caller gave one: the engine computes its
    coefficients and its differences (module docstring)."""

    @staticmethod
    def of(function: Union[str, sympy.Expr, "ClosedForm", Distribution],
           expression: Optional[sympy.Expr] = None) -> ClosedForm:
        """The closed form of engine text, a SymPy expression or a distribution. ``expression``, if given, is the
        SymPy form of a text. A distribution gives its engine text and the engine's own expression (whose variables
        may be named like functions, #321)."""
        if isinstance(function, ClosedForm):
            return function
        if isinstance(function, Distribution):
            text = function._engine_text()  # pylint: disable=protected-access
            return ClosedForm(text, sympify_distribution(function), function)
        if expression is None:
            expression = sympify_symbolic_string(function) if isinstance(function, str) else function
        return ClosedForm(function, expression)

    @property
    def text(self) -> str:
        return self.source if isinstance(self.source, str) else sympy_text(self.source)

    @functools.cached_property
    def value(self) -> sympy.Expr:
        """The function as a value of the analysis: rational numbers, real symbols
        (:func:`~prodigy.distribution.engine_text.parse_value`), as the exp/log rules read it."""
        return parse_value(self.source)

    @functools.cached_property
    def lowest_terms(self) -> Optional[ClosedForm]:
        """The function as one fraction of polynomials in lowest terms, or None if that is the expression as given
        or cannot be computed."""
        try:
            cancelled = _cancel(self.expression)
        except Exception:  # pylint: disable=broad-except
            return None
        return None if cancelled == self.expression else ClosedForm.of(cancelled)


Function = Union[str, sympy.Expr, ClosedForm, Distribution]
"""A generating function given to a chain: engine text, a SymPy expression, a :class:`ClosedForm` or a distribution of
an engine."""


_NonnegRule = Callable[[ClosedForm, Sequence[str], Optional[PositivityRule]], NonnegVerdict]


def _polynomial(form: ClosedForm, variables: Sequence[str], _: Optional[PositivityRule]) -> NonnegVerdict:
    expr, gens = series_form(form.expression, variables)
    if not gens or not expr.is_polynomial(*gens):
        return Verdict.undecided("not a polynomial")
    undecided = False
    for monomial, coefficient in sympy.Poly(expr, *gens).terms():
        result = sign(coefficient)
        if result is False:
            exponents = {str(g): int(e) for g, e in zip(gens, monomial, strict=True)}
            state = {v: exponents.get(v, 0) for v in variables}
            return Verdict.refuted(f"polynomial: coefficient {coefficient} at {state}",
                                   NegativeCoefficient("polynomial", state, str(coefficient)))
        undecided = undecided or result is None
    if undecided:
        return Verdict.undecided("polynomial: the sign of a coefficient is not decided")
    return Verdict.proven("polynomial with non-negative coefficients")


def _product_form(form: ClosedForm, variables: Sequence[str], _: Optional[PositivityRule]) -> NonnegVerdict:
    product = to_product_form(form.expression, variables)
    if product is None:
        return Verdict.undecided("no product form")
    numerator, denominator = product
    negative = ProductFormSeries(list(variables), denominator).first_negative(numerator)
    if negative is None:
        return Verdict.proven("exact (finite positivity check)")
    state = dict(zip(variables, negative[0], strict=True))
    return Verdict.refuted(f"exact: coefficient {negative[1]} at {state}",
                           NegativeCoefficient("product form", state, str(negative[1])))


def _by_construction(form: ClosedForm, variables: Sequence[str], _: Optional[PositivityRule]) -> NonnegVerdict:
    if nonneg_by_construction(form.expression, variables):
        return Verdict.proven("P / prod (c - R) with non-negative P and R")
    return Verdict.undecided("not non-negative by construction")


def _exp_log_polynomial(form: ClosedForm, variables: Sequence[str],
                        _: Optional[PositivityRule]) -> NonnegVerdict:
    names = [str(v) for v in variables]
    for name, rule in (("exponential polynomial", exp_polynomial_nonneg), ("log polynomial", log_form_nonneg)):
        result = rule(form.value, names)
        if result is True:
            return Verdict.proven(f"{name} with non-negative coefficients")
        if result is False:
            return Verdict.refuted(f"{name} with a negative coefficient",
                                   NegativeCoefficient(f"{name}: a coefficient is proven negative"))
    return Verdict.undecided("not an exponential or log polynomial")


def _independent_factors(form: ClosedForm, variables: Sequence[str],
                         rule: Optional[PositivityRule]) -> NonnegVerdict:
    factors = independent_factors(form.expression, [str(v) for v in variables])
    if factors is None:
        return Verdict.undecided("not a product over disjoint variables")
    if all(decide_nonneg(factor, variables, rule=rule).value is True for factor in factors):
        return Verdict.proven("product of non-negative factors over disjoint variables")
    return Verdict.undecided("a factor over disjoint variables is not proven non-negative")


def _rational_function_rules(form: ClosedForm, variables: Sequence[str],
                             rule: Optional[PositivityRule]) -> NonnegVerdict:
    rules: List[PositivityRule] = [RationalFunctionDenomSign(None, variables=variables)]
    if rule is not None and type(rule) is not RationalFunctionDenomSign:  # pylint: disable=unidiomatic-typecheck
        rules.append(rule)
    failures = []
    for candidate in rules:
        try:
            result = candidate.is_positive(form.expression)
        except Exception as exc:  # pylint: disable=broad-except
            failures.append(f"{candidate} failed: {exc}")
            continue
        if result is True:
            return Verdict.proven(f"rational-function rule {candidate}")
        if result is False:
            return Verdict.refuted(f"rational-function rule {candidate}: a coefficient is negative",
                                   NegativeCoefficient(f"{candidate}: a coefficient is proven negative"))
    return Verdict.undecided("; ".join(failures) or _NO_RATIONAL_RULE)


_NO_RATIONAL_RULE = "no rational-function rule decides it"


def _finite_measure(form: ClosedForm, variables: Sequence[str], _: Optional[PositivityRule]) -> NonnegVerdict:
    try:
        proven = check_series(series_form(form.expression, variables)[0], sorted(variables))[0] is True
    except Exception:  # pylint: disable=broad-except  # only a proof counts; a failure leaves it undecided
        proven = False
    if proven:
        return Verdict.proven("finite measure (non-negative coefficients and finite mass)")
    return Verdict.undecided("not proven a finite measure")


_NONNEG_CHAIN: Tuple[_NonnegRule, ...] = (_product_form, _polynomial, _by_construction, _exp_log_polynomial,
                                          _independent_factors, _rational_function_rules, _finite_measure)
"""The rules of :func:`decide_nonneg` on the closed form, in their order (module docstring)."""


def coefficient_verdict(terms: Iterable[Tuple[Coefficient, State]], variables: Collection[str],
                        complete: bool) -> NonnegVerdict:
    """
    Whether the coefficients ``terms`` (as an engine gives them, each state once) are all non-negative. ``complete``
    says that ``terms`` are all coefficients of the series (a finite series); otherwise only a negative coefficient
    decides, as the remaining coefficients are unknown.
    """
    # lazy: the search stops at the first negative coefficient (expanding is costly)
    coefficients = ((series_form(coefficient, variables)[0], state) for coefficient, state in terms)
    undecided = False
    for coefficient, state in coefficients:
        result = sign(sympy.simplify(coefficient))
        if result is False:
            valuation = {name: int(value) for name, value in state.valuations.items()}
            return Verdict.refuted(f"coefficient {coefficient} at {valuation}",
                                   NegativeCoefficient("coefficients of the engine", valuation, str(coefficient)))
        undecided = undecided or result is None
    if not complete:
        return Verdict.undecided(f"no negative coefficient among the first {SEARCH_COEFFICIENTS}")
    if undecided:
        return Verdict.undecided("the sign of a coefficient is not decided")
    return Verdict.proven("all coefficients of the finite distribution are non-negative")


def _engine_coefficients(dist: Distribution) -> NonnegVerdict:
    """The steps that read the coefficients the engine computes (module docstring)."""
    variables = dist.get_variables()
    if dist.is_finite():
        return coefficient_verdict(dist, variables, complete=True)
    try:
        return coefficient_verdict(itertools.islice(dist, SEARCH_COEFFICIENTS), variables, complete=False)
    except (ArithmeticError, NotImplementedError, ValueError, TypeError, sympy.PolynomialError) as error:
        # the series cannot be expanded on this engine: no witness
        return Verdict.undecided(f"the coefficients cannot be expanded: {error}")


def _closed_form_rules(form: ClosedForm, variables: Sequence[str], rule: Optional[PositivityRule],
                       failures: List[str]) -> NonnegVerdict:
    """The rules of :data:`_NONNEG_CHAIN` on ``form``; the first decided verdict, else undecided. The rules that
    raised are added to ``failures``."""
    for step in _NONNEG_CHAIN:
        try:
            verdict = step(form, variables, rule)
        except Exception as exc:  # pylint: disable=broad-except
            failures.append(f"{step.__name__.strip('_').replace('_', ' ')} failed: {exc}")
            continue
        if verdict.value is not None:
            return verdict
        if step is _rational_function_rules and verdict.reason != _NO_RATIONAL_RULE:
            failures.append(verdict.reason)  # the rules that raised
    return Verdict.undecided("no rule decides it")


def _with_state(verdict: NonnegVerdict, form: ClosedForm) -> NonnegVerdict:
    """A refutation whose rule names no state (the dominant root rule, the log form) gets the state of a negative
    coefficient among the engine's first coefficients, if the form has a distribution and one is found there; the
    verdict and its reason stay the rule's."""
    if verdict.value is not False or (verdict.witness is not None and verdict.witness.state is not None) \
            or form.distribution is None:
        return verdict
    found = _engine_coefficients(form.distribution)
    if found.value is not False or found.witness is None:
        return verdict
    return Verdict(False, f"{verdict.reason}; {found.reason}", found.witness)


def decide_nonneg(function: Function, variables: Sequence[str], *,
                  rule: Optional[PositivityRule] = None) -> NonnegVerdict:
    """
    Whether every coefficient of the power series of ``function`` in ``variables`` is non-negative (other symbols
    are parameters, real numbers of unknown sign): proven, refuted with a :class:`NegativeCoefficient`, or
    undecided. ``rule`` is the positivity rule configured as the candidate filter of the synthesis; it is tried
    after the rules of the chain (module docstring).
    """
    form = ClosedForm.of(function)
    variables = [str(v) for v in variables]
    failures: List[str] = []
    verdict = _closed_form_rules(form, variables, rule, failures)
    if verdict.value is not None:
        return _with_state(verdict, form)
    lowest = form.lowest_terms
    if lowest is not None:
        verdict = _closed_form_rules(lowest, variables, rule, [])
        if verdict.value is not None:
            return _with_state(Verdict(verdict.value, f"in lowest terms: {verdict.reason}", verdict.witness), form)
    if form.distribution is not None:
        verdict = _engine_coefficients(form.distribution)
        if verdict.value is not None:
            return verdict
    return Verdict.undecided("no rule decides it" + (f" ({'; '.join(failures)})" if failures else ""))


def leq(lower: Function, upper: Function, variables: Sequence[str], *, names: Tuple[str, str] = ("f", "g"),
        rule: Optional[PositivityRule] = None) -> NonnegVerdict:
    """
    ``lower ⪯ upper`` coefficient-wise, i.e. :func:`decide_nonneg` of ``upper - lower``; the reason names both sides
    by ``names``. For two distributions (or their closed forms), the engine computes the difference, and equality
    and :func:`dominates_finite` decide too (module docstring); otherwise SymPy subtracts the closed forms, and the
    chain reads the difference also in lowest terms.
    """
    lower_form, upper_form = ClosedForm.of(lower), ClosedForm.of(upper)
    lower_name, upper_name = names
    lower_dist, upper_dist = lower_form.distribution, upper_form.distribution
    if lower_dist is not None and upper_dist is not None and lower_dist.decide_equal(upper_dist) is True:
        return Verdict.proven(f"{lower_name} ⪯ {upper_name}: they are equal")
    difference: Function = ClosedForm.of(upper_dist - lower_dist) \
        if lower_dist is not None and upper_dist is not None else upper_form.expression - lower_form.expression
    verdict = decide_nonneg(difference, variables, rule=rule)
    if verdict.value is None and lower_dist is not None and upper_dist is not None \
            and _finite_below_nonneg(lower_dist, upper_form, variables, rule):
        return Verdict.proven(f"{lower_name} ⪯ {upper_name}: the finite {lower_name} lies below the non-negative "
                              f"{upper_name} on its support")
    return Verdict(verdict.value, f"{lower_name} ⪯ {upper_name}: {verdict.reason}", verdict.witness)


def _finite_below_nonneg(lower: Distribution, upper: ClosedForm, variables: Sequence[str],
                         rule: Optional[PositivityRule]) -> bool:
    """A finite ``lower`` below an infinite ``upper`` with non-negative coefficients that dominates it on the finite
    support of ``lower`` (:func:`dominates_finite`)."""
    assert upper.distribution is not None
    return lower.is_finite() and not upper.distribution.is_finite() \
        and decide_nonneg(upper, variables, rule=rule).value is True \
        and dominates_finite(lower, upper.distribution) is True


def dominates_finite(lower: Distribution, upper: Distribution) -> Optional[bool]:
    """
    For a finite ``lower``: True if ``lower <= upper`` follows from the coefficients of ``upper`` at the finitely
    many states of ``lower``, given that ``upper`` has non-negative coefficients. None if a coefficient of ``upper``
    cannot be computed or a sign is not proven; never False (the caller refutes on the difference).
    """
    variables = lower.get_variables()
    for probability, state in lower:
        coefficient, _ = series_form(probability, variables)
        try:
            upper_coefficient = upper.get_probability_of(state_to_equality_expression(state.valuations))
        except (ArithmeticError, NotImplementedError, ValueError) as error:
            del error
            return None
        upper_expr, _ = series_form(upper_coefficient, variables)
        if sign(sympy.simplify(upper_expr - coefficient)) is not True:
            return None
    return True


def _mass_of_product_form(form: ClosedForm, variables: Sequence[str]) -> MassVerdict:
    product = to_product_form(form.expression, variables)
    if product is None:
        return MassVerdict(Verdict.undecided("no product form"))
    numerator, denominator = product
    mass = ProductFormSeries(list(variables), denominator).mass(numerator)
    if isinstance(mass, float):  # math.inf: the series diverges
        return MassVerdict(Verdict.refuted("product form: the series diverges at 1",
                                           "a factor 1 - r·X^p with r >= 1 has a non-zero tail"))
    return MassVerdict(Verdict.proven("product form (exact)"), sympy.Rational(mass.numerator, mass.denominator))


def _mass_of_factors(form: ClosedForm, variables: Sequence[str]) -> MassVerdict:
    factors = independent_factors(form.expression, list(variables))
    if factors is None:
        return MassVerdict(Verdict.undecided("not a product over disjoint variables"))
    masses = [decide_finite_mass(factor, variables) for factor in factors]
    if all(mass.verdict.value is True for mass in masses):
        return MassVerdict(Verdict.proven("product of factors over disjoint variables with finite masses"),
                           sympy.Mul(*(mass.value for mass in masses)))
    # a non-zero factor with non-negative coefficients has positive mass
    refuted = [mass for mass in masses if mass.verdict.value is False]
    if refuted and all(mass.verdict.value is not None for mass in masses):
        witness = refuted[0].verdict.witness
        assert witness is not None  # a refutation has a witness (Verdict)
        return MassVerdict(Verdict.refuted("a factor over disjoint variables has infinite mass", witness))
    return MassVerdict(Verdict.undecided("the mass of a factor over disjoint variables is not decided"))


def _mass_of_exp_log(form: ClosedForm, variables: Sequence[str]) -> MassVerdict:
    names = list(variables)
    if entire_exp_polynomial(form.value, names):
        return MassVerdict(Verdict.proven("entire exponential polynomial"),
                           exp_polynomial_value_at_one(form.value, names))
    logarithmic = log_form_mass(form.value, names)
    if logarithmic is None or logarithmic[0] is None:
        return MassVerdict(Verdict.undecided("not an exponential or log polynomial"))
    if logarithmic[0]:
        return MassVerdict(Verdict.proven("log polynomial"), logarithmic[1])
    return MassVerdict(Verdict.refuted("log polynomial with infinite mass", "the log polynomial diverges at 1"))


def _mass_by_pringsheim(form: ClosedForm, variables: Sequence[str]) -> MassVerdict:
    expr, names = form.value, set(variables)
    if any(s.name not in names for s in expr.free_symbols):
        return MassVerdict(Verdict.undecided("the function has parameters"))
    t = sympy.Symbol("t__mass", positive=True)
    f = sympy.cancel(sympy.together(expr.subs({s: t for s in expr.free_symbols})))
    if not f.is_rational_function(t):
        return MassVerdict(Verdict.undecided("the closed form is not rational, and evaluating it at 1 is only "
                                             "sound inside the radius of convergence"))
    poly = sympy.Poly(sympy.fraction(f)[1], t)
    if poly.eval(0) == 0:
        return MassVerdict(Verdict.undecided("the diagonal is no power series (a pole at 0)"))
    if poly.count_roots(0, 1) > 0:
        return MassVerdict(Verdict.refuted("Pringsheim: the diagonal has a pole in (0, 1]",
                                           "the reduced denominator of f(t) = F(t, …, t) has a root in (0, 1]"))
    return MassVerdict(Verdict.proven("Pringsheim (no pole of the diagonal in (0, 1])"), sympy.nsimplify(f.subs(t, 1)))


_MASS_CHAIN: Tuple[Callable[[ClosedForm, Sequence[str]], MassVerdict], ...] = (
    _mass_of_product_form, _mass_of_factors, _mass_of_exp_log, _mass_by_pringsheim)
"""The rules of :func:`decide_finite_mass` in their order (module docstring)."""


def decide_finite_mass(function: Function, variables: Sequence[str]) -> MassVerdict:
    """
    Whether a generating function with non-negative coefficients (the caller has proven this) has finite mass
    ``F(1, …, 1)``, and its value when it has (module docstring). Undecided for parameters and other forms.
    """
    form = ClosedForm.of(function)
    variables = [str(v) for v in variables]
    reasons = []
    for step in _MASS_CHAIN:
        try:
            result = step(form, variables)
        except Exception as exc:  # pylint: disable=broad-except
            reasons.append(f"{step.__name__.strip('_').replace('_', ' ')} failed: {exc}")
            continue
        if result.verdict.value is not None:
            return result
        reasons.append(result.verdict.reason)
    return MassVerdict(Verdict.undecided(reasons[-1] if reasons else "no rule decides it"))
