"""
The shared logic of generating functions, second layer (#511): filters and the queries computed with them
(probabilities, expected values).
"""
from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union


from prodigy.language import Binop, BinopExpr, BoolLitExpr, Expr, NatLitExpr, Unop, UnopExpr, VarExpr
from prodigy.language.checks import check_is_constant_constraint, has_variable, modulus_condition
from prodigy.language.engine_text import engine_text_of
from prodigy.language.evaluation import holds_in, is_natural_expression, position_among_naturals, value_in
from prodigy.language.operations import state_to_equality_expression
from prodigy.language.ppy_parser import parse_ppy_expr
from prodigy.language.syntax_errors import ProgramSyntaxError
from prodigy.distribution.errors import NonFiniteMarginalError
if TYPE_CHECKING:  # pragma: no cover
    from prodigy.distribution.gf.generating_function import GeneratingFunction
from prodigy.distribution.result import Result
from prodigy.distribution.values import State
from prodigy.distribution.terms import (computed_term, constant_value, is_true, replace_term, spelled,
                                        substitute_value, variables_of)
from prodigy.distribution.gf.messages import in_programs_terms
from prodigy.distribution.gf.base import PGFBase
from prodigy.distribution.gf.rules.algebraic_comparison import filter_difference_algebraic
from prodigy.distribution.gf.rules.independent_comparison import (DEPENDENT, NOT_A_DIFFERENCE,
                                                                   ComparisonNotImplemented, filter_difference)
from prodigy.distribution.gf.rules.linear_guards import difference_comparison, natural_guard, normalize_guard


CASE_SPLIT_LIMIT = 1000
"""The most values of one variable that the case split of :meth:`PGFFiltering._filter_by_cases` enumerates."""


_FLIPPED = {Binop.LT: Binop.GT, Binop.LEQ: Binop.GEQ, Binop.GT: Binop.LT, Binop.GEQ: Binop.LEQ, Binop.EQ: Binop.EQ}
"""A comparison read from the other side: ``c < x`` is ``x > c``."""

_COMPLEMENT = {Binop.GT: Binop.LEQ, Binop.GEQ: Binop.LT, Binop.LT: Binop.GEQ, Binop.LEQ: Binop.GT}
"""The negation of a comparison."""


class PGFFiltering(PGFBase):  # pylint: disable=abstract-method  # a layer of GeneratingFunction
    """Filters of generating functions and the queries computed with them."""

    def split(self, guard: Expr) -> Tuple[GeneratingFunction, GeneratingFunction]:
        """The parts where ``guard`` holds and where it does not. The second is ``self`` minus the first, except for
        a tail ``x > c`` or ``x >= c`` of a variable: then it is the filter of ``x <= c`` or ``x < c``, the same
        terms (the two comparisons partition the states), which an engine with its own tail filter (#614) gets
        without cancelling the tail against ``self``."""
        satisfied = self.restrict(guard)
        complement = self._complement_of_tail(guard)
        if complement is not None:
            return satisfied, self.restrict(complement)
        return satisfied, self._subtract(satisfied)

    def _complement_of_tail(self, guard: Expr) -> Optional[Expr]:
        """``x <= c`` for the guard ``x > c`` and ``x < c`` for ``x >= c`` (either side; ``c`` a constant), else
        None."""
        if not check_is_constant_constraint(guard, self.parameters) or modulus_condition(guard) is not None:
            return None
        relation = guard.operator if isinstance(guard.lhs, VarExpr) else _FLIPPED[guard.operator]
        if relation not in (Binop.GT, Binop.GEQ):
            return None
        return BinopExpr(_COMPLEMENT[guard.operator], guard.lhs, guard.rhs)

    def mass_of(self, condition: Union[Expr, str]) -> Result:

        expr = condition
        if isinstance(expr, str):
            expr = parse_ppy_expr(expr)
        with self._declared_context():
            try:
                filtered = self._filter_by_cases(expr)
            except NotImplementedError as error:
                filtered = self._query_marginal(expr, error)._filter_by_cases(expr)  # pylint: disable=protected-access
            # the mass of the filtered measure, proven outside analyses (#398)
            filtered._require_convergent_evaluation(set(), f"Pr[{expr}]")  # pylint: disable=protected-access
            return filtered._mass_result()  # pylint: disable=protected-access

    def _query_marginal(self, expression: Expr, error: NotImplementedError) -> GeneratingFunction:
        names = variables_of(expression) & self.variables
        if not names or names == self.variables:
            raise error
        try:
            return self.finite_marginal(*sorted(names))
        except NonFiniteMarginalError:
            raise error from None

    def integral(self, expression: Union[Expr, str]) -> Result:
        with self._declared_context():
            return self.read_result(self._expected_value(expression))

    def _expected_value(self, expression: Union[Expr, str]) -> str:
        """:meth:`integral` in the context of this object, as engine text."""
        parsed: Union[Expr, str] = expression
        if isinstance(expression, str):
            try:
                parsed = parse_ppy_expr(expression)
            except ProgramSyntaxError:
                # not in the .ppy syntax (e.g. `x^2`): the engine reads it itself
                return self._checked_expected_value_of(expression)
        assert not isinstance(parsed, str)
        try:
            extended, replaced, _ = self._without_computed_terms(parsed)
        except NotImplementedError as error:
            marginal = self._query_marginal(parsed, error)
            extended, replaced, _ = marginal._without_computed_terms(parsed)  # pylint: disable=protected-access
        return extended._checked_expected_value_of(replaced)  # pylint: disable=protected-access

    def _checked_expected_value_of(self, expression: Union[Expr, str]) -> str:
        """:meth:`_expected_value_of` after the convergence proof of :meth:`integral`."""
        self._require_convergent_evaluation(set(), f"The expected value of {expression}")
        return self._expected_value_of(expression)

    def restrict_to(self, state: State) -> GeneratingFunction:

        if not state.valuations.keys() <= self.variables:
            raise ValueError("Unknown variable in state")

        res = self._pgf()
        for var, val in state.items():
            res = res._restrict_relation(var, Binop.EQ, int(val))  # pylint: disable=protected-access
        return res

    def _filter_constant(self, condition: BinopExpr) -> GeneratingFunction:
        """
        The filter of a comparison of a variable with a constant (`x < 5/2`, `3 >= x`, `x = 1/2`), normalised
        for every engine to the hook :meth:`_restrict_relation` with `=`, `<=`, `>` or `>=` and a natural bound
        (#511, P4d; #614):
        the comparison is turned to `x op c`, `c` is evaluated exactly (:func:`~prodigy.language.evaluation.value_in`)
        and rounded for a natural `x` (:func:`~prodigy.distribution.gf.rules.linear_guards.natural_guard`: `x < c` is
        `x < ceil(c)`, `x <= c` is `x <= floor(c)`, `x = c` holds nowhere unless `c` is a natural number), then
        `x < n` is `x <= n - 1`; the engine computes `x > n` and `x >= n` as it can (a complement or its own filter).
        """
        if isinstance(condition.lhs, VarExpr):
            variable, relation, bound_expression = condition.lhs.var, condition.operator, condition.rhs
        else:
            assert isinstance(condition.rhs, VarExpr)
            variable, relation, bound_expression = condition.rhs.var, _FLIPPED[condition.operator], condition.lhs
        bound = position_among_naturals(value_in(bound_expression, {}))
        if bound is None:
            raise ValueError(f"Cannot filter for {spelled(condition)}: the bound is not a constant number")
        guard = natural_guard(VarExpr(variable), relation, bound)
        if not isinstance(guard, BinopExpr):
            return self.restrict(guard)  # always or never
        assert isinstance(guard.rhs, NatLitExpr)
        if guard.operator == Binop.LT:  # x < n as x <= n - 1 (n > 0)
            return self._restrict_relation(variable, Binop.LEQ, guard.rhs.value - 1)
        return self._restrict_relation(variable, guard.operator, guard.rhs.value)

    def _filter_by_cases(self, condition: Expr) -> GeneratingFunction:
        """
        ``self.filter(condition)``; if no filter rule applies to `condition` (e.g. ``x + y < 3`` where ``y`` has
        infinite support), the condition is split into cases over the values of a variable with a finite support
        (at most :data:`CASE_SPLIT_LIMIT` values): the filter is the sum over the values ``v`` of ``x`` of the
        filter of ``x = v`` and ``condition[x := v]`` (#306). The cases are disjoint, so the sum is exact. Raises
        the filter's NotImplementedError if no variable of the condition has such a support. Used by
        :meth:`mass_of`; guards of ``if`` and ``while`` use :meth:`restrict` (#507).
        """
        try:
            return self.restrict(condition)
        except NotImplementedError as error:
            for name in sorted(variables_of(condition) & self.variables):
                support = self.finite_values(name)
                if support is None:
                    continue
                values = sorted({int(state.valuations[name]) for _, state in support})
                if len(values) > CASE_SPLIT_LIMIT:
                    continue
                cases = [substitute_value(condition, name, value) for value in values]
                if any(case is None for case in cases):
                    break
                total: Optional[GeneratingFunction] = None
                for value, case in zip(values, cases, strict=True):
                    assert case is not None
                    part = self._restrict_relation(name, Binop.EQ, value)._filter_by_cases(case)  # pylint: disable=protected-access
                    total = part if total is None else total + part
                if total is not None:
                    return total
            raise error

    def restrict(self, condition: Expr) -> GeneratingFunction:
        connective = self._filter_connective(condition)
        if connective is not None:
            return connective

        # A parameter is an unknown constant: whether `x < p` holds in a state depends on its value, which
        # the generating function does not fix. The engines read it as 0 or did not terminate (#361).
        parameters = sorted(variables_of(condition) & self.parameters)
        if parameters:
            raise NotImplementedError(
                f"Not implemented: the condition {spelled(condition)} depends on the parameter(s) "
                f"{', '.join(parameters)}, whose values are unknown, so it is not decided in any state.")

        # Floor divisions and subtractions (monus) are computed into fresh variables first, e.g.
        # x // 2 < 3 becomes t < 3 for t := x // 2 (an exact update); t is a function of the state,
        # so it can be dropped again
        if computed_term(condition, self.variables) is not None:
            return self._filter_computed_terms(condition)
        return self._filter_comparison(condition)

    def _filter_connective(self, condition: Expr) -> Optional[GeneratingFunction]:
        """The filter of a Boolean literal, `and`, `or`, `not` or a `bool` variable, from the filters of the
        parts; None for any other condition."""
        if isinstance(condition, BoolLitExpr):
            return self._pgf() if condition.value else self.parse("0", *self.variables)
        if isinstance(condition, BinopExpr) and condition.operator == Binop.AND:
            return self.restrict(condition.lhs).restrict(condition.rhs)
        if isinstance(condition, BinopExpr) and condition.operator == Binop.OR:
            filtered_left = self.restrict(condition.lhs)
            try:
                return filtered_left + self.restrict(condition.rhs) - filtered_left.restrict(condition.rhs)
            except ZeroDivisionError:
                # the right side is evaluated only where the left one does not hold (`y == 0 or x < 1/y`)
                return filtered_left + (self - filtered_left).restrict(condition.rhs)
        if isinstance(condition, VarExpr):
            # a bool variable as condition: it holds where the variable is 1, i.e. not 0
            return self.restrict(is_true(condition))
        if isinstance(condition, UnopExpr):
            if condition.operator == Unop.NEG:
                return self - self.restrict(condition.expr)
            raise SyntaxError(f"We do not support filtering for {condition.operator} expressions.")
        return None

    def _filter_computed_terms(self, condition: Expr) -> GeneratingFunction:
        """The filter of a condition with floor divisions or subtractions, on the distribution extended by
        their values (:meth:`_replace_computed_terms`), which are summed out again."""
        extended, replaced, fresh, names = self._replace_computed_terms(condition)
        try:
            filtered = extended.restrict(replaced)
        except (NotImplementedError, NonFiniteMarginalError, ValueError) as error:
            # the guard names the fresh variables; the program wrote the terms (#425)
            raise in_programs_terms(error, names) from error
        if not fresh:
            return filtered
        # summing out the fresh variables evaluates at 1 (#427)
        filtered._require_convergent_evaluation(  # pylint: disable=protected-access
            filtered.variables - set(fresh), f"The filter of {spelled(condition)}", names)
        return filtered._eliminate(*fresh)  # pylint: disable=protected-access

    def _filter_comparison(self, condition: Expr) -> GeneratingFunction:
        """The filter of a comparison without computed terms and parameters: linear guards are normalised, constant
        ones decided, modulus conditions and comparisons with constants filtered exactly, finite distributions
        searched, and otherwise the finite supports unfolded or a difference of two variables filtered."""
        # Linear comparisons are evaluated exactly, e.g. 1/2*x < 2 becomes x < 4
        normalized = normalize_guard(condition, self.variables)
        if normalized is not None and normalized != condition:
            return self.restrict(normalized)

        if isinstance(condition,
                      BinopExpr) and not has_variable(condition, None):
            return self.restrict(BoolLitExpr(holds_in(condition, {})))

        if isinstance(condition, BinopExpr) and not variables_of(condition) <= self.variables | self.parameters:
            raise ValueError(
                f"Cannot filter based on the expression {str(condition)} because it contains unknown variables"
            )

        # Modulo extractions
        modulus = modulus_condition(condition)
        if modulus is not None:
            if modulus.modulus.value == 0:
                raise ZeroDivisionError(f"Modulo by zero in {spelled(condition)}")
            if modulus.remainder.value >= modulus.modulus.value:
                return self.restrict(BoolLitExpr(False))
            return self._restrict_residue(
                engine_text_of(modulus.variable),
                engine_text_of(modulus.modulus))[modulus.remainder.value]

        # Constant expressions
        if check_is_constant_constraint(condition, self.parameters):
            return self._filter_constant(condition)

        return self._filter_by_search(condition)

    def _filter_by_search(self, condition: Expr) -> GeneratingFunction:
        """The filter of any other condition: by exhaustive search on a finite distribution, else by unfolding the
        finite supports of its variables or, for two variables with infinite supports, as a difference
        (:meth:`_filter_difference`)."""
        # all other conditions given that the Generating Function is finite (exhaustive search)
        if self.has_finite_support():
            return self._exhaustive_search(condition)

        # Worst case: infinite Generating function and  non-standard condition.
        # Here we try marginalization and hope that the marginal is finite so we can do
        # exhaustive search again. If this is not possible, we raise an NotComputableException
        try:
            expression = self._explicit_state_unfolding(condition)
        except (NotImplementedError, NonFiniteMarginalError) as error:
            # two variables with infinite support: exact if they are independent (#243). The filter is
            # an identity of formal power series, so it also applies to measures with infinite mass,
            # where the case split over values fails (#366)
            return self._filter_difference(condition, error)
        return self.restrict(expression)

    def _filter_difference(self, condition: Expr,
                           error: NotImplementedError | NonFiniteMarginalError) -> GeneratingFunction:
        """
        Filters a comparison of two variables such as `x < y + c` exactly if the generating
        function is a product of a rational function in x and a rational function in y (given the
        other variables, see :mod:`prodigy.distribution.gf.rules.independent_comparison`). Raises a
        :class:`ComparisonNotImplemented` naming the reason for every other comparison of several
        variables, and `error` (from the unfolding of finite supports) for all other conditions.
        """
        comparison = difference_comparison(condition, self.variables)
        if isinstance(comparison, BoolLitExpr):
            return self.restrict(comparison)
        if comparison is None:
            if isinstance(error, NotImplementedError) and isinstance(condition, BinopExpr) \
                    and len(variables_of(condition) & self.variables) >= 2:
                raise ComparisonNotImplemented(engine_text_of(condition), NOT_A_DIFFERENCE) from error
            raise error
        function = self._sympy_expression()
        try:
            filtered = self._from_sympy_expression(filter_difference(function, comparison, engine_text_of(condition)))
        except ComparisonNotImplemented as not_independent:
            if not_independent.reason != DEPENDENT:
                raise
            # dependent variables: the residue method, whose result may be algebraic (not rational)
            filtered = self._from_sympy_expression(filter_difference_algebraic(
                function, comparison, self.variables, engine_text_of(condition)))
        return self - filtered if comparison.complement else filtered

    def _without_computed_terms(self, expression: Expr) -> Tuple[GeneratingFunction, Expr, List[str]]:
        dist, expression, fresh, _ = self._replace_computed_terms(expression)
        return dist, expression, fresh

    def _replace_computed_terms(self, expression: Expr) -> Tuple[GeneratingFunction, Expr, List[str], Dict[str, str]]:
        """:meth:`_without_computed_terms`, and the program text of each fresh variable's term (#425)."""
        dist: GeneratingFunction = self._pgf()
        fresh: List[str] = []
        names: Dict[str, str] = {}
        term = computed_term(expression, self.variables)
        while term is not None:
            constant = constant_value(term)
            if constant is not None:
                replacement: Expr = NatLitExpr(int(constant))
            else:
                name = dist.fresh_variable()
                dist = dist.with_variables(*dist.variables, name).assign(name, term)
                fresh.append(name)
                # a term inside this one was replaced before: name it as written, too
                names[name] = engine_text_of(in_programs_terms(ValueError(spelled(term)), names))
                replacement = VarExpr(name)
            expression = replace_term(expression, term, replacement)
            term = computed_term(expression, dist.variables)
        return dist, expression, fresh, names

    def _explicit_state_unfolding(self, condition: Expr) -> Expr:
        """
        Checks whether one side of the condition has only finitely many valuations and explicitly creates a new
        condition which is the disjunction of each individual evaluations.

        :param condition: The condition to unfold.

        :return: The disjunction condition of explicitly encoded state conditions.
        """
        if not isinstance(condition, BinopExpr) or condition.operator not in _FLIPPED:
            raise NotImplementedError(
                f"The guard {condition} is not implemented on infinite generating functions: guards "
                "built from comparisons of variables and numbers are")
        # The side whose variables take finitely many values is unfolded: the right-hand side if
        # possible (`left_side_original`: the left-hand side stays in the condition), else the left.
        # Only the values of the side matter, not their mass, so its finite support is unfolded
        # (#249), not its marginal: a marginal that is not a finite measure (infinite mass) says
        # nothing about these values (e.g. `zoo`, a constant, would claim the single value 0, #242),
        # and in the marginal of a signed measure the mass of a value can cancel to 0.
        marginal: Optional[GeneratingFunction] = None
        for left_side_original, side in ((True, condition.rhs), (False, condition.lhs)):
            syms = sorted(variables_of(side))
            if not syms:
                continue
            marginal = self.finite_values(*syms)
            if marginal is not None:
                break
        if marginal is None:
            for side in (condition.rhs, condition.lhs):
                syms = sorted(variables_of(side))
                if syms:
                    # raises NonFiniteMarginalError on a measure with infinite mass; nothing is computed
                    # from the marginal, so one that is only not proven to converge (#393) does not keep
                    # the guard from the formal comparison (`_filter_difference`)
                    self.finite_marginal(*syms, proof=False)
            # We are not able to marginalize into a finite amount of states! -> FAIL filtering.
            raise NotImplementedError(
                f"The guard {condition} is not implemented on infinite generating functions: neither side "
                "takes finitely many values, so the guard cannot be unfolded into finitely many cases")

        # One case per state of the variables of the unfolded side: these values and the comparison with its value there
        original = condition.lhs if left_side_original else condition.rhs
        relation = condition.operator if left_side_original else _FLIPPED[condition.operator]
        cases = [BinopExpr(Binop.AND, state_to_equality_expression(state.valuations),
                           self._compared_with_value(original, relation, value_in(side, state.valuations), condition))
                 for _, state in marginal]
        return functools.reduce(lambda left, right: BinopExpr(Binop.OR, left, right), cases)

    def _compared_with_value(self, side: Expr, relation: Binop, value: Expr, condition: Expr) -> Expr:
        """
        The comparison ``side relation value`` for a number ``value`` (:func:`~prodigy.language.evaluation.value_in`),
        which is not rounded: it may be negative, fractional or irrational. If ``side`` is a natural number in every
        state, only the position of ``value`` among the natural numbers matters, and the result compares with a
        natural number (:func:`~prodigy.distribution.gf.rules.linear_guards.natural_guard`). Otherwise ``value`` must be
        rational, and the linear guards are scaled to natural numbers (:func:`normalize_guard`).
        """
        exact = constant_value(value)
        if exact is not None and exact.denominator == 1 and exact >= 0:
            return BinopExpr(relation, side, NatLitExpr(exact.numerator))
        if is_natural_expression(side, self.variables):
            position = position_among_naturals(value)
            if position is not None:
                return natural_guard(side, relation, position)
        elif exact is not None:
            return BinopExpr(relation, side, value)
        raise NotImplementedError(
            f"The guard {condition} is not implemented on infinite generating functions: the comparison with the "
            f"value {value} is not computed")
