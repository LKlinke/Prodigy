"""
The GiNaC engine :class:`GinacGF` (#511): the CAS hooks of :class:`~prodigy.distribution.gf.hooks.PGFHooks`
on the bindings ``prodigy_ginac``, and the factory of the common distributions (``GinacGF.geometric(…)``).
The case analysis of the operations is the shared logic of
:class:`~prodigy.distribution.gf.generating_function.GeneratingFunction`.
"""
from __future__ import annotations

import itertools
import operator as ops
import re

from typing import (cast, AbstractSet, Any, Callable, Dict, FrozenSet, Iterator, List, Optional, Set, Tuple,
                    Type, TypeVar, Union)

import prodigy_ginac
from sympy import Expr as Expr_, Symbol, parse_expr
from sympy.parsing.sympy_parser import convert_xor, standard_transformations

from prodigy.distribution import result as results
from prodigy.distribution.gf.rules.negative_values import can_be_negative, operand
from prodigy.distribution.result import NotRepresentable, Result
from prodigy.distribution.gf.rules.roots_of_unity import require_single_valued
from prodigy.distribution.distribution import Operand
from prodigy.distribution.errors import NonFiniteMarginalError
from prodigy.distribution.values import MarginalType, State, canonical_order
from prodigy.distribution.gf.generating_function import GeneratingFunction
from prodigy.language import Binop, Expr, MathFunction, VarExpr

from prodigy.util.order import default_monomial_iterator
from prodigy.language.engine_text import engine_text_of


Tree = Tuple[Any, ...]
"""An expression tree of the bindings (``prodigy_ginac.expression_tree``): nested tuples whose first entry is the
kind of the node (``add``, ``mul``, ``power``, ``symbol``, ``integer``, ``rational``, ``float``, ``complex``,
``constant``, ``function``, ``unknown``)."""

_CONSTANTS = {"Euler": "Euler's constant", "Catalan": "Catalan's constant"}
"""GiNaC's constants other than π, which the language has no name for."""


def _unrepresentable(construct: str) -> Callable[[FrozenSet[str]], Expr]:
    def fail(_: FrozenSet[str]) -> Expr:
        raise results.Unrepresentable(construct)
    return fail


_SYMPY_CONSTANTS: Dict[str, Callable[[FrozenSet[str]], Expr]] = {
    "oo": lambda _: results.infinity(), "pi": results.pi, "zoo": _unrepresentable("complex infinity"),
    "nan": _unrepresentable("nan"), "NaN": _unrepresentable("nan")}
"""Names that SymPy's engine text uses for constants (GiNaC reads them as symbols)."""


def _tree_expression(tree: Tree, names: FrozenSet[str]) -> Expr:  # pylint: disable=too-many-return-statements
    """The GiNaC expression ``tree`` as an expression of the language; raises :class:`results.Unrepresentable`."""
    kind = tree[0]
    if kind == "integer":
        return results.integer(int(tree[1]))
    if kind == "rational":
        return results.rational(int(tree[1]), int(tree[2]))
    if kind == "symbol":
        if tree[1] in _SYMPY_CONSTANTS and tree[1] not in names:
            # text that the shared logic computed in SymPy (an expected value by the series rule)
            return _SYMPY_CONSTANTS[tree[1]](names)
        return results.name(tree[1])
    if kind in ("add", "mul"):
        operator = Binop.PLUS if kind == "add" else Binop.TIMES
        return results.chain(operator, [_tree_expression(child, names) for child in tree[1]])
    if kind == "power":
        return results.power(_tree_expression(tree[1], names), _tree_expression(tree[2], names))
    if kind == "constant":
        if tree[1] == "Pi":
            return results.pi(names)
        raise results.Unrepresentable(_CONSTANTS.get(tree[1]) or str(tree[1]))
    if kind == "function":
        return results.call(tree[1], [_tree_expression(child, names) for child in tree[2]])
    if kind == "float":
        raise results.Unrepresentable("float")
    if kind == "complex":
        raise results.Unrepresentable(results.COMPLEX_NUMBER)
    raise results.Unrepresentable(str(tree[1]) if len(tree) > 1 else str(kind))


def tree_result(tree: Tree, names: FrozenSet[str] = frozenset(),
                real_tree: Optional[Callable[[], Optional[Tree]]] = None) -> Result:
    """
    The GiNaC expression ``tree`` as a result (:class:`NotRepresentable` naming what the language lacks).
    ``real_tree`` gives the tree of the same value in real form (:func:`~prodigy.distribution.result.in_real_form`),
    or None if the bindings do not show its imaginary part to be 0.
    """
    try:
        return _tree_expression(tree, names)
    except results.Unrepresentable as error:
        symbols = _symbols_of(tree)
        statement = results.unrepresentable_with(error.construct, nan="nan" in symbols,
                                                 complex_infinity="zoo" in symbols,
                                                 infinite="oo" in symbols or "infinity" in symbols)
    if real_tree is None:
        return statement
    return results.in_real_form(statement, lambda: _real_result(real_tree, names))


def _real_result(real_tree: Callable[[], Optional[Tree]], names: FrozenSet[str]) -> Optional[Result]:
    """The result of the real form; None if there is none or the language cannot write it either."""
    tree = real_tree()
    if tree is None:
        return None
    try:
        return _tree_expression(tree, names)
    except results.Unrepresentable:
        return None


def real_text_tree(text: str, parameters: List[str]) -> Optional[Tree]:
    """The tree of ``text`` in real form (``prodigy_ginac.real_form``, exact), if its imaginary part is shown to be 0
    (``is_real_form`` of the rewritten text); otherwise None."""
    real = prodigy_ginac.real_form(text, parameters)
    return prodigy_ginac.expression_tree(real, parameters) if prodigy_ginac.is_real_form(real, parameters) else None


def _symbols_of(tree: Tree) -> FrozenSet[str]:
    """The names of the symbols and constants in ``tree`` (the analysis' own SymPy text writes ``oo``, ``zoo`` and
    ``nan``, which GiNaC reads as symbols)."""
    if not isinstance(tree, tuple) or not tree:
        return frozenset()
    if tree[0] in ("symbol", "constant") and len(tree) > 1:
        return frozenset({str(tree[1])})
    found: FrozenSet[str] = frozenset()
    for part in tree[1:]:
        if isinstance(part, list):
            for child in part:
                found |= _symbols_of(child)
        elif isinstance(part, tuple):
            found |= _symbols_of(part)
    return found


_T = TypeVar("_T")


def _unreadable_construct(text: str) -> str:
    """What makes engine text unreadable for GiNaC: the first function the language does not have, if any."""
    for called in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\(", text):
        if MathFunction.named(called.lower()) is None:
            return called
    return f"engine text {text}"


def _is_division_by_zero(error: ValueError) -> bool:
    """Whether the bindings raised `error` because they evaluated an expression at a pole."""
    return "division by zero" in engine_text_of(error)


def _is_singular_at_one(error: ValueError) -> bool:
    """Whether the bindings failed to evaluate a moment at 1 because of a pole or a logarithmic singularity (#371)."""
    return _is_division_by_zero(error) or "log(0)" in engine_text_of(error)


class _PrefixCoefficients:
    """The coefficients of a multivariate generating function, expanded one variable at a time: the
    coefficient of ``v0^a`` is a generating function in the other variables, and so on. The coefficients of
    every prefix ``(a, b, ...)`` are kept, and a prefix with coefficient 0 cuts off all states that extend
    it. Filtering every state on its own made the graded order (many states per level, mostly with
    probability 0) far too slow for the witness search of a comparison (#403)."""

    def __init__(self, dist: prodigy_ginac.Dist, variables: List[str], parameters: List[str]):
        self._variables = variables
        self._parameters = parameters
        # prefix -> (iterator over the coefficients in the next variable, the coefficients seen so far)
        self._expansions: Dict[Tuple[int, ...], Tuple[Any, List[Optional[prodigy_ginac.Dist]]]] = {}
        self._root = dist

    def _coefficient(self, prefix: Tuple[int, ...]) -> Optional[prodigy_ginac.Dist]:
        """The coefficient of the monomial of ``prefix`` in its variables, None if it is 0."""
        if not prefix:
            return self._root
        parent = self._coefficient(prefix[:-1])
        if parent is None:
            return None
        head = prefix[:-1]
        variable = self._variables[len(head)]
        if variable not in set(parent.get_symbols()):
            # the bindings expand only in symbols that occur: the coefficients are the parent, then 0
            return parent if prefix[-1] == 0 else None
        if head not in self._expansions:
            self._expansions[head] = (parent.coefficient_iterator(variable), [])
        iterator, seen = self._expansions[head]
        while len(seen) <= prefix[-1]:
            coefficient = prodigy_ginac.Dist(engine_text_of(iterator.next()), self._parameters)
            seen.append(None if coefficient.is_zero() == prodigy_ginac.troolean.true else coefficient)
        return seen[prefix[-1]]

    def of(self, state: Tuple[int, ...]) -> Optional[str]:
        """The probability of ``state`` (one value per variable), None if it is 0."""
        coefficient = self._coefficient(state)
        return None if coefficient is None else engine_text_of(coefficient)


# pylint: disable-next=too-many-ancestors  # the layers of GeneratingFunction and the two interfaces
class GinacGF(GeneratingFunction):
    """
    This class models a probability distribution in terms of a formal power series.
    These formal powerseries are itself provided by `prodigy` a python binding to GiNaC,
    something similar to a computer algebra system implemented in C++.
    """

    def __init__(self,
                 expression: str,
                 *variables: str | VarExpr,
                 finite: bool | None = None):
        self._variables = set(engine_text_of(var) for var in variables if engine_text_of(var) != "")
        self._parameters = set()
        for var in prodigy_ginac.find_symbols(expression):
            if var not in self._variables:
                if len(variables) > 0:
                    self._parameters.add(var)
                else:
                    self._variables.add(var)
        self._dist = prodigy_ginac.Dist(expression, list(self._parameters))
        self._finite = finite if finite is not None else self._dist.is_polynomial(
            self._variables) == prodigy_ginac.troolean.true

    @classmethod
    def from_dist(cls,
                  dist: prodigy_ginac.Dist,
                  variables: Set[str],
                  parameters: Set[str],
                  finite: bool | None = None) -> GinacGF:
        result = cls("0")
        result._dist = dist
        result._variables = set(variables)
        result._parameters = set(parameters)
        result._finite = finite if finite is not None else dist.is_polynomial(variables) == prodigy_ginac.troolean.true
        return result

    @staticmethod
    def factory() -> Type[GinacGF]:
        return GinacGF

    def _combine(self, other: GinacGF, operation: Callable[[prodigy_ginac.Dist, prodigy_ginac.Dist],
                                                           prodigy_ginac.Dist]) -> GinacGF:
        """The engine operation ``operation`` on the two functions, on the variables and parameters of both."""
        if isinstance(other, GinacGF):
            self._require_compatible_names(other)
            # pylint: disable-next=protected-access  # the other function of this engine
            return GinacGF.from_dist(operation(self._dist, other._dist), self._variables | other.get_variables(),
                                     self._parameters | other.get_parameters())
        raise TypeError(f"{type(other).__name__} is not a function of GiNaC.")

    def _add(self, other: GinacGF) -> GinacGF:
        return self._combine(other, ops.add)

    def _subtract(self, other: GinacGF) -> GinacGF:
        return self._combine(other, ops.sub)

    def _multiply(self, other: GinacGF) -> GinacGF:
        return self._combine(other, ops.mul)

    def _divide(self, other: GinacGF) -> GinacGF:
        parameters = sorted(self.get_parameters() | other.get_parameters())
        return self._combine(
            other, lambda first, second: first * prodigy_ginac.Dist(f"1/({engine_text_of(second)})", parameters))

    def __add__(self, other: Operand) -> GinacGF:
        if isinstance(other, (str, int)):
            return GinacGF.from_dist(
                self._dist + prodigy_ginac.Dist(
                    engine_text_of(other),
                    list(
                        set(prodigy_ginac.find_symbols(engine_text_of(other))) -
                        self._variables)), self._variables, self._parameters)
        elif isinstance(other, GinacGF):
            self._require_compatible_names(other)
            return GinacGF.from_dist(self._dist + other._dist,
                                 self._variables | other._variables,
                                 self._parameters | other._parameters)
        else:
            raise NotImplementedError(
                f"Addition of {self._dist} (type {type(self._dist)}) and {other} (type {type(other)} not supported.")

    def __sub__(self, other: Operand) -> GinacGF:
        if isinstance(other, (str, int)):
            return GinacGF.from_dist(
                self._dist - prodigy_ginac.Dist(
                    engine_text_of(other),
                    list(
                        set(prodigy_ginac.find_symbols(engine_text_of(other))) -
                        self._variables)), self._variables, self._parameters)
        elif isinstance(other, GinacGF):
            self._require_compatible_names(other)
            return GinacGF.from_dist(self._dist - other._dist,
                                 self._variables | other._variables,
                                 self._parameters | other._parameters)
        else:
            raise NotImplementedError(
                f"Subtraction of {self._dist} and {other} not supported.")

    def __mul__(self, other: Operand) -> GinacGF:
        if isinstance(other, (str, int)):
            return GinacGF.from_dist(
                self._dist * prodigy_ginac.Dist(
                    engine_text_of(other),
                    list(
                        set(prodigy_ginac.find_symbols(engine_text_of(other))) -
                        self._variables)), self._variables, self._parameters)
        elif isinstance(other, GinacGF):
            self._require_compatible_names(other)
            return GinacGF.from_dist(self._dist * other._dist,
                                 self._variables | other._variables,
                                 self._parameters | other._parameters)
        else:
            raise NotImplementedError(
                f"Multiplication of {type(self._dist)} and {type(other)} not supported."
            )

    def __truediv__(self, other: Operand) -> GinacGF:
        if isinstance(other, str):
            other = GinacGF(other, *self._variables)
        if isinstance(other, GinacGF):
            self._require_compatible_names(other)
            parameters = self._parameters | other._parameters
            return GinacGF.from_dist(self._dist * prodigy_ginac.Dist(f"1/({str(other)})", sorted(parameters)),
                                 self._variables | other._variables,
                                 parameters)
        raise NotImplementedError(
            f"Division of {type(self._dist)} and {type(other)} not supported.")

    def __eq__(self, other: object) -> bool:
        """Equality of the same variables and parameters and of GiNaC's canonical form of the functions. GiNaC's
        printed form is no canonical form (the order of the terms depends on how an expression was built, #418), so
        the expressions are compared by GiNaC. Semantic equality with a verdict is :meth:`is_equal`."""
        if not isinstance(other, GinacGF):
            return NotImplemented
        return self._variables == other._variables and self._parameters == other._parameters \
            and bool(self._dist == other._dist)

    def __hash__(self) -> int:
        # GiNaC's expressions have no hash that agrees with their equality, so only the names are hashed
        return hash((frozenset(self._variables), frozenset(self._parameters)))

    def _provably_equal(self, other: object) -> bool:
        """GiNaC's equality of the two functions (its canonical form), for the same variables and parameters; a text
        is read as a function of no variables. False means "not shown equal"."""
        return self == (GinacGF(other) if isinstance(other, str) else other)

    def __str__(self) -> str:
        return engine_text_of(self._dist)

    def __repr__(self) -> str:
        return self._dist.__repr__()

    def __iter__(self) -> Iterator[Tuple[str, State]]:
        if not self._finite:
            if len(self._variables) == 1:
                variable = list(self._variables)[0]
                it = self._dist.coefficient_iterator(variable)
                i = 0
                while True:
                    yield engine_text_of(it.next()), State({variable: i})
                    i += 1
            else:
                variables = sorted(self.get_variables())  # deterministic, independent of the hash seed
                coefficients = _PrefixCoefficients(self._dist, variables, sorted(self._parameters))
                for vals in default_monomial_iterator(len(variables)):
                    mass = coefficients.of(tuple(vals))
                    if mass is not None:
                        yield mass, State(dict(zip(variables, vals, strict=True)))
        else:
            # one item per state with its full coefficient since prodigy-ppl-ginac 0.0.7 (#444)
            terms: List[Tuple[str, Dict[str, int]]] = self._dist.get_terms(self._variables)
            yield from canonical_order((prob, State(vals)) for prob, vals in terms)

    def native_coefficients(self, variable: str) -> Optional[Iterator[str]]:
        # the bindings expand the series themselves, one coefficient at a time (as `__iter__` does)
        if self._finite or self._variables != {variable}:
            return None
        iterator = self._dist.coefficient_iterator(variable)
        return (engine_text_of(iterator.next()) for _ in itertools.count())

    def copy(self, deep: bool = True) -> GinacGF:
        return GinacGF.from_dist(self._dist, self._variables, self._parameters,
                             self._finite)

    def _probability_mass(self) -> str:
        return self._evaluated_mass(self._dist.mass)

    def _mass_result(self) -> Result:
        return tree_result(self._evaluated_mass(self._dist.mass_tree), self._names(),
                           lambda: real_text_tree(self._probability_mass(), sorted(self._parameters)))

    def _evaluated_mass(self, evaluate: Callable[[Set[str]], _T]) -> _T:
        """``evaluate`` (the bindings' mass as text or as a tree) of the variables that occur."""
        try:
            return evaluate(self._variables & set(self._dist.get_symbols()))
        except ValueError as error:
            if not _is_division_by_zero(error):
                raise
            # a pole at 1 (infinite or undefined mass, e.g. the test distribution of the second-order check,
            # #403) or a removable singularity whose limit GiNaC cannot take; as for marginals (#349)
            raise NonFiniteMarginalError(
                "The mass is not finite, or this engine cannot evaluate it: division by zero (a pole at 1, or a "
                f"singularity whose limit it cannot take) in {self._dist}") from error

    def _expected_value_of(self, expression: Union[Expr, str]) -> str:
        # Symbols that are neither variables nor parameters have no value: reject them, as the SymPy engine
        # does (the bindings reject them as well since prodigy-ppl-ginac 0.0.5).
        symbols = self._find_symbols(engine_text_of(expression))
        if not symbols & self._variables:
            return engine_text_of(expression)
        if not symbols <= self._variables | self._parameters:
            raise ValueError(f"Cannot compute expected value of {expression} because it contains unknown symbols")
        # A variable that does not occur in the generating function is 0 in every state, but the bindings
        # do not know it as a variable; substitute its value.
        absent = (symbols & self._variables) - set(self._dist.get_symbols())
        text = engine_text_of(expression)
        if absent:
            text = re.sub(r"\b(" + "|".join(sorted(map(re.escape, absent))) + r")\b", "0", text)
        try:
            return self._dist.E(text)
        except ValueError as error:
            if not _is_singular_at_one(error):
                raise
        # The bindings evaluate the moments at 1 and fail at a pole (#227) or at log(0) for a logarithmic
        # generating function (#371), e.g. an infinite expected value.
        # The shared rule takes the limit from below, which is the value of the series (Abel's theorem), on the
        # closed form read by SymPy (the bindings' marginal would evaluate at the pole as well).
        return self._series_expected_value(text, self._sympy_expression())

    # Results (#572, PR 7b)

    def _names(self) -> FrozenSet[str]:
        return frozenset(self._variables | self._parameters)

    @classmethod
    def result_of_text(cls, text: str, names: AbstractSet[str] = frozenset()) -> Result:
        if results.float_in_text(text):
            return NotRepresentable("float")
        try:
            # the analysis' own SymPy computations write powers with ** (GiNaC's parser reads ^ only)
            tree = prodigy_ginac.expression_tree(text.replace("**", "^"), [])
        except ValueError:
            return NotRepresentable(_unreadable_construct(text))
        return tree_result(tree, frozenset(names), lambda: real_text_tree(text.replace("**", "^"), []))

    def to_expression(self) -> Result:
        return tree_result(prodigy_ginac.expression_tree(self._dist), self._names(), self._real_tree)

    def _real_tree(self) -> Optional[Tree]:
        """The tree of the generating function in real form (``Dist.real_form``), if the bindings show its imaginary
        part to be 0."""
        real = self._dist.real_form()
        return prodigy_ginac.expression_tree(real) if real.is_real_form() else None

    def canonical(self) -> GinacGF:
        return GinacGF.from_dist(self._dist.canonical(), self._variables, self._parameters, self._finite)

    @classmethod
    def from_expression(cls, expression: Expr, *variables: str) -> GinacGF:
        return GinacGF(engine_text_of(expression), *variables)

    def _normalize(self) -> GinacGF:
        return GinacGF.from_dist(self._dist.normalize(), self._variables, self._parameters)

    def get_variables(self) -> Set[str]:
        return set(self._variables)

    def get_parameters(self) -> Set[str]:
        return set(self._parameters)

    def _find_symbols(self, expr: str) -> Set[str]:
        return set(prodigy_ginac.find_symbols(expr))

    def get_symbols(self) -> Set[str]:
        return set(self._dist.get_symbols())

    @staticmethod
    def evaluate(expression: str, state: State) -> int:
        return prodigy_ginac.evaluate(expression, state.valuations)

    def _exhaustive_search(self, condition: Expr) -> GinacGF:
        res = prodigy_ginac.Dist('0')
        for prob, state in self:
            if self.evaluate_condition(condition, state):
                # a coefficient with parameters is a sum: in parentheses (#444)
                res += prodigy_ginac.Dist(f"({prob}) * {state.to_monomial()}", sorted(self._parameters))
        return GinacGF.from_dist(res,
                             self._variables,
                             self._parameters,
                             finite=True)

    def _filter_relation(self, variable: str, relation: Binop, bound: int) -> GinacGF:
        filtered = (self._dist.filterLeq if relation == Binop.LEQ else self._dist.filterEq)(variable, str(bound))
        return GinacGF.from_dist(filtered, self._variables, self._parameters)

    def _arithmetic_progression(self, variable: str,
                                modulus: str) -> List[GinacGF]:
        """
        Creates a list of subdistributions where at list index i, the `variable` is congruent i modulo `modulus`.
        """
        if not self._finite:
            require_single_valued(self._sympy_function(), variable, f"{variable} % {modulus}")
        return [
            GinacGF.from_dist(dist, self._variables, self._parameters)
            for dist in self._dist.arithmetic_progression(variable, modulus)
        ]

    def is_literally_zero(self) -> bool:
        res = self._dist.is_zero()
        if res == prodigy_ginac.troolean.false:
            return False
        elif res == prodigy_ginac.troolean.true:
            return True
        else:
            raise ValueError('Cannot determine whether this GinacGF is zero')

    def has_finite_support(self) -> bool:
        return self._finite

    def get_fresh_variable(
            self, exclude: Set[str] | FrozenSet[str] = frozenset()) -> str:
        res: str = self._dist.get_fresh_variable()
        while res in exclude:
            res = self._dist.get_fresh_variable()
        return res

    def _update_var(self, updated_var: str, assign_var: str | int) -> GinacGF:
        if engine_text_of(assign_var) in self._parameters:
            raise ValueError("Not implemented: a parameter cannot be the source of an assignment "
                             f"({updated_var} = {assign_var}); parameters are unknown constants, "
                             "not values a program variable can take")
        # A variable that does not occur in the generating function is 0 (prodigy-ppl-ginac >= 0.0.6, #232).
        return GinacGF.from_dist(
            self._dist.update_var(updated_var, engine_text_of(assign_var)),
            self._variables, self._parameters, self._finite)

    def _update_sum(self, temp_var: str, first_summand: str | int,
                    second_summand: str | int) -> GinacGF:
        return GinacGF.from_dist(
            self._dist.update_sum(temp_var, engine_text_of(first_summand),
                                  engine_text_of(second_summand)), self._variables,
            self._parameters)

    def _update_subtraction(self, temp_var: str, sub_from: str | int,
                            sub: str | int) -> GinacGF:
        res = self._dist.update_subtraction(temp_var, engine_text_of(sub_from), engine_text_of(sub))
        return GinacGF.from_dist(res, self._variables, self._parameters)

    def _subtraction_never_negative(self, minuend: str, subtrahend: str) -> bool:
        variables = self.get_variables()
        return can_be_negative(self._sympy_function(), {Symbol(var) for var in variables},
                               operand(minuend, variables), operand(subtrahend, variables)) is False

    def _sympy_function(self) -> Expr_:
        """This generating function as a SymPy expression (all symbols without assumptions)."""
        text = engine_text_of(self._dist)
        symbols = {name: Symbol(name) for name in prodigy_ginac.find_symbols(text)}
        return parse_expr(text, local_dict=symbols,
                          transformations=standard_transformations + (convert_xor,))

    def _sympy_expression(self) -> Expr_:
        return self._sympy_function()

    def _from_sympy_expression(self, expression: Expr_) -> GinacGF:
        dist = prodigy_ginac.Dist(engine_text_of(expression).replace('**', '^'), list(self._parameters))
        return GinacGF.from_dist(dist, set(self._variables), set(self._parameters))

    def _update_scaled(self, temp_var: str, variable: str, factor: int) -> GinacGF:
        return GinacGF.from_dist(
            self._dist.update_product(temp_var, variable, str(factor), self._variables, self._finite, None),
            self._variables, self._parameters)

    def _termwise(self, binop: Binop, temp_var: str, left: str, right: str) -> Optional[GinacGF]:
        # the bindings multiply and take remainders term by term on a polynomial; for / and ** the shared
        # logic fixes the operands' values
        if binop == Binop.TIMES:
            dist = self._dist.update_product(temp_var, left, right, self._variables, True, None)
        elif binop == Binop.MODULO:
            dist = self._dist.update_modulo(temp_var, left, right, self._variables, True, None)
        else:
            return None
        return GinacGF.from_dist(dist, self._variables, self._parameters)

    def _compose_iid(self, sample: GeneratingFunction, count: Union[str, int], variable: str) -> GinacGF:
        result = self._dist.updateIid(variable, cast(GinacGF, sample)._dist,  # pylint: disable=protected-access
                                      str(count))
        return GinacGF.from_dist(result, self._variables,
                                  self._parameters | (sample.get_parameters() - self._variables))

    def _marginal(self,
                 *variables: Union[str, VarExpr],
                 method: MarginalType = MarginalType.INCLUDE) -> GinacGF:
        result = self._dist
        remove_vars = {
            MarginalType.EXCLUDE: {str(var)
                                   for var in variables},
            MarginalType.INCLUDE:
                self._variables - {str(var)
                                   for var in variables}
        }
        for var in remove_vars[method]:
            try:
                result = result.update_var(engine_text_of(var), "0")
            except ValueError as error:
                if not _is_division_by_zero(error):
                    raise
                # division by zero at var = 1: a pole (infinite or undefined mass, #242) or a removable singularity
                # whose limit GiNaC cannot take; the message does not claim a pole (#349)
                kept = ", ".join(sorted(self._variables - remove_vars[method])) or "no variable"
                raise NonFiniteMarginalError(
                    f"The marginal of {kept} is not a finite measure, or this engine cannot evaluate it: "
                    f"division by zero (a pole at {var} = 1, or a singularity whose limit it cannot take) "
                    f"in {self._dist}") from error
        return GinacGF.from_dist(result, self._variables - remove_vars[method],
                             self._parameters)

    def _with_names(self, variables: Set[str], parameters: Set[str]) -> GinacGF:
        dist = self._dist
        if parameters != self._parameters:
            # the bindings keep the parameters of a function: a name that changes sides is read anew
            dist = prodigy_ginac.Dist(engine_text_of(dist), sorted(parameters))
        return GinacGF.from_dist(dist, variables, parameters)

    def approximate_unilaterally(
            self, variable: str,
            probability_mass: str | float) -> GinacGF:
        return GinacGF.from_dist(
            self._dist.approximate_unilaterally(variable,
                                                engine_text_of(probability_mass)),
            self._variables, self._parameters)

    # The common distributions (the factory, #511)


    @staticmethod
    def one(*variables: Union[str, VarExpr]) -> GinacGF:
        return GinacGF("1", *variables, finite=True)

    @staticmethod
    def from_expr(expression: Union[str, Expr], *variables: Union[str, VarExpr], **kwargs: Optional[bool]) -> GinacGF:
        return GinacGF(engine_text_of(expression), *variables, finite=kwargs.get("finite"))
