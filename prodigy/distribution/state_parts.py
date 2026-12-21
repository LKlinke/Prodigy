"""
Probabilities and distribution arguments that depend on the program state: the case split over states.

A probabilistic choice ``{...} [p] {...}`` and a sampling instruction such as ``x = bernoulli(p)`` are well defined
when ``p`` reads program variables, as long as ``p`` is a probability (or an admissible argument) in every reachable
state. If the program variables in ``p`` take only finitely many values, the distribution is split into the parts in
which they have fixed values (:func:`state_parts`), ``p`` is evaluated in each part, and the parts are combined
again; the split is exact. For infinitely many values, only the forms of :mod:`prodigy.language.expression_forms`
are computed (:meth:`~prodigy.distribution.distribution.Distribution.weighted`); multiplying the generating
function by ``p`` as if it were a constant would be wrong.

Moved from ``prodigy.analysis.instructionhandler.state_dependent`` (#572, PR 9): it uses only the
:class:`~prodigy.distribution.distribution.Distribution` interface.
"""
from __future__ import annotations

import copy
import itertools
from fractions import Fraction
from typing import Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

from prodigy.language import Expr, NatLitExpr, VarExpr
from prodigy.language.ast.walk import Walk, name_uses, walk_expr
from prodigy.language.normal_form import normal_form
from prodigy.language.numeric import approximate, compare
from prodigy.language.ppy_printer import expr_to_ppy
from prodigy.language.util.ref import Mut
from prodigy.distribution.distribution import Distribution
from prodigy.distribution.errors import NotAProbabilityError
from prodigy.distribution.result import NotRepresentable
from prodigy.distribution.terms import constant_value
from prodigy.distribution.values import State
from prodigy.util.order import default_monomial_iterator

WITNESS_SEARCH = 100
"""How many values of the free variables :func:`nonzero_state` tries before it gives up."""


def expression_variables(expressions: List[Expr]) -> Set[str]:
    """The names of all variables and parameters that occur in ``expressions``."""
    return {use.var for use in name_uses(*expressions) if isinstance(use, VarExpr)}


def instantiate(expression: Expr, state: State) -> Expr:
    """``expression`` with every variable of ``state`` replaced by its value in ``state``."""
    result: Mut[Expr] = Mut.alloc(copy.deepcopy(expression))
    for ref in walk_expr(Walk.DOWN, result):
        if isinstance(ref.val, VarExpr) and ref.val.var in state.valuations:
            ref.val = NatLitExpr(state[ref.val.var])
    return result.val


class StatePart(NamedTuple):
    """The part of a distribution in which some variables have fixed values."""
    state: State
    """The values of the variables."""
    distribution: Distribution
    """The part of the distribution in ``state``."""

    def describe(self) -> str:
        """The state and its probability (the mass of the part, if it has one), for messages."""
        values = ", ".join(f"{var} = {value}" for var, value in sorted(self.state.items()))
        try:
            mass = self.distribution.mass()
        except (ArithmeticError, ValueError, NotImplementedError):
            return f"the state {values}"
        if isinstance(mass, NotRepresentable) or approximate(mass) is None:
            # e.g. the part of a generating function with infinite mass (the input of an equivalence check)
            return f"the state {values}"
        # a number: printed as ``print_result`` prints numbers (no engine), so this module needs no printing layer
        return f"the state {values}, which has probability {expr_to_ppy(normal_form(mass))}"


def nonzero_state(distribution: Distribution, fixed: Optional[State] = None,
                  limit: int = WITNESS_SEARCH) -> Optional[State]:
    """
    A state of all variables that extends ``fixed`` and whose coefficient in ``distribution`` is a non-zero
    number, i.e. a state that is provably in the support; None if there is none among the first ``limit`` values
    of the other variables (by total degree).

    The coefficient of a state of *all* variables is a number on every engine, also for generating functions
    with infinite mass (the formal power series of an equivalence check), so a non-zero coefficient proves that
    the series is not identically zero; masses are never compared. Coefficients with parameters do not count.
    """
    given = dict(fixed.valuations) if fixed is not None else {}
    free = sorted(distribution.get_variables() - given.keys())
    candidates = itertools.islice(default_monomial_iterator(len(free)), limit) if free else iter([[]])
    for values in candidates:
        state = State({**given, **dict(zip(free, values, strict=True))})
        try:
            coefficient = distribution.filter_state(state).mass()
        except (ArithmeticError, ValueError, NotImplementedError):
            continue
        if not isinstance(coefficient, NotRepresentable) and compare(coefficient, NatLitExpr(0)) in (-1, 1):
            return state
    return None


def _is_zero(probability: str) -> bool:
    try:
        return Fraction(probability.strip()) == 0
    except ValueError:
        return False  # symbolic in the parameters


def state_parts(distribution: Distribution, variables: Set[str], construct: str) -> Iterator[StatePart]:
    """
    The parts of ``distribution`` in which ``variables`` have fixed values, one for every value of
    ``variables`` in the support of ``distribution``. The parts sum to ``distribution``. Raises
    ``NotImplementedError`` (naming ``construct``) if the variables take infinitely many values
    (``NonFiniteMarginalError`` if, in addition, their marginal is not a finite measure).

    The split follows the support (:meth:`Distribution.finite_support`), not the marginal: in the
    marginal of a signed measure the mass of a value can cancel to 0, and its part would be lost (#256).
    """
    if distribution.is_literally_zero():
        return
    support = distribution.finite_support(*sorted(variables))
    if support is None:
        distribution.checked_marginal(*sorted(variables))
        names = ", ".join(sorted(variables))
        raise NotImplementedError(
            f"{construct} depends on the program variable(s) {names}, which can take infinitely "
            f"many values here. Prodigy computes a probability or distribution argument that "
            f"depends on program variables only if these variables take finitely many values "
            f"(by a case split over their values); this is not implemented for infinitely many.")
    # The iteration of an engine may list a state with coefficient 0 (e.g. of the zero distribution),
    # and each state once (Distribution.__iter__, #444); deduplicated as a guard: each state is split once.
    states: Dict[Tuple[Tuple[str, int], ...], State] = {}
    for coefficient, state in support:
        if not _is_zero(coefficient):
            states.setdefault(tuple(sorted(state.valuations.items())), state)
    for state in states.values():
        yield StatePart(state, distribution.filter_state(state))


def checked_probability(probability: Expr, construct: str,
                        part: Optional[StatePart] = None) -> Optional[Fraction]:
    """
    The value of ``probability`` if it is a constant (``None`` if it contains parameters). Raises
    :class:`~prodigy.distribution.errors.NotAProbabilityError` (a ``ValueError``) if it is not a probability, i.e.
    undefined (e.g. a division by zero) or outside of [0, 1]; ``part`` is the part of the distribution the value was
    computed in, for the message.
    """
    if expression_variables([probability]):
        # symbolic in the parameters, like a constant parametric probability
        return None
    where = f" in {part.describe()}" if part else ""
    value = constant_value(probability)
    if value is None:
        raise NotAProbabilityError(f"{construct} is undefined{where}: {probability} has no value.")
    if not 0 <= value <= 1:
        raise NotAProbabilityError(f"{construct} is {value}{where}, which is not a probability "
                                   f"(it must be in [0, 1]).")
    return value


__all__ = ["StatePart", "WITNESS_SEARCH", "checked_probability", "expression_variables", "instantiate",
           "nonzero_state", "state_parts"]
