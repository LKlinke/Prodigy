"""
The table of sampling distributions (#511, P4b): the probability generating function of each distribution of the
language (``geometric(p)``, ``unif(a, b)``, …) as engine text, with the validation of its parameters.

Every engine builds these distributions from this one table, through
:meth:`~prodigy.distribution.gf.hooks.PGFHooks.from_expr`: the factory methods
(``SympyGF.geometric("x", "1/2")``) and the samplings of ``iid``. A parameter without names is checked
against the range of its distribution (e.g. ``0 < p <= 1`` for ``geometric``); a parameter with names (a
program parameter) is not, and the result is a formula that holds for the values in the range, as everywhere
in the analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Dict, Optional, Sequence, Tuple

import sympy

from prodigy.distribution.engine_text import parse_engine_text
from prodigy.distribution.gf.rules.equality import decide_equal
from prodigy.distribution.terms import constant_value
from prodigy.distribution.values import DistributionParam
from prodigy.language import ExprClass, FunctionCallExpr
from prodigy.language.ast.walk import names_in
from prodigy.language.engine_text import engine_format, engine_text_of

__all__ = ["SAMPLING_DISTRIBUTIONS", "SamplingPGF", "check_arguments", "is_sampling_distribution", "refutes_unit_mass",
           "sampling_pgf"]

Values = Dict[str, Optional[Fraction]]
"""The exact values of the parameters by name; None for a parameter with names."""


def _natural(value: Fraction) -> bool:
    return value.denominator == 1 and value >= 0


Admissible = Tuple[str, Callable[[Fraction], bool], str]
"""An argument of a distribution: its name, the condition on its value and the description of the condition."""


@dataclass(frozen=True)
class _Family:
    """A distribution of the language: the template of its generating function in ``{var}``, its arguments with the
    condition on their values (one table for the programs and the factory, #572 PR 8), and whether the generating
    function is a polynomial."""
    template: str
    arguments: Tuple[Admissible, ...]
    finite: Callable[[Values], bool]

    @property
    def parameters(self) -> Tuple[str, ...]:
        """The names of the arguments."""
        return tuple(name for name, _, _ in self.arguments)


_UNIT = ("p", lambda p: 0 <= p <= 1, "in [0, 1]")
_POSITIVE_UNIT = ("p", lambda p: 0 < p <= 1, "in (0, 1]")

# The templates put every parameter in parentheses (`engine_format`), so that it keeps its value.
_FAMILIES: Dict[str, _Family] = {
    "geometric": _Family("({p}) / (1 - (1 - ({p})) * {var})", (_POSITIVE_UNIT,), lambda v: False),
    "unif": _Family("1 / (({b}) - ({a}) + 1) * {var}^({a}) * ({var}^(({b}) - ({a}) + 1) - 1) / ({var} - 1)",
                    (("a", _natural, "a natural number"), ("b", _natural, "a natural number")), lambda v: True),
    "bernoulli": _Family("1 - ({p}) + ({p}) * {var}", (_UNIT,), lambda v: True),
    "poisson": _Family("exp(({lambda}) * ({var} - 1))", (("lambda", lambda lam: lam >= 0, "at least 0"),),
                       lambda v: False),
    "logdist": _Family("log(1 - ({p}) * {var}) / log(1 - ({p}))", (("p", lambda p: 0 < p < 1, "in (0, 1)"),),
                       lambda v: False),
    "binomial": _Family("(1 - ({p}) + ({p}) * {var})^({n})", (("n", _natural, "a natural number"), _UNIT),
                        lambda v: True),
    "negative_binomial": _Family("(({p}) / (1 - (1 - ({p})) * {var}))^({r})",
                                 (("r", _natural, "a natural number"), _POSITIVE_UNIT), lambda v: v["r"] == 0),
}
_FAMILIES["unif_d"] = _FAMILIES["unif"]

SAMPLING_DISTRIBUTIONS = frozenset(_FAMILIES)
"""The names of the distributions of the language (``unif_d`` is ``unif``)."""


def _value(parameter: DistributionParam) -> Tuple[bool, Optional[Fraction]]:
    """Whether ``parameter`` has names (a parameter of the program), and its exact rational value if it has none (None
    if it is not a rational number, e.g. ``exp(-1)``, or undefined)."""
    if not isinstance(parameter, ExprClass):  # engine text (or a number given to the factory)
        value = parse_engine_text(engine_text_of(parameter), rational=True)
        if value.free_symbols:
            return True, None
        return False, Fraction(int(value.p), int(value.q)) if isinstance(value, sympy.Rational) else None
    if names_in(parameter):
        return True, None
    return False, constant_value(parameter)


def _checked(function: str, parameters: Sequence[DistributionParam], call: str) -> Values:
    """The values of the parameters of ``function`` (written ``call`` in messages); ValueError for a constant
    parameter outside the range of its distribution. A parameter with names is left symbolic: the result is a
    formula that holds for its admissible values. The count ``r`` of ``negative_binomial`` is the exponent of the
    generating function and must be a constant natural number."""
    family = _FAMILIES[function]
    values: Values = {}
    for parameter, (name, admissible, description) in zip(parameters, family.arguments, strict=True):
        named, value = _value(parameter)
        if named and function == "negative_binomial" and name == "r":
            raise ValueError(f"The argument r of {call} is {parameter}; it must be a natural number.")
        if named:
            values[name] = None
            continue
        if value is None:
            raise ValueError(f"The argument {name} = {parameter} of {call} is undefined.")
        if not admissible(value):
            raise ValueError(f"The argument {name} of {call} is {value}; it must be {description}.")
        values[name] = value
    lower, upper = values.get("a"), values.get("b")
    if function in ("unif", "unif_d") and lower is not None and upper is not None and lower > upper:
        raise ValueError(f"The bounds of {call} are {lower} > {upper}; the lower bound must not exceed the upper "
                         f"bound.")
    return values


def check_arguments(call: FunctionCallExpr) -> None:
    """
    Raises ``ValueError`` if a constant argument of a sampling call is not admissible, e.g.
    ``bernoulli(3/2)``, which is not a distribution; the check of :func:`sampling_pgf`, with the call as the
    program writes it. Arguments with names (parameters) are left symbolic.
    """
    if call.function == "iid":
        dist = call.params[0][0]
        if isinstance(dist, FunctionCallExpr):
            check_arguments(dist)
        return
    if call.function in _FAMILIES:
        _checked(call.function, call.params[0], str(call))


@dataclass(frozen=True)
class SamplingPGF:
    """The generating function of a sampling distribution in one variable, as engine text, and whether it is
    a polynomial (finite support)."""
    text: str
    finite: bool


def is_sampling_distribution(function: str) -> bool:
    """Whether ``function`` is a distribution of the language with an entry in the table."""
    return function in _FAMILIES


def sampling_pgf(function: str, parameters: Sequence[DistributionParam], variable: str) -> SamplingPGF:
    """
    The generating function of the distribution ``function(parameters…)`` in ``variable``.

    Raises a ``ValueError`` if a parameter without names is outside the range of the distribution (with the
    messages of the programs, :func:`check_arguments`; also a ``negative_binomial`` whose ``r`` is not a constant
    natural number), and a ``NotImplementedError`` if ``function`` is no distribution of the table.

    .. doctest::

        >>> sampling_pgf("geometric", ["1/2"], "x")
        SamplingPGF(text='(1/2) / (1 - (1 - (1/2)) * x)', finite=False)
    """
    family = _FAMILIES.get(function)
    if family is None:
        raise NotImplementedError(f"Unsupported distribution: {function}")
    if len(parameters) != len(family.parameters):
        raise ValueError(f"The distribution {function} takes {len(family.parameters)} parameters, "
                         f"but {len(parameters)} were given.")
    call = f"{function}({', '.join(engine_text_of(parameter) for parameter in parameters)})"
    values = _checked(function, parameters, call)
    named = dict(zip(family.parameters, parameters))
    return SamplingPGF(engine_format(family.template, var=variable, **named), family.finite(values))


def refutes_unit_mass(text: str, variable: str) -> bool:
    """
    Whether the generating function ``text`` in ``variable`` (given to ``iid``) is proven to have a mass
    ``G(1)`` other than 1, so that it is no probability generating function: ``G(1)`` (its limit at 1 from
    below where ``G`` is not defined at 1) is a constant and proven different from 1. A mass that depends on
    parameters is no refutation: the result holds for the parameter values for which ``G`` is a probability
    generating function (the analysis warns, ``sample_handler``).

    .. doctest::

        >>> refutes_unit_mass("y/2", "y"), refutes_unit_mass("1/2 + y/2", "y"), refutes_unit_mass("p*y + q", "y")
        (True, False, False)
    """
    try:
        function = parse_engine_text(text, rational=True)
        symbol = next((s for s in function.free_symbols if s.name == variable), sympy.Symbol(variable))
        mass = function.subs(symbol, 1)
        if mass.has(sympy.nan, sympy.zoo, sympy.oo, -sympy.oo):
            mass = sympy.limit(function, symbol, 1, "-")
    except Exception:  # pylint: disable=broad-except  # not decided: no refutation
        return False
    if mass.free_symbols or mass.has(sympy.Limit):
        return False
    return decide_equal(mass, sympy.Integer(1)) is False
