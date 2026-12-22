"""
Comparisons whose sides take values that are not natural numbers: they are compared exactly on every engine, on finite
and on infinite distributions. The unfolding of the finite side rounded such a value down on SymPy (`x < y*y/2` held
nowhere for `y = 1`) and stopped on GiNaC. Every probability is compared with a direct enumeration.
"""
import math
import operator
from fractions import Fraction

import pytest

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.session import compute_discrete_distribution
import prodigy.language as language
from prodigy.language.normal_form import constant_value
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.distribution.engines import ENGINES

OPERATORS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}
MIRRORED = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "=="}

VALUES_OF_Y = range(4)
TAIL = 25
"""Every value of a side with `y` is below it, so a comparison with `x` is constant for `x >= TAIL`."""

# the finite side and its value for y; no value but a natural one is so close to an integer that floats matter
SIDES = [
    ("y*y/2", lambda y: Fraction(y * y, 2)),
    ("y*y/3 + 1/1", lambda y: Fraction(y * y, 3) + 1),
    ("y/2 - 1", lambda y: Fraction(y, 2) - 1),
    ("y*y/2 - 3", lambda y: Fraction(y * y, 2) - 3),
    ("y ** 2 / (y + 1)", lambda y: Fraction(y * y, y + 1)),
    ("(y*y/2) % 2", lambda y: Fraction(y * y, 2) % 2),
    ("max(y/2, 1)", lambda y: max(Fraction(y, 2), 1)),
    ("max(y, 2) - 2", lambda y: max(y, 2) - 2),
    ("exp(y)", math.exp),
    ("sqrt(y)", math.sqrt),
    ("log(y + 1) - 1", lambda y: math.log(y + 1) - 1),
]


def _probability(factory, condition, infinite):
    # x is geometric(1/2) or uniform on 0, ..., 3; y is uniform on 0, ..., 3 and independent
    x = "1/(2 - x)" if infinite else "(1 + x + x^2 + x^3)/4"
    return constant_value(factory.parse(f"({x})*(1 + y + y^2 + y^3)/4", "x", "y").mass_of(parse_ppy_expr(condition)))


def _enumerated(holds, infinite):
    total = Fraction(0)
    for y in VALUES_OF_Y:
        if infinite:
            total += sum(Fraction(1, 2 ** (x + 1)) for x in range(TAIL) if holds(x, y))
            total += Fraction(1, 2 ** TAIL) if holds(TAIL, y) else 0
        else:
            total += sum(Fraction(1, 4) for x in range(4) if holds(x, y))
    return total / len(VALUES_OF_Y)


@pytest.mark.parametrize("infinite", [True, False], ids=["infinite", "finite"])
@pytest.mark.parametrize("side,value", SIDES, ids=[side for side, _ in SIDES])
def test_a_variable_against_a_side_with_finitely_many_values(factory, side, value, infinite):
    for symbol, compare in OPERATORS.items():
        expected = _enumerated(lambda x, y: compare(x, value(y)), infinite)  # pylint: disable=cell-var-from-loop
        for condition in (f"x {symbol} {side}", f"{side} {MIRRORED[symbol]} x"):
            assert _probability(factory, condition, infinite) == expected, condition
        assert _probability(factory, f"not x {symbol} {side}", infinite) == 1 - expected


@pytest.mark.parametrize("condition,holds", [
    ("x + 1 < y*y/2", lambda x, y: x + 1 < Fraction(y * y, 2)),
    ("x/3 < y*y/2", lambda x, y: Fraction(x, 3) < Fraction(y * y, 2)),
    ("2*x/3 >= y*y/2 - 1", lambda x, y: Fraction(2 * x, 3) >= Fraction(y * y, 2) - 1),
    ("x - 1 <= y*y/2", lambda x, y: max(x - 1, 0) <= Fraction(y * y, 2)),
    ("x // 2 < y*y/2", lambda x, y: x // 2 < Fraction(y * y, 2)),
    ("x*y < y*y/2", lambda x, y: x * y < Fraction(y * y, 2)),
    ("y == 0 or x < 2/y", lambda x, y: y == 0 or x < Fraction(2, y)),
])
@pytest.mark.parametrize("infinite", [True, False], ids=["infinite", "finite"])
def test_other_sides(factory, condition, holds, infinite):
    assert _probability(factory, condition, infinite) == _enumerated(holds, infinite)


@pytest.mark.parametrize("condition,expected", [
    # x is even with probability 2/3
    ("x % 2 == y/2", Fraction(2, 3) / 4 + Fraction(1, 3) / 4),   # y = 0 and y = 2
    ("x % 2 == y*y/2", Fraction(2, 3) / 4),                      # y = 0
    ("y*y/2 == x % 2", Fraction(2, 3) / 4),
])
def test_a_remainder_against_a_fraction(factory, condition, expected):
    assert _probability(factory, condition, infinite=True) == expected


@pytest.mark.parametrize("infinite", [True, False], ids=["infinite", "finite"])
@pytest.mark.parametrize("condition,error,message", [
    ("x < 1/y", ZeroDivisionError, "1 / y is undefined for y = 0"),
    ("x == 1/y", ZeroDivisionError, "1 / y is undefined for y = 0"),
    ("x < log(y)", ValueError, "log.y. is undefined for y = 0"),
    ("x % 0 == 1", ZeroDivisionError, "Modulo by zero"),
])
def test_an_undefined_value_is_an_error(factory, condition, error, message, infinite):
    with pytest.raises(error, match=message):
        _probability(factory, condition, infinite)


@pytest.mark.parametrize("condition", ["x*x < y*y/2", "x*x/3 < y*y/2", "x/2 < sqrt(y)"])
def test_what_is_not_computed_is_not_implemented(factory, condition):
    with pytest.raises(NotImplementedError):
        _probability(factory, condition, infinite=True)


@pytest.mark.parametrize("remainder", [2, 5])
def test_a_remainder_is_below_the_modulus(factory, remainder):
    assert _probability(factory, f"x % 2 == {remainder}", infinite=True) == 0


@pytest.mark.parametrize("engine", ENGINES)
def test_a_guard_of_a_program(engine):
    program = language.parse_program("""
        x: nat; y: nat; z: nat;
        x = geometric(1/2);
        y = 1;
        if (x < y*y/2) { z = 1; }
    """)
    config = ForwardAnalysisConfig(engine=engine)
    result, _ = compute_discrete_distribution(program, config.factory.one("x", "y", "z"), config)
    assert constant_value(result.mass_of("z == 1")) == Fraction(1, 2)
