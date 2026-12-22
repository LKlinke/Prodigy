"""
The type ``Measure`` (#572, ``docs/source/design-measure.md`` §4.2) on every engine: how a generating function becomes
a measure, what the statements keep (non-negative weights, the reason of an unproven measure, the knowledge about the
mass and the parameter types), and what they drop (the proof).
"""
from fractions import Fraction

import pytest

from prodigy.distribution.errors import NonFiniteMarginalError
from prodigy.distribution.gf.generating_function import GeneratingFunction
from prodigy.distribution.measure import (GFMeasure, MassKnowledge, Measure, ParameterTypeError, as_unproven_measure,
                                          function_of, sign_verdict)
from prodigy.distribution.values import NegativeCoefficient, Proven, State
from prodigy.language import VarExpr
from prodigy.language.ast.types import NatType, RealType
from prodigy.language.numeric import constant_value
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.distribution.engines import printed
from tests.measures import measure, unproven
from tests.weight_table import WeightTable

P = parse_ppy_expr  # pylint: disable=invalid-name

STATEMENTS = {
    "restrict": lambda m: m.restrict(P("x > 1")),
    "restrict_to": lambda m: m.restrict_to(State({"x": 1})),
    "split": lambda m: m.split(P("x % 2 == 0"))[1],
    "outside": lambda m: m.outside(P("x == 0")),
    "assign": lambda m: m.assign("x", P("x + y")),
    "sample": lambda m: m.sample("y", P("geometric(1/2)")),
    "sample_from": lambda m: m.sample_from("y", GFMeasure.one(type(m.generating_function), "y")),
    "iid": lambda m: m.assign_iid_sum("y", P("bernoulli(1/2)"), VarExpr("x")),
    "eliminate": lambda m: m.eliminate("y"),
    "marginal": lambda m: m.marginal("x"),
    "weighted": lambda m: m.weighted(P("1/(x + 1)"))[0],
    "mix": lambda m: m.mix(Fraction(1, 3), m),
    "scale": lambda m: m.scale(Fraction(1, 3)),
    "scale_by_mass": lambda m: m.scale_by_mass(m),
    "sum": lambda m: m + m,
    "quotient": lambda m: m / 2,
    "condition": lambda m: m.condition(GFMeasure.empty(type(m.generating_function))),
    "normalized": lambda m: m.normalized(),
    "zero": lambda m: m.zero(),
}


@pytest.fixture(name="state")
def _state(factory):
    return measure(factory.parse("1/4 + 1/4 * x * y + 1/4 * x^2 + 1/8 * x^3 * y^2", "x", "y"))


# -- the ways to a measure ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, state, coefficient", [
    ("1 - x", {"x": 1, "y": 0}, "-1"), ("1/(2 - x) - 1/4 * x * y", {"x": 1, "y": 1}, "-1/4"),
    ("y/(2 - x) - x^3", {"x": 3, "y": 0}, "-1")])
def test_a_function_with_a_negative_weight_is_no_measure(factory, text, state, coefficient):
    refuted = GFMeasure.from_function(factory.parse(text, "x", "y"))
    assert not isinstance(refuted, Measure) and refuted.refuted and sign_verdict(refuted) is refuted
    assert isinstance(refuted.witness, NegativeCoefficient)
    assert refuted.witness.state == state and str(refuted.witness.coefficient) == coefficient


def test_a_function_of_unknown_sign_is_no_measure(factory):
    answer = GFMeasure.from_function(factory.parse("1 - p * x", "x"))
    assert not isinstance(answer, Measure) and not answer.refuted and not answer.proven


def test_a_conversion_keeps_its_proof_and_a_statement_does_not(factory):
    converted = GFMeasure.from_function(factory.parse("1/(2 - x)", "x"))
    assert isinstance(converted, GFMeasure) and isinstance(converted.proof, Proven)
    assert sign_verdict(converted) is converted.proof
    assert converted.mass_knowledge is MassKnowledge.UNKNOWN and converted.unproven_reason is None
    # the proof is about the function, so it stays while only the knowledge changes
    assert converted.with_finite_mass().proof is converted.proof
    assert converted.restrict(P("x > 1")).proof is None


@pytest.mark.parametrize("statement", STATEMENTS)
def test_a_derived_measure_carries_no_proof(factory, statement):
    converted = measure(factory.parse("1/2 * x + 1/2 * x^2 * y", "x", "y"))
    assert converted.proof is not None and STATEMENTS[statement](converted).proof is None


def test_a_difference_is_a_measure_if_it_is_ordered(factory):
    smaller, larger = factory.parse("1/3 * x", "x"), factory.parse("1/(3 - x)", "x")
    refuted = GFMeasure.from_difference(larger, smaller)
    assert not isinstance(refuted, Measure) and refuted.refuted
    difference = GFMeasure.from_difference(larger, factory.parse("1/9 * x", "x"))
    assert isinstance(difference, GFMeasure) and difference.proof is not None
    assert difference.generating_function.is_equal(factory.parse("1/(3 - x) - 1/9 * x", "x")).proven


def test_the_diagonal_stands_for_every_state(factory):
    """Its coefficient is 1 where every mark has the value of its variable; it is finite for Booleans only."""
    diagonal = GFMeasure.diagonal(factory, {"s": "x", "t": "b"}, boolean={"b"})
    assert diagonal.generating_function.is_equal(factory.parse("(1 + t*b)/(1 - s*x)", "x", "b", "s", "t")).proven
    assert diagonal.mass_knowledge is MassKnowledge.UNKNOWN
    assert GFMeasure.diagonal(factory, {"t": "b"}, boolean={"b"}).mass_knowledge is MassKnowledge.FINITE


# -- what the statements keep ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("statement", STATEMENTS)
def test_statements_give_measures(state, statement):
    result = STATEMENTS[statement](state)
    assert isinstance(result, GFMeasure) and result.unproven_reason is None
    assert result.generating_function.is_non_negative().proven


@pytest.mark.parametrize("statement", STATEMENTS)
def test_the_reason_of_an_unproven_measure_is_kept(state, statement):
    result = STATEMENTS[statement](as_unproven_measure(state.generating_function, "a guess"))
    assert result.unproven_reason == "a guess" and result.proof is None


def test_an_unproven_operand_makes_the_result_unproven(factory, state):
    guess = as_unproven_measure(factory.parse("1/2 + 1/2 * y", "y"), "a guess")
    wide = guess.with_variables("x", "y")
    for result in (state + wide, wide + state, state.mix(Fraction(1, 2), wide), state.sample_from("y", guess),
                   state.scale_by_mass(guess),
                   state.condition(as_unproven_measure(factory.parse("1/4"), "a guess"))):
        assert result.unproven_reason == "a guess"


@pytest.mark.parametrize("statement", STATEMENTS)
def test_a_known_finite_mass_is_kept_and_never_refuted(state, statement):
    result = STATEMENTS[statement](state)
    assert result.mass_knowledge is MassKnowledge.FINITE and not result.has_finite_mass().refuted


@pytest.mark.parametrize("text", ["1/(1 - x)", "y/(1 - x)^2", "1/((1 - x)*(2 - y))"])
def test_an_infinite_mass_is_never_known_to_be_finite(factory, text):
    infinite = GFMeasure.from_function(factory.parse(text, "x", "y"))
    assert isinstance(infinite, GFMeasure)
    for name in ("restrict", "outside", "split", "assign", "scale", "sum", "quotient"):
        assert STATEMENTS[name](infinite).mass_knowledge is MassKnowledge.UNKNOWN, name
    one = GFMeasure.one(factory, "x", "y")
    for mixed in (one + infinite, infinite + one, one.mix(Fraction(1, 2), infinite)):
        assert mixed.mass_knowledge is MassKnowledge.UNKNOWN


def test_only_a_known_finite_mass_needs_no_proof_of_convergence(factory):
    function = factory.parse("(1 - p) / (1 - p * x)", "x")
    with pytest.raises(NonFiniteMarginalError):
        unproven(function).integral("x")
    assert printed(unproven(function).with_finite_mass().integral("x"))


def test_the_parameter_types_of_a_proof_are_kept(factory):
    natural = {"n": NatType(None)}
    dist = GFMeasure.from_input(factory.parse("(n*x + 1)/(n + 1)", "x"), "(n*x + 1)/(n + 1)", ("x",), natural)
    assert isinstance(dist, GFMeasure) and dist.assign("x", P("x + 1")).parameter_types == natural
    assert dist.with_parameter_types({"p": RealType()}).parameter_types == {**natural, "p": RealType()}
    with pytest.raises(ParameterTypeError, match="parameter n"):
        dist.with_parameter_types({"n": RealType()})
    with pytest.raises(ParameterTypeError, match="parameter n"):
        _ = dist + GFMeasure.one(factory, "x").with_parameter_types({"n": RealType()})
    # the coefficients of the series in n are 1, x - 1, 1 - x, …
    with pytest.raises(ParameterTypeError, match="n is a parameter"):
        dist.with_variables("x", "n")


# -- splits ------------------------------------------------------------------------------------------------------------

GUARDS = ("x == 1", "not (x == 1)", "x < 2", "x >= 2", "x % 2 == 1", "x // 2 == 1", "x < y", "x == y", "x + y > 2",
          "x + 1 <= 2 * y", "x * y == 1", "x - 1 < 2", "x == 1 and y == 0", "x == 1 or y == 0",
          "not (x == 1 or y == 0)", "true", "false")


@pytest.mark.parametrize("text", ["1/4 * x^3 * y + 1/4 * y^2 + 1/4 * x + 1/4 * x^2 * y^2", "y/(2 - x)",
                                  "(1 - p) * y^2 / (1 - p * x)"])
@pytest.mark.parametrize("guard", GUARDS)
def test_the_parts_of_a_split_add_up(factory, text, guard):
    whole = unproven(factory.parse(text, "x", "y")).with_finite_mass()
    try:
        satisfied, rest = whole.split(P(guard))
    except NotImplementedError:
        # a comparison of both variables that is not implemented for infinitely many values
        assert guard in ("x * y == 1", "x + y > 2") and not whole.has_finite_support()
        return
    assert (satisfied + rest).is_equal(whole).proven
    assert satisfied.is_equal(whole.restrict(P(guard))).proven and rest.is_equal(whole.outside(P(guard))).proven
    assert rest.restrict(P(guard)).is_zero().proven


# -- what a measure refuses --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("weight", [-1, Fraction(-1, 2), P("1/2 - 1"), P("1 - 2 ** (1/2)")])
def test_a_negative_number_is_no_weight(state, weight):
    with pytest.raises(ValueError, match="by a non-negative number"):
        state.scale(weight)
    with pytest.raises(ValueError, match="by a non-negative number"):
        _ = state / weight


def test_a_measure_has_no_difference_and_no_product(state):
    with pytest.raises(TypeError):
        _ = state - state
    with pytest.raises(TypeError):
        _ = state * state
    with pytest.raises(TypeError):
        _ = state + state.generating_function


def test_a_violation_of_mass_above_one_is_refused(factory, state):
    with pytest.raises(ValueError, match="more than 1"):
        state.condition(measure(factory.parse("3/2")))
    with pytest.raises(ValueError, match="more than 1"):
        state.condition(measure(factory.parse("3/2", "x")))


def test_function_of_a_measure_and_of_a_function(state):
    function = state.generating_function
    assert isinstance(function, GeneratingFunction)
    assert function_of(state, "a test") is function and function_of(function, "a test") is function
    with pytest.raises(NotImplementedError, match="A test is not implemented for a measure that is not held as a gen"):
        function_of(WeightTable.one("x"), "a test")


def test_two_measures_are_compared_without_a_signed_function(factory):
    """The questions of the proof rules: what is left of a measure without a smaller one, and how the masses compare."""
    larger, smaller = measure(factory.parse("x/2 + 1/4", "x")), measure(factory.parse("x/4 + 1/4", "x"))
    rest = larger.remainder(smaller)
    assert isinstance(rest, Measure) and rest.proof is not None and rest.unproven_reason is None
    assert rest.is_equal(measure(factory.parse("x/4", "x"))).proven
    refuted = smaller.remainder(larger)
    assert refuted.refuted and refuted.witness.state == {"x": 1}
    assert smaller.has_mass_at_most(larger).proven and larger.has_mass_at_most(smaller).refuted
    assert printed(larger.mass_difference(smaller)) == "1/4"
    assert constant_value(smaller.mass_difference(larger)) == Fraction(-1, 4)  # a number may be negative


def test_an_operation_with_a_measure_held_in_another_way_is_not_implemented(factory):
    state, table = measure(factory.parse("x/2", "x")), WeightTable.one("x")
    for operation in (lambda: state + table, lambda: state.is_equal(table), lambda: state.is_less_or_equal(table),
                      lambda: state.remainder(table), lambda: state.mass_difference(table),
                      lambda: state.has_mass_at_most(table), lambda: state.mix(Fraction(1, 2), table),
                      lambda: state.condition(table), lambda: state.sample_from("x", table)):
        with pytest.raises(NotImplementedError, match="not held as a generating function"):
            operation()
    assert state != table


def test_with_reason_keeps_the_verdict_a_proof():
    proof = Proven("a rule").with_reason("in other words")
    assert proof.proven and isinstance(proof, Proven) and proof.reason == "in other words"
