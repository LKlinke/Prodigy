"""
The linear maps of the semantics on every engine (#572, PR 8): ``zero``, ``scale``, ``mix``, ``split``, ``times``,
``sample_from`` and ``condition``. Each is a linear map on the coefficients; the tests use generic members of the classes the handlers
pass (finite and infinite functions, several variables, parameters, functions of second-order variables).
"""
from fractions import Fraction

import pytest

from prodigy.distribution.errors import ZERO_CONDITIONING_MESSAGE, ZeroConditioningError
from prodigy.language import VarExpr
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.distribution.engines import printed
from tests.measures import measure, unproven

P = parse_ppy_expr  # pylint: disable=invalid-name

FUNCTIONS = [("1/2 * x + 1/2 * x^2 * y", ("x", "y")), ("(1 - p) / (1 - p * x)", ("x",)),
             ("x^3 * exp(y - 1)", ("x", "y"))]


@pytest.mark.parametrize("text, variables", FUNCTIONS)
def test_zero_keeps_variables_and_parameters(factory, text, variables):
    function = factory.parse(text, *variables)
    zero = function.zero()
    assert zero.is_zero().proven
    assert zero.variables == function.variables
    assert zero.parameters == function.parameters


@pytest.mark.parametrize("text, variables", FUNCTIONS)
@pytest.mark.parametrize("weight, factor", [(3, "3"), (Fraction(2, 7), "2/7"), (P("q / 2"), "q / 2"),
                                            (Fraction(-1, 2), "-1/2")])
def test_scale_multiplies_every_coefficient(factory, text, variables, weight, factor):
    function = factory.parse(text, *variables)
    scaled = function.scale(weight)
    assert scaled.is_equal(factory.parse(f"({factor}) * ({text})", *variables)).proven
    assert scaled.variables == function.variables


def test_a_weight_with_a_parameter_on_a_function_without_variables(factory):
    scaled = factory.parse("1/3").scale(P("p"))
    assert (scaled.variables, scaled.parameters) == (frozenset(), {"p"})


def test_scale_refuses_a_weight_with_a_variable_text_and_floats(factory):
    function = factory.parse("x/2 + y/2", "x", "y")
    with pytest.raises(ValueError, match="depends on the variables x, y"):
        function.scale(P("x * y"))
    for weight in ("1/2", 0.5, True):
        with pytest.raises(TypeError, match="A weight is a number or an expression"):
            function.scale(weight)


@pytest.mark.parametrize("weight, complement", [(Fraction(1, 3), "2/3"), (P("p"), "1 - p"), (0, "1"), (1, "0")])
def test_mix_is_the_probabilistic_choice(factory, weight, complement):
    left, right = factory.parse("x", "x", "y"), factory.parse("1/2 * y + 1/2 * x * y", "x", "y")
    mixed = left.mix(weight, right)
    weight_text = printed(weight) if not isinstance(weight, (int, Fraction)) else str(weight)
    expected = factory.parse(f"({weight_text}) * x + ({complement}) * (1/2 * y + 1/2 * x * y)", "x", "y")
    assert mixed.is_equal(expected).proven


def test_mix_and_times_need_one_engine(factory):
    function = factory.parse("x", "x")

    class Other:  # pylint: disable=too-few-public-methods
        """Not a function of this engine."""

    with pytest.raises(TypeError, match="same engine"):
        function.mix(Fraction(1, 2), Other())
    with pytest.raises(TypeError, match="same engine"):
        function.times(Other())


@pytest.mark.parametrize("text, variables, guard", [("1/2 * x + 1/2 * x^2 * y", ("x", "y"), "x < 2"),
                                                     ("(1 - p) / (1 - p * x)", ("x",), "x % 2 == 0"),
                                                     ("1/4 * x^3 * y + 3/4 * y^2", ("x", "y"), "x + y > 2")])
def test_split_parts_add_up_and_satisfy_the_guard(factory, text, variables, guard):
    function = factory.parse(text, *variables)
    satisfied, rest = function.split(P(guard))
    assert satisfied.is_equal(function.restrict(P(guard))).proven
    assert (satisfied + rest).is_equal(function).proven
    assert rest.restrict(P(guard)).is_zero().proven


def test_times_of_independent_parts(factory):
    marginal = factory.parse("1/3 * y + 2/3", "y")
    sampled = factory.geometric(VarExpr("x"), "1/2")
    product = marginal.times(sampled)
    assert product.variables == {"x", "y"}
    assert printed(product.mass_of(P("x == 0 and y == 1"))) == "1/6"


@pytest.mark.parametrize("violation, expected", [("1/4", "4/3 * (1/2 * x + 1/4 * x^2)"), ("0", "1/2 * x + 1/4 * x^2")])
def test_condition_divides_by_the_valid_mass(factory, violation, expected):
    function = factory.parse("1/2 * x + 1/4 * x^2", "x")
    conditioned = function.condition(factory.parse(violation))
    assert conditioned.is_equal(factory.parse(expected, "x")).proven


def test_condition_by_a_function_of_second_order_variables(factory):
    """With second-order variables the probability of a violation is a function of them, and so is the divisor."""
    function = factory.parse("1/2 * x * s", "x", "s")
    violation = factory.parse("1/2 * s", "s")
    conditioned = function.condition(violation)
    assert conditioned.is_equal(factory.parse("(1/2 * x * s) / (1 - 1/2 * s)", "x", "s")).proven


@pytest.mark.parametrize("function, violation", [("0", "1"), ("0", "p")])
def test_condition_of_the_zero_function_needs_a_positive_valid_mass(factory, function, violation):
    """Both zero, or nothing left and a valid mass that is not shown positive (a parameter): undefined (#248)."""
    with pytest.raises(ZeroConditioningError) as raised:
        factory.parse(function, "x").condition(factory.parse(violation))
    assert str(raised.value) == ZERO_CONDITIONING_MESSAGE


def test_condition_of_the_zero_function_with_a_positive_valid_mass(factory):
    """Every run that terminates violates an observation, but some runs pass (they diverge): the zero measure."""
    assert factory.parse("0", "x").condition(factory.parse("1/2")).is_zero().proven


@pytest.mark.parametrize("call, expected", [("binomial(2, 1/2)", "1/4 * y + 1/2 * x * y + 1/4 * x^2 * y"),
                                            ("iid(bernoulli(1/2), 2)", "1/4 * y + 1/2 * x * y + 1/4 * x^2 * y"),
                                            ("sample_pgf(1/2 + 1/2 * x, x)", "1/2 * y + 1/2 * x * y"),
                                            ("unif(1, 2)", "1/2 * x * y + 1/2 * x^2 * y")])
def test_sample_replaces_the_variable_by_the_distribution(factory, call, expected):
    """The value of x before the sampling does not matter; the other variables keep their distribution."""
    function = factory.parse("1/3 * x^5 * y + 2/3 * x * y", "x", "y")
    sampled = function.sample("x", P(call))
    assert sampled.is_equal(factory.parse(expected, "x", "y")).proven


@pytest.mark.parametrize("call, message", [("bernoulli(3/2)", "The argument p of bernoulli(3/2) is 3/2; it must be in"),
                                           ("iid(geometric(0), 2)", "The argument p of geometric(0) is 0; it must be"),
                                           ("unif(3, 2)", "the lower bound must not exceed the upper bound")])
def test_sample_refuses_arguments_outside_the_range(factory, call, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)").replace("[", r"\[")):
        factory.parse("x", "x").sample("x", P(call))


def test_sample_from_replaces_the_variable_by_the_distribution(factory):
    function = factory.parse("1/3 * x^5 * y + 2/3 * x * y", "x", "y")
    drawn = unproven(factory.parse("p + (1 - p) * x^2", "x"))
    assert function.sample_from("x", drawn).is_equal(factory.parse("(p + (1 - p) * x^2) * y", "x", "y")).proven
    # a variable that the function does not have yet, and the only variable of a function
    assert factory.parse("y / 2", "y").sample_from("x", drawn).variables == {"x", "y"}
    assert factory.parse("x / 2", "x").sample_from("x", drawn).is_equal(factory.parse("(p + (1 - p) * x^2) / 2",
                                                                                      "x")).proven


@pytest.mark.parametrize("text, variables", [("x * y", ("x", "y")), ("y", ("y",)), ("1", ("",))])
def test_sample_from_refuses_a_distribution_of_other_variables(factory, text, variables):
    with pytest.raises(ValueError, match="A distribution of x has the variable x only"):
        factory.parse("x * y", "x", "y").sample_from("x", measure(factory.parse(text, *variables)))


@pytest.mark.parametrize("text, verdict", [("1/2 + 1/2 * x", "proven"), ("x / 2", "refuted"),
                                           ("p + (1 - p) * x", "undecided")])
def test_is_probability_generating_function(factory, text, verdict):
    result = factory.parse("x", "x").is_probability_generating_function(P(text), ("x",))
    assert getattr(result, verdict), result
    if result.refuted:
        assert "mass" in result.witness
