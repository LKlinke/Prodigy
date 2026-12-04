import random

import pytest
from pytest import raises
from prodigy import language

from prodigy.analysis.session import compute_discrete_distribution
from prodigy.analysis.config import ForwardAnalysisConfig
from tests.distribution.engines import ENGINES, engine_factory


@pytest.mark.parametrize("engine", ENGINES)
def test_subtraction_when_already_zero(engine):
    factory = engine_factory(engine)
    # subtraction is truncated at 0 (monus, #220)
    result, error_prob = compute_discrete_distribution(
        language.parse_program("""
x: nat;
x = 0;
x = x - 1;"""), factory.from_expr("x^5"),
        ForwardAnalysisConfig(engine=engine))
    assert result.is_equal(factory.from_expr("1", "x")).proven

    result, error_prob = compute_discrete_distribution(
        language.parse_program("""
x: nat;
x = 0;
x = x - 2 * x;"""), factory.from_expr("x^5"),
        ForwardAnalysisConfig(engine=engine))
    print(result)
    assert result.is_equal(factory.from_expr("1", "x")).proven

    # x - 2*x is 0 under monus, but the states with x < 2*x cannot be filtered on an infinite support
    with raises(NotImplementedError, match="truncated at 0"):
        compute_discrete_distribution(
            language.parse_program("""
x: nat;
x = x - 2 * x;"""), factory.poisson("x", "3"),
            ForwardAnalysisConfig(engine=engine))


@pytest.mark.parametrize("engine", ENGINES)
def test_addition_assignment(engine):
    factory = engine_factory(engine)
    rand_inc = random.randint(0, 100)
    rand_init = random.randint(0, 100)
    result, error_prob = compute_discrete_distribution(
        language.parse_program(f"""x: nat;
x = x + {rand_inc};"""), factory.from_expr(f"x^{rand_init}"),
        ForwardAnalysisConfig(engine=engine))
    assert result.is_equal(factory.from_expr(f"x^{rand_init + rand_inc}", "x")).proven


@pytest.mark.parametrize("engine", ENGINES)
def test_multiplication_assignment(engine):
    factory = engine_factory(engine)
    rand_factor = random.randint(0, 100)
    rand_init = random.randint(0, 100)
    result, error_prob = compute_discrete_distribution(
        language.parse_program(f"""x: nat;
x = x * {rand_factor};"""), factory.from_expr(f"x^{rand_init}"),
        ForwardAnalysisConfig(engine=engine))

    assert result.is_equal(factory.from_expr(f"x^{rand_init * rand_factor}", "x")).proven

    result, error_prob = compute_discrete_distribution(
        language.parse_program(f"""x: nat;
x = x * 1 / 2;"""), factory.from_expr(f"x^4"),
        ForwardAnalysisConfig(engine=engine))
    assert result.is_equal(factory.from_expr(f"x^2", "x")).proven
