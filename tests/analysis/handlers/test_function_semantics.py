import pytest
from prodigy.language.compiler import compile_program

from prodigy.analysis.session import compute_discrete_distribution
from prodigy.analysis.config import ForwardAnalysisConfig
from tests.distribution.engines import ENGINES, engine_factory


@pytest.mark.parametrize("engine", ENGINES)
def test_basic_function(engine):
    factory = engine_factory(engine)
    prog = compile_program("""
def f(y: nat) -> nat {
    y = 42;
    return y;
}
x: nat;
x = f(y = 5);""")
    res, error_prob = compute_discrete_distribution(
        prog, factory.one(), ForwardAnalysisConfig(engine=engine))
    assert res.is_equal(factory.parse("x^42")).proven


@pytest.mark.parametrize("engine", ENGINES)
def test_parameter(engine):
    factory = engine_factory(engine)
    prog = compile_program("""
def f(y: nat) -> nat {
    y = geometric(p);
    return y;
}
x: nat;
param p: real;
x = f();""")
    res, error_prob = compute_discrete_distribution(
        prog, factory.one(), ForwardAnalysisConfig(engine=engine))
    assert res.is_equal(factory.geometric('x', 'p')).proven


@pytest.mark.parametrize("engine", ENGINES)
def test_an_observation_in_the_body_of_a_state_whose_mass_has_a_parameter(engine):
    """The body fails with probability 1/4 in every state of the caller; the mass p of the state is a parameter."""
    factory = engine_factory(engine)
    prog = compile_program("""
def f() -> nat {
    a: nat = bernoulli(1/2);
    b: nat = bernoulli(1/2);
    observe(a + b >= 1);
    return a + b;
}
param p: real;
x: nat;
y: nat;
y = bernoulli(p);
observe(y == 1);
x = f();""")
    config = ForwardAnalysisConfig(engine=engine, normalize=False)
    res, error_prob = compute_discrete_distribution(prog, factory.one(), config)
    assert res.is_equal(factory.parse("p * y * (x/2 + x^2/4)", "x", "y")).proven
    assert error_prob.is_equal(factory.parse("1 - p + p/4", "")).proven
