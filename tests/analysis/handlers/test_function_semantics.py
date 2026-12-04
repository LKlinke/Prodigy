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
    assert res.is_equal(factory.from_expr("x^42")).proven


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
