import pytest
from prodigy import language

from prodigy.analysis.session import compute_discrete_distribution
from prodigy.analysis.config import ForwardAnalysisConfig
from tests.distribution.engines import ENGINES, engine_factory


@pytest.mark.parametrize("engine", ENGINES)
def test_ite_statement(engine):
    factory = engine_factory(engine)
    result, error_prob = compute_discrete_distribution(
        language.parse_program("""
x: nat;
y: nat;

if (x > y) {
    x = x + 1;
} else {
    y = y + 1;
}"""), factory.from_expr("x*y"),
        ForwardAnalysisConfig(engine=engine))
    assert result.is_equal(factory.from_expr("x*y^2", "x", "y")).proven
