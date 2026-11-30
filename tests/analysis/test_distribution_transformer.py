import prodigy.language as language
import pytest

from prodigy.analysis.session import compute_discrete_distribution
from prodigy.analysis.config import ForwardAnalysisConfig
from tests.distribution.engines import ENGINES, engine_factory


@pytest.mark.parametrize("engine", ENGINES)
def test_context_injection(engine):
    factory = engine_factory(engine)
    program = language.parse_program("""
x: nat;
y: nat;
param p: real;
param n: nat;""")
    gf = factory.from_expr("z^3")
    result, error_prob = compute_discrete_distribution(
        program, gf, ForwardAnalysisConfig(engine=engine))
    assert result.get_variables() == {
        "x", "y", "z"
    } and result.get_parameters() == {"p", "n"}
