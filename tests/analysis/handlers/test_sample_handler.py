import pytest
from prodigy import language

from prodigy.analysis.session import compute_discrete_distribution
from prodigy.analysis.config import ForwardAnalysisConfig
from tests.distribution.engines import ENGINES, engine_factory


@pytest.mark.parametrize("engine", ENGINES)
def test_iid_predefined_distributions(engine):
    factory = engine_factory(engine)
    distributions = {
        "geometric(p)": factory.geometric("x", "p").with_parameters("p", "n"),
        "binomial(n,p)": factory.binomial("x", "n", "p"),
        "negative_binomial(3,p)": factory.negative_binomial("x", 3, "p").with_parameters("p", "n"),
        "poisson(n)": factory.poisson("x", "n").with_parameters("p", "n"),
        "bernoulli(p)": factory.bernoulli("x", "p").with_parameters("p", "n"),
        "unif(n, n+10)": factory.uniform("x", "n",
                                         "n+10").with_parameters("p", "n"),
        "logdist(p)": factory.log("x", "p").with_parameters("p", "n")
    }

    for distribution in distributions.keys():
        result, error_prob = compute_discrete_distribution(
            language.parse_program("""
                    x: nat;
                    param n: nat;
                    param p: real;

                    x = iid(%s, x);
                """ % distribution), factory.from_expr('x', 'x'),
            ForwardAnalysisConfig(engine=engine))
        assert result == distributions[distribution], distribution


@pytest.mark.parametrize("engine", ENGINES)
def test_iid_update(engine):
    factory = engine_factory(engine)
    result, error_prob = compute_discrete_distribution(
        language.parse_program("""
x: nat;
param p: real;

x = binomial(5, p);
x = iid(geometric(p), x);"""), factory.one('x'),
        ForwardAnalysisConfig(engine=engine))
    assert result.is_equal(factory.from_expr("(p^2/(1-(1-p)*x) + 1 - p)^5", "x")).proven
