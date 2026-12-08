"""
The synthesis strategies hand the program variables to their positivity rule (#295): parameters are real
coefficients, never series variables, so an invariant with a parameter of unknown sign is undecided, not refuted.
The rules themselves are tested in ``tests/distribution/test_positivity_rules.py``.
"""
import pytest
import sympy

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import DefaultStrategy, SynthesisStrategies
from prodigy.analysis.loops.invariants.exact.heuristics.templates.templates_factory import TemplateHeuristics
from prodigy.analysis.loop_strategies import Bound
from prodigy.analysis.session import AnalysisSession
from prodigy.distribution.gf.rules.positivity.heuristics_factory import PositivityHeuristics
from prodigy.language import parse_program
from tests.distribution.engines import ENGINES, skip_unless_installed


def _factory(engine):
    skip_unless_installed(engine)
    return ForwardAnalysisConfig(engine=engine).factory


def test_default_strategy_refutes_only_where_the_proof_fails():
    strategy = DefaultStrategy(variables=["x"], dist_factory=_factory("sympy"))
    heuristic = strategy.positivity_heuristics
    assert heuristic.is_positive("1/(1 - x + x^2)") is False
    assert heuristic.is_positive("1/(2 - x)") is True             # proven by the existing heuristic
    assert heuristic.is_positive("1/(1 + x)") is None


# -- every strategy hands the variables to its heuristic ---------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("strategy", [s for s in SynthesisStrategies if s != SynthesisStrategies.FROM_HEURISTICS])
def test_strategies_do_not_treat_parameters_as_variables(engine, strategy):
    built = SynthesisStrategies.make(strategy, ["x"], _factory(engine), max_degree=1)
    function = "p*x" if strategy in (SynthesisStrategies.INF_POLY, SynthesisStrategies.FIN_POLY) else "1/(1 - p*x)"
    assert built.positivity_heuristics.is_positive(sympy.S(function)) is None


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("heuristic", [PositivityHeuristics.POLYNOMIAL, PositivityHeuristics.TRUE_RAT_FUNC,
                                       PositivityHeuristics.MIXED_RAT_FUNC, PositivityHeuristics.ITERATE_TERMS])
def test_selectable_heuristics_do_not_treat_parameters_as_variables(engine, heuristic):
    built = SynthesisStrategies.make(SynthesisStrategies.FROM_HEURISTICS, ["x"], _factory(engine),
                                     templ_heuristic=TemplateHeuristics.DEFAULT, positivity_heuristic=heuristic,
                                     max_degree=1)
    assert built.positivity_heuristics.is_positive(sympy.S("p*x + 1 - p")) is None


# -- end to end ----------------------------------------------------------------------------------------------

# a geometric loop with a parameter: its least fixed point (1 + (1 - p)*t)/(1 - p*x) has non-negative
# coefficients only for 0 <= p <= 1, which the program does not state (parameters have no bounds)
GEOMETRIC_PARAMETER = """x: nat;
t: nat;
param p: real;
while (t == 0) {
    {
        t = 1;
    } [1 - p] {
        x = x + 1;
    }
}
query Pr[x == 0];
"""


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("strategy", [SynthesisStrategies.DEFAULT, SynthesisStrategies.SUM_THEN_RATIONAL,
                                      SynthesisStrategies.APART_OR_TOGETHER])
def test_parameter_invariant_is_undecided_not_refuted(engine, strategy):
    # apart_or_together reported "The invariant has negative coefficients": it expanded p as a series variable
    skip_unless_installed(engine)
    config = ForwardAnalysisConfig(engine=engine, strategy=strategy)
    session = AnalysisSession(parse_program(GEOMETRIC_PARAMETER), source=GEOMETRIC_PARAMETER, config=config,
                              decisions={"0": {"strategy": "check-occupation-invariant",
                                               "params": {"invariant": "(1 + (1 - p)*t)/(1 - p*x)"}}},
                              capture_output=True)
    result = session.run().to_json()
    assert result["status"] == "ok", result.get("error")
    loop = result["loops"][0]
    assert loop["kind"] == Bound.UNKNOWN
    assert loop["certificates"][0]["nonnegative"] is None
    assert not any("negative coefficients" in message for message in loop["messages"])
