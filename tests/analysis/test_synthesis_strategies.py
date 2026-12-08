"""Tests for the synthesis strategies, in particular FROM_HEURISTICS (issue #67)."""
import pytest
from click.testing import CliRunner
from prodigy.language import parse_program

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.distribution.gf.rules.positivity.heuristics_factory import PositivityHeuristics
from prodigy.distribution.gf.rules.positivity.iterate_terms import IterateTermsHeuristic
from prodigy.distribution.gf.rules.positivity.polynomial_positivity import (
    FinitePolynomialPositivity)
from prodigy.distribution.gf.rules.positivity.rational_function import RationalFunctionDenomSign, \
    SingleRationalFunction
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import (SELECTABLE_POSITIVITY_HEURISTICS,
                                                                  DefaultStrategy, FinitePolynomial, FromHeuristics,
                                                                  SynthesisStrategies)
from prodigy.analysis.loops.invariants.exact.heuristics.templates.polynomial_function import PolynomialEnumeration
from prodigy.analysis.loops.invariants.exact.heuristics.templates.rational_function import RationalFunctionMaxDeg
from prodigy.analysis.loops.invariants.exact.heuristics.templates.templates_factory import TemplateHeuristics
from prodigy.analysis.exceptions import HeuristicsError
from prodigy.analysis.session import AnalysisSession
from prodigy.cli import cli

# The occupation invariant 2*x + 1 is a polynomial, so the polynomial heuristics find it.
GEOMETRIC = """x: nat;
x = 1;
while (x == 1) {
    {
        x = x - 1;
    } [1/2] {
        skip;
    }
}
"""

FACTORY = ForwardAnalysisConfig().factory


@pytest.mark.parametrize("template, template_class", [
    (TemplateHeuristics.DEFAULT, RationalFunctionMaxDeg),
    (TemplateHeuristics.POLY, PolynomialEnumeration),
])
@pytest.mark.parametrize("positivity, positivity_class", [
    (PositivityHeuristics.DEFAULT, RationalFunctionDenomSign),
    (PositivityHeuristics.MIXED_RAT_FUNC, RationalFunctionDenomSign),
    (PositivityHeuristics.TRUE_RAT_FUNC, SingleRationalFunction),
    (PositivityHeuristics.POLYNOMIAL, FinitePolynomialPositivity),
    (PositivityHeuristics.ITERATE_TERMS, IterateTermsHeuristic),
])
def test_from_heuristics_uses_the_chosen_heuristics(template, template_class, positivity, positivity_class):
    strategy = SynthesisStrategies.make(SynthesisStrategies.FROM_HEURISTICS, ["x"], FACTORY,
                                        templ_heuristic=template, positivity_heuristic=positivity)
    assert isinstance(strategy, FromHeuristics)
    assert isinstance(strategy.template_heuristics, template_class)
    assert isinstance(strategy.positivity_heuristics, positivity_class)
    assert next(iter(strategy.template_heuristics.generate())) is not None


def test_poly_template_respects_the_maximum_degree():
    strategy = FromHeuristics(["x"], FACTORY, TemplateHeuristics.POLY, PositivityHeuristics.POLYNOMIAL, max_degree=2)
    assert len(list(strategy.template_heuristics.generate())) == 3


@pytest.mark.parametrize("missing", [
    {"positivity_heuristic": PositivityHeuristics.DEFAULT},
    {"templ_heuristic": TemplateHeuristics.DEFAULT},
    {},
])
def test_from_heuristics_needs_both_heuristics(missing):
    with pytest.raises(HeuristicsError, match="from_heuristics needs a"):
        SynthesisStrategies.make(SynthesisStrategies.FROM_HEURISTICS, ["x"], FACTORY, **missing)


@pytest.mark.parametrize("combinator", [PositivityHeuristics.OR, PositivityHeuristics.AND,
                                        PositivityHeuristics.NOT, PositivityHeuristics.INDIVIDUAL_SUM])
def test_combining_positivity_heuristics_are_rejected(combinator):
    assert combinator.name.lower() not in SELECTABLE_POSITIVITY_HEURISTICS
    with pytest.raises(HeuristicsError, match="cannot be used on its own"):
        SynthesisStrategies.make(SynthesisStrategies.FROM_HEURISTICS, ["x"], FACTORY,
                                 templ_heuristic=TemplateHeuristics.DEFAULT, positivity_heuristic=combinator)


def test_other_strategies_keep_their_own_heuristics():
    strategy = SynthesisStrategies.make(SynthesisStrategies.FIN_POLY, ["x"], FACTORY,
                                        templ_heuristic=TemplateHeuristics.DEFAULT,
                                        positivity_heuristic=PositivityHeuristics.TRUE_RAT_FUNC)
    assert isinstance(strategy, FinitePolynomial)
    assert isinstance(strategy.template_heuristics, PolynomialEnumeration)
    assert isinstance(strategy.positivity_heuristics, FinitePolynomialPositivity)
    assert isinstance(SynthesisStrategies.make(SynthesisStrategies.DEFAULT, ["x"], FACTORY), DefaultStrategy)


def test_from_config_passes_the_configured_heuristics():
    config = ForwardAnalysisConfig(strategy=SynthesisStrategies.FROM_HEURISTICS,
                                   templ_heuristic=TemplateHeuristics.POLY,
                                   positivity_heuristic=PositivityHeuristics.POLYNOMIAL)
    strategy = SynthesisStrategies.from_config(config, ["x"])
    assert isinstance(strategy.template_heuristics, PolynomialEnumeration)
    assert isinstance(strategy.positivity_heuristics, FinitePolynomialPositivity)


def test_cli_synthesises_with_the_chosen_heuristics(tmp_path):
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    runner = CliRunner()
    poly = runner.invoke(cli, ["synthesize", "--heuristic", "from_heuristics", "--template-heuristic", "poly",
                               "--positivity-rule", "polynomial", str(program)])
    assert poly.exit_code == 0, poly.output
    assert "Invariant: 2*x + 1" in poly.output
    assert "d_0" not in poly.output  # polynomial templates have no denominator
    rational = runner.invoke(cli, ["synthesize", "--heuristic", "from_heuristics", str(program)])
    assert rational.exit_code == 0, rational.output
    # the rational templates have the denominator constant 1, so the first two are polynomials here
    assert "Invariant candidate: n_0 + n_1*x" in rational.output and "Invariant: 2*x + 1" in rational.output


def test_cli_rejects_heuristics_without_from_heuristics(tmp_path):
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    runner = CliRunner()
    result = runner.invoke(cli, ["synthesize", "--template-heuristic", "poly", str(program)])
    assert result.exit_code == 2
    assert "only apply to --heuristic from_heuristics" in result.output
    result = runner.invoke(cli, ["synthesize", "--heuristic", "from_heuristics", "--positivity-rule", "or",
                                 str(program)])
    assert result.exit_code == 2
    assert "Invalid value for '--positivity-rule'" in result.output


def test_cli_refuses_the_old_name_of_the_positivity_rule(tmp_path):
    """``--pos-heuristic``, the name of ``--positivity-rule`` before v0.7.0 (#552), was removed without an alias."""
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    old = CliRunner().invoke(cli, ["synthesize", "--heuristic", "from_heuristics", "--template-heuristic", "poly",
                                   "--pos-heuristic", "polynomial", str(program)])
    assert old.exit_code == 2 and "No such option '--pos-heuristic'" in old.output


@pytest.mark.parametrize("command", [["analyze", "--loop", "0=rfe"], ["main"], ["compare"]])
def test_the_commands_that_run_synthesis_take_the_heuristic(tmp_path, command):
    """``--heuristic`` and its companions moved from the global options to the commands that may run occupation
    invariant synthesis (decision 34); the global option ``--strategy`` is gone."""
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    files = [str(program)] * (2 if command == ["compare"] else 1)
    result = CliRunner().invoke(cli, [command[0], "--heuristic", "from_heuristics", "--template-heuristic", "poly",
                                      "--help"])
    assert result.exit_code == 0 and "--heuristic" in result.output, result.output
    refused = CliRunner().invoke(cli, [command[0], "--template-heuristic", "poly", *command[1:], *files])
    assert refused.exit_code == 2 and "only apply to --heuristic from_heuristics" in refused.output
    old = CliRunner().invoke(cli, ["--strategy", "from_heuristics", *command, *files])
    assert old.exit_code == 2 and "No such option '--strategy'" in old.output


def test_session_synthesises_with_the_chosen_heuristics():
    config = ForwardAnalysisConfig(use_simplification=True, strategy=SynthesisStrategies.FROM_HEURISTICS,
                                   templ_heuristic=TemplateHeuristics.POLY,
                                   positivity_heuristic=PositivityHeuristics.POLYNOMIAL)
    session = AnalysisSession(parse_program(GEOMETRIC), source=GEOMETRIC, config=config,
                              decisions={"0": "rational-function-enumeration"}, capture_output=True)
    result = session.run().to_json()
    assert result["status"] == "ok" and result["loops"][0]["kind"] == "exact"
    certificate = result["loops"][0]["certificates"][0]
    assert certificate["synthesis_strategy"] == "FROM_HEURISTICS"
    assert certificate["invariant"] == "2*x + 1"
