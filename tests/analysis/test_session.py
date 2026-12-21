"""Tests for the non-interactive analysis API (sessions, loop strategies, JSON results)."""
import json
from fractions import Fraction

import pytest
from click.testing import CliRunner
from prodigy.language import parse_program

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loops.rules.common import finite_mass
from prodigy.analysis.loop_strategies import Bound
from prodigy.analysis.session import AnalysisSession, LoopRegistry, parse_decisions, validate_decisions
from prodigy.analysis.loops.api import LoopDecision
from prodigy.distribution.gf.sympy.engine import SympyGF
from prodigy.distribution.printing import print_result
from tests.distribution.engines import ENGINES, skip_unless_installed
from tests.programs import BIASED_WALK, GEOMETRIC_LOOP, with_queries

GEOMETRIC = with_queries(GEOMETRIC_LOOP, "Pr[c == 0]", "Ex[c]")

# terminates with probability 1/2 only

CONDITIONED = """x: nat;
c: nat;
x = 1;
while (x == 1) {
    {
        x = 0;
    } [1/2] {
        c = c + 1;
    }
}
observe(c < 3);
query Pr[c == 0];
"""


def analyse(source, decisions, **kwargs):
    config = ForwardAnalysisConfig()
    session = AnalysisSession(parse_program(source), source=source, config=config,
                              decisions=decisions, capture_output=True, **kwargs)
    return session.run().to_json()


def fraction(text):
    return Fraction(text.replace("^", "**")) if text is not None else None


def query(result, expr):
    return next(q for q in result["queries"] if q["expr"] == expr)


def test_loop_registry_assigns_ids_in_textual_order():
    source = """x: nat;
y: nat;
def f(z: nat) -> nat {
    while (z > 0) {
        z = z - 1;
    }
    return z;
}
while (x > 0) {
    x = x - 1;
    # while (comment) is ignored
    while (y > 0) {
        y = y - 1;
    }
}
"""
    loops = list(LoopRegistry(parse_program(source)))
    assert [(l.id, l.line, l.depth, l.function) for l in loops] == \
           [(0, 4, 0, "f"), (1, 9, 0, None), (2, 12, 1, None)]
    assert loops[1].cond == "x > 0"


def test_missing_decision_is_reported_not_asked():
    result = analyse(GEOMETRIC, {})
    assert result["status"] == "needs_decision"
    assert result["error"]["loop"]["id"] == 0
    assert result["error"]["loop"]["line"] == 4
    assert result["bounds"]["kind"] == Bound.UNKNOWN


def test_unrolling_gives_sound_interval_with_residual_mass():
    result = analyse(GEOMETRIC, {"0": "iterate:iterations=5"})
    assert result["status"] == "ok"
    assert result["bounds"]["kind"] == Bound.LOWER
    assert fraction(result["bounds"]["residual_mass"]) == Fraction(1, 32)
    pr = query(result, "c == 0")
    assert (fraction(pr["lower"]), fraction(pr["upper"])) == (Fraction(1, 2), Fraction(17, 32))
    expectation = query(result, "c")
    assert expectation["bound"] == Bound.LOWER and expectation["upper"] is None
    assert expectation["line"] == 12


def test_unrolling_until_fixpoint_is_exact():
    source = """x: nat;
y: nat;
x = 3;
while (x > 0) {
    x = x - 1;
    y = y + 2;
}
query Ex[y];
"""
    result = analyse(source, {"*": "iterate:iterations=10"})
    assert result["bounds"]["kind"] == Bound.EXACT
    assert query(result, "y")["value"] == "6"


def test_residual_is_rescaled_when_conditioning():
    result = analyse(CONDITIONED, {"0": {"strategy": "iterate", "params": {"iterations": 5}}})
    pr = query(result, "c == 0")
    lower, upper = fraction(pr["lower"]), fraction(pr["upper"])
    assert (lower, upper) == (Fraction(16, 29), Fraction(17, 29))
    assert lower <= Fraction(4, 7) <= upper  # exact posterior probability


def test_interval_without_termination_assumption():
    result = analyse(BIASED_WALK, {"0": "iterate:iterations=10"})
    pr = query(result, "x == 0")
    assert pr["bound"] == Bound.LOWER
    assert fraction(pr["lower"]) <= Fraction(1, 2) <= fraction(pr["upper"])


def test_evt_invariant_with_finite_mass_is_exact():
    result = analyse(GEOMETRIC, {"0": {"strategy": "check-occupation-invariant",
                                       "params": {"invariant": "(x + 1/2)/(1 - c/2)"}}})
    assert result["bounds"]["kind"] == Bound.EXACT
    certificate = result["loops"][0]["certificates"][0]
    assert certificate["nonnegative"] is True and certificate["finite_mass"] is True
    assert certificate["mass"] == "3"
    assert query(result, "c")["value"] == "1"


def test_spurious_fixed_point_is_only_an_upper_bound():
    # The synthesised invariant has infinite mass: Prodigy's value 1 is wrong (truth: 1/2),
    # and the result must not claim more than an upper bound.
    result = analyse(BIASED_WALK, {"0": "rational-function-enumeration"})
    assert result["bounds"]["kind"] == Bound.UPPER
    pr = query(result, "x == 0")
    assert pr["lower"] is None and fraction(pr["upper"]) >= Fraction(1, 2)
    assert result["loops"][0]["certificates"][0]["finite_mass"] is False


def test_program_equivalence_is_an_upper_bound_by_superinvariant():
    # the example geometric with its invariant
    source = """x: nat;
c: nat;
temp: nat;
x = 1;
while (x == 1) {
    {
        x = 0;
    } [1/2] {
        c = c + 1;
    }
    temp = 0;
}
query Pr[c == 0];
"""
    invariant = """x: nat;
c: nat;
temp: nat;
if (x == 1) {
    temp = geometric(1/2);
    c = c + temp;
    x = 0;
    temp = 0;
} else {
    skip;
}
"""
    result = analyse(source, {"0": {"strategy": "check-program-equivalence", "params": {"invariant": invariant}}})
    assert result["status"] == "ok", result["error"]
    assert result["bounds"]["kind"] == Bound.UPPER
    assert result["loops"][0]["certificates"][0]["verdict"] == "verified"
    assert fraction(query(result, "c == 0")["upper"]) == Fraction(1, 2)


def test_refuted_invariant_reports_counterexample():
    invariant = """x: nat;
c: nat;
x = 0;
"""
    result = analyse(GEOMETRIC, {"0": {"strategy": "check-program-equivalence", "params": {"invariant": invariant}}})
    assert result["status"] == "error"
    assert result["error"]["details"]["verdict"] == "refuted"
    assert result["error"]["details"]["witness"]["state"]
    assert "refuted" in result["error"]["message"]
    assert result["loops"][0]["failed"]


def test_invariant_without_a_witness_is_not_proven_instead_of_refuted(monkeypatch):
    # Issue #403: the raw "different" of the check may come from approximated loops in the body; the
    # invariant is refuted only with a witness
    monkeypatch.setattr("prodigy.analysis.loops.witness.search_witness", lambda *args, **kwargs: None)
    invariant = """x: nat;
c: nat;
x = 0;
"""
    result = analyse(GEOMETRIC, {"0": {"strategy": "check-program-equivalence", "params": {"invariant": invariant}}})
    assert result["status"] == "error"
    assert result["error"]["details"]["verdict"] == "unknown"
    assert result["error"]["details"]["counterexample"]
    assert "not proven" in result["error"]["message"] and "refuted" not in result["error"]["message"].replace(
        "not refuted", "")


def test_interactive_session_numbers_its_menu(monkeypatch):
    prompts = []
    answers = iter(["6", "4"])

    def fake_input(prompt=""):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    program = parse_program(GEOMETRIC)
    session = AnalysisSession.interactive(program, source=GEOMETRIC, capture_output=True)
    result = session.run().to_json()
    assert prompts[0].startswith("While Instruction has only limited support. Choose an option:\n[1]: Automatic: ")
    # numbered by group (registry.menu_entries); the texts are the titles and summaries that the GUI and
    # `prodigy strategies` show (#324)
    assert "[4]: Rational function enumeration: Like Check occupation invariant" in prompts[0]
    assert "[5]: Ask a language model for an occupation invariant: " in prompts[0]
    assert "[6]: Iterate N times: A lower bound whose missing mass makes every query an interval" in prompts[0]
    assert "[9]: Ask a language model for a finite occupation subinvariant: " in prompts[0]
    assert "[10]: Linear program search: Lower and upper bounds" in prompts[0]
    assert "[11]: Explore occupation times: " in prompts[0]
    assert prompts[0].endswith("[q]: Quit.\n")
    assert prompts[1] == "Specify a maximum iteration limit: "
    assert fraction(result["bounds"]["residual_mass"]) == Fraction(1, 16)


def test_decision_parsing_and_validation():
    assert LoopDecision.parse_spec("iterate:iterations=7") == LoopDecision("iterate", {"iterations": "7"})
    decisions = parse_decisions({"0": "iterate:iterations=x", "1": "nonsense", "*": {"strategy": "rational-function-enumeration"}})
    problems = validate_decisions(decisions, LoopRegistry(parse_program(GEOMETRIC)))
    assert any("Iterations" in p for p in problems)
    assert any("Unknown loop strategy 'nonsense'" in p for p in problems)
    assert any("no loop with this id" in p for p in problems)


@pytest.mark.parametrize("expression, expected", [
    ("(x + 1/2)/(1 - c/2)", (True, 3)),
    ("1/(1 - 2*x)", (False, None)),
    ("(1 + x)/(1 - x)", (False, None)),
    ("1/(1 - p*x)", (None, None)),
    ("(1 - sqrt(1 - c^2))/c", (None, None)),
])
def test_finite_mass(expression, expected):
    verdict, mass = finite_mass(SympyGF.from_expr(expression, "x", "c"))
    assert (True if verdict.proven else False if verdict.refuted else None) is expected[0]
    assert (print_result(mass).text == str(expected[1])) if expected[1] is not None else mass is None


def test_result_is_json_serialisable_and_complete():
    result = analyse(GEOMETRIC, {"0": "iterate:iterations=3"}, record_steps=True, coefficient_limit=5)
    text = json.dumps(result)
    assert json.loads(text)["schema"] == "prodigy/analysis-result@1"
    marginal = result["distribution"]["marginals"]["c"]
    assert [row["value"] for row in marginal["rows"]] == [0, 1, 2]
    assert all("upper" in row for row in marginal["rows"])
    assert len(result["steps"]) == 4
    assert result["program"]["variables"] == {"x": "nat", "c": "nat"}


def test_cli_analyze(tmp_path):
    from prodigy.cli import cli  # pylint: disable=import-outside-toplevel
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    runner = CliRunner()
    result = runner.invoke(cli, ["analyze", str(program), "--loop", "0=iterate:iterations=5", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["status"] == "ok" and data["bounds"]["kind"] == "lower"

    missing = runner.invoke(cli, ["analyze", str(program)])
    assert missing.exit_code == 2
    assert "No strategy chosen for loop 0" in missing.output


def test_inner_upper_bound_keeps_outer_invariant_sound():
    from prodigy.web.examples import ExampleLibrary  # pylint: disable=import-outside-toplevel
    from tests.examples.catalog import ROOT  # pylint: disable=import-outside-toplevel
    example = ExampleLibrary(ROOT).load("nested_while/equivalence")
    decisions = example["suggestion"]["decisions"]
    assert set(decisions) == {"0", "1"}
    result = analyse(example["source"], decisions, input_distribution="x")
    assert result["status"] == "ok", result["error"]
    assert result["bounds"]["kind"] == Bound.UPPER
    loops = {loop["id"]: loop for loop in result["loops"]}
    assert loops[1]["inside_checks"] == 1 and loops[0]["kind"] == Bound.UPPER


def test_prodigy_version_without_package_metadata(monkeypatch):
    """Without metadata (sources not installed) the version comes from prodigy/_version.py."""
    # pylint: disable=import-outside-toplevel
    import importlib.metadata
    from prodigy._version import __version__
    from prodigy.analysis.result import prodigy_version

    assert prodigy_version() == importlib.metadata.version("prodigy-ppl")

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert prodigy_version() == __version__ != "unknown"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("invariant", ["(x + 1/3)/(1 - c/2)", "x/(1 - c)"])
def test_refuted_invariant_carries_no_guarantee(engine, invariant):
    # Issue #121: the error result used to report bounds.kind = "exact".
    skip_unless_installed(engine)
    config = ForwardAnalysisConfig(engine=engine)
    decisions = {"0": {"strategy": "check-occupation-invariant", "params": {"invariant": invariant}}}
    session = AnalysisSession(parse_program(GEOMETRIC), source=GEOMETRIC, config=config,
                              decisions=decisions, capture_output=True)
    result = session.run().to_json()
    assert result["status"] == "error"
    assert result["bounds"]["kind"] == Bound.UNKNOWN
    assert result["bounds"]["residual_mass"] is None
    assert result["distribution"] is None
    assert result["loops"][0]["kind"] == Bound.UNKNOWN and result["loops"][0]["failed"]


@pytest.mark.parametrize("status", ["error", "needs_decision", "timeout", "cancelled"])
def test_unsuccessful_result_never_reports_a_guarantee(status):
    from prodigy.analysis.result import AnalysisResult  # pylint: disable=import-outside-toplevel
    for kind in (Bound.EXACT, Bound.LOWER, Bound.UPPER):
        result = AnalysisResult(status=status, bounds={"kind": kind, "residual_mass": "0"})
        assert result.to_json()["bounds"]["kind"] == Bound.UNKNOWN
    assert AnalysisResult(bounds={"kind": Bound.EXACT}).to_json()["bounds"]["kind"] == Bound.EXACT
