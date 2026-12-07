"""Results speak the syntax of the program: queries, loop guards, certificates and steps are
written in .ppy (issue #106; the only syntax since v0.6.0, #489)."""
import json

from click.testing import CliRunner

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.session import AnalysisSession
from prodigy.language.ppy_printer import spell
from prodigy.cli import EXIT_UNDECIDED, cli
from prodigy.language import parse_program
from prodigy.language.ppy_parser import parse_ppy_expr

PPY = """x: nat;
c: nat;
x = 1;
while (x == 1 and c < 5) {
    {x = 0;} [1/2] {c = c + 1;}
}
if (c == 0) { x = 1; }
query Pr[x == 0 and not c == 1];
query Ex[c];
query Pr[c];
"""

# the same program with one statement per line and an explicit else
PPY_EXPANDED = """x: nat;
c: nat;
x = 1;
while (x == 1 and c < 5) {
    {
        x = 0;
    } [1/2] {
        c = c + 1;
    }
}
if (c == 0) {
    x = 1;
} else {
    skip;
}
query Pr[x == 0 and not c == 1];
query Ex[c];
query Pr[c];
"""


def _analyse(source, syntax, decision="iterate:iterations=5"):
    session = AnalysisSession(parse_program(source, syntax), source=source, config=ForwardAnalysisConfig(),
                              decisions={"0": decision}, record_steps=True, capture_output=True)
    return session.run().to_json()


def test_ppy_result_uses_ppy_spelling():
    result = _analyse(PPY, "ppy")
    assert result["status"] == "ok", result["error"]
    assert result["syntax"] == "ppy"
    assert [q["expr"] for q in result["queries"]] == ["x == 0 and not c == 1", "c", "c"]
    assert [q["text"] for q in result["program"]["queries"]] == ["query Pr[x == 0 and not c == 1];",
                                                                  "query Ex[c];", "query Pr[c];"]
    assert result["program"]["loops"][0]["cond"] == "x == 1 and c < 5"
    assert result["loops"][0]["cond"] == "x == 1 and c < 5"
    steps = "\n".join(step["instruction"] for step in result["steps"])
    assert "if (c == 0) {" in steps and ":=" not in steps


def test_the_layout_does_not_change_the_values():
    compact, expanded = _analyse(PPY, "ppy"), _analyse(PPY_EXPANDED, "ppy")
    assert [q["value"] for q in compact["queries"]] == [q["value"] for q in expanded["queries"]]
    assert compact["distribution"]["closed_form"] == expanded["distribution"]["closed_form"]


def test_certificate_equation_uses_the_program_syntax():
    source = "x: nat;\nc: nat;\nx = 1;\nwhile (x == 1) {\n    {x = 0;} [1/2] {c = c + 1;}\n}\nquery Ex[c];\n"
    result = _analyse(source, "ppy", "rational_function_enumeration")
    assert result["status"] == "ok", result["error"]
    assert "⟨I⟩_(x == 1)" in result["loops"][0]["certificates"][0]["equation"]


def test_cli_summary_uses_the_program_syntax(tmp_path):
    program = tmp_path / "program.ppy"
    program.write_text(PPY)
    output = CliRunner().invoke(cli, ["analyze", str(program), "--loop", "0=iterate:iterations=5"]).output
    assert "Pr[x == 0 and not c == 1] =" in output
    assert "marginal of c:" in output


def test_cli_main_prints_queries_in_the_program_syntax(tmp_path):
    program = tmp_path / "program.ppy"
    program.write_text(PPY)
    result = CliRunner().invoke(cli, ["main", str(program), "--loop", "0=iterate:iterations=5"])
    assert result.exit_code == 0, result.output
    assert "Probability of x == 0 and not c == 1:" in result.output


def test_cli_check_equality_reads_invariant_files_in_the_program_syntax(tmp_path):
    program = tmp_path / "geometric.ppy"
    program.write_text("x, c, temp: nat;\nwhile (x == 1) {\n    {x = 0;} [1/2] {c = c + 1;}\n    temp = 0;\n}\n")
    invariant = tmp_path / "invariant.ppy"
    invariant.write_text("x, c, temp: nat;\n"
                         "if (x == 1) {\n    temp = geometric(1/2);\n    c = c + temp;\n    x = 0;\n    temp = 0;\n}\n")
    # the loop asks for its strategy (1: invariant) and the invariant file
    result = CliRunner().invoke(cli, ["check_equality", str(program), str(invariant)], input=f"2\n{invariant}\n")
    # the invariant (upper_bound_by_superinvariant) gives an upper bound: one direction is proven (#395)
    assert result.exit_code == EXIT_UNDECIDED, result.output
    assert "one direction proven: first_below_second" in result.output


def test_result_json_states_the_syntax(tmp_path):
    program = tmp_path / "program.ppy"
    program.write_text(PPY)
    data = json.loads(CliRunner().invoke(cli, ["analyze", str(program), "--json", "--loop",
                                               "0=iterate:iterations=5"]).output)
    assert data["syntax"] == "ppy" and data["queries"][0]["expr"] == "x == 0 and not c == 1"
