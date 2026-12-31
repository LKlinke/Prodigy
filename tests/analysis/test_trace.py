"""The step trace of the forward analysis (issue #148): source positions, steps with their
distributions and guarantees, loop iterates, certificate checks in words, watches, hints and the
command-line flags built on it."""
import json

import pytest
from click.testing import CliRunner

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import LoopIterate
from prodigy.analysis.loop_strategies import Bound
from prodigy.analysis.loops.api import Guarantee
from tests.values_as_sympy import sym
from prodigy.analysis.session import AnalysisSession
from prodigy.analysis.certificate_checks import certificate_checks
from prodigy.analysis.trace import (MARGINALS_OUT_OF_TIME, MARGINALS_TOO_LARGE, MARGINALS_TURNED_OFF, TraceLimits,
                                    cut_visible, describe_step, visible_length,
                                    InvalidWatchError, Tracer, _LoopFrame, parse_watch)
from prodigy.cli import cli
from prodigy.language import parse_program
from prodigy.language.ast.walk import Walk, walk_instrs
from prodigy.language.positions import span_of
from tests.distribution.engines import ENGINES

Engine = ForwardAnalysisConfig.Engine
PPY = """# a coin is flipped until heads
x: nat = 1;
c: nat;
while (x == 1) {
    { x = 0; } [1/2] { c = c + 1; }
}
if (c > 2) {
    c = 2;
} else {
    skip;
}
observe(c < 2);
query Pr[c == 0];
"""

# the same program with one statement per line
PPY_EXPANDED = """# a coin is flipped until heads
x: nat;
c: nat;
x = 1;
while (x == 1) {
    {
        x = 0;
    } [1/2] {
        c = c + 1;
    }
}
if (c > 2) {
    c = 2;
} else {
    skip;
}
observe(c < 2);
query Pr[c == 0];
"""

# line of each top-level step and of the two branch steps, in the order of the trace
PPY_LINES = [2, 3, 4, 7, 8, 10, 12, 13]


def _run(source, syntax, engine=Engine.SYMPY, decision="iterate:iterations=6", **kwargs):
    config = ForwardAnalysisConfig(engine=engine)
    session = AnalysisSession(parse_program(source, syntax), source=source, config=config,
                              decisions={"0": decision}, record_steps=True, capture_output=True, **kwargs)
    return session.run().to_json()


# ---- source positions ------------------------------------------------------------------

def test_every_parsed_instruction_has_a_span_in_both_layouts():
    for source in (PPY, PPY_EXPANDED):
        program = parse_program(source, "ppy")
        lines = source.split("\n")
        for ref in walk_instrs(Walk.DOWN, program.instructions):
            span = span_of(ref.val)
            assert span is not None, ref.val
            start = lines[span.line - 1][span.column - 1:]
            assert start and not start[0].isspace(), start
            assert span.end_line >= span.line


def test_spans_survive_block_lowering_and_switch():
    source = "n: nat = 3;\nwhile (n > 0) {\n    c: nat = n % 2;\n    n = n - 1 - c;\n}\n" \
             "switch (n) { case 0: { n = 1; } default: { skip; } }\n"
    program = parse_program(source, "ppy")
    loop = program.instructions[1]
    assert (span_of(loop).line, span_of(loop).end_line) == (2, 5)
    assert [span_of(i).line if span_of(i) else None for i in loop.body] == [3, 4, None]  # c := 0 is generated
    assert (span_of(loop.body[0]).column, span_of(program.instructions[2]).line) == (5, 6)


def test_equality_and_printing_ignore_spans():
    first, second = parse_program("""x: nat;
x = 1;""", "ppy"), parse_program("""x: nat;

x = 1;""", "ppy")
    assert span_of(first.instructions[0]).line != span_of(second.instructions[0]).line
    assert first.instructions == second.instructions and str(first) == str(second)


# ---- steps -------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
def test_trace_steps_with_positions_distributions_and_guarantees(engine):
    result = _run(PPY, "ppy", engine, watches=["Pr[c == 0]"])
    assert result["status"] == "ok", result["error"]
    steps = [s for s in result["steps"] if s["kind"] != "normalize"]
    assert [s["line"] for s in steps] == PPY_LINES
    by_kind = {s["kind"]: s for s in steps}
    loop_step, if_step = by_kind["while"], by_kind["if"]
    assert loop_step["column"] == 1 and loop_step["end_line"] == loop_step["line"] + 2
    # before the loop all mass is at x = 1, c = 0; afterwards a lower bound with residual 1/64
    assert sym(loop_step["before"]["mass"]) == 1 and loop_step["before"]["bound"] == Bound.EXACT
    assert sym(loop_step["after"]["mass"]) == sym("63/64")
    assert loop_step["bound"] == Bound.LOWER and sym(loop_step["residual_mass"]) == sym("1/64")
    assert loop_step["after"]["marginals"]["c"]["rows"][0]["value"] == 0
    assert sym(loop_step["after"]["marginals"]["c"]["rows"][0]["prob"]) == sym("1/2")
    # the branches are nested steps on their sub-distributions
    then_step, else_step = [s for s in steps if s["parent"] == if_step["index"]]
    assert (then_step["branch"], else_step["branch"], then_step["depth"]) == ("then", "else", 1)
    assert sym(then_step["before"]["mass"]) == sym("7/64")
    assert sym(else_step["before"]["mass"]) == sym("7/8")
    # watches answer as a query at that place would, with the same interval rules
    observe_step = by_kind["observe"]
    watch = observe_step["watches"][0]
    # D = 1 - 15/64 = 49/64 after the observation; the residual 1/64 is rescaled to 1/49
    assert sym(watch["lower"]) == sym("32/49") and sym(watch["upper"]) == sym("33/49")
    assert watch["bound"] == Bound.LOWER
    assert sym(steps[0]["watches"][0]["value"]) == 1 and not then_step["watches"]
    assert result["queries"][0]["lower"] == watch["lower"]
    assert all(s["time"] >= 0 and s["size_after"] > 0 for s in steps)
    assert {h["kind"] for h in result["trace"]["hints"]} >= {"growth", "time"}


@pytest.mark.parametrize("engine", ENGINES)
def test_iterates_shrink_the_residual(engine):
    result = _run(PPY, "ppy", engine, decision="iterate:iterations=6")
    loop = next(s for s in result["steps"] if s["kind"] == "while")["loop"]
    assert loop["strategy"] == "iterate" and loop["kind"] == Bound.LOWER and loop["iterations"] == 6
    iterates = loop["iterates"]
    assert [i["iteration"] for i in iterates] == list(range(7))
    inside = [sym(i["inside_mass"]) for i in iterates]
    assert inside == [sym(1) / 2 ** k for k in range(7)]
    terminated = [sym(i["distribution"]["mass"]) for i in iterates]
    assert terminated == [1 - m for m in inside]
    assert all(i["distribution"]["bound"] == Bound.LOWER for i in iterates)
    assert sym(iterates[-1]["distribution"]["residual_mass"]) == sym("1/64")
    assert [c["status"] for c in loop["checks"]] == ["info", "info"]


def test_iterates_are_thinned_evenly_and_keep_the_last():
    result = _run(PPY, "ppy", decision="iterate:iterations=30", trace_limits=TraceLimits(iterates=5, coefficients=0))
    loop = next(s for s in result["steps"] if s["kind"] == "while")["loop"]
    iterations = [i["iteration"] for i in loop["iterates"]]
    assert iterations[0] == 0 and iterations[-1] == 30 and len(iterations) <= 7
    assert all(i % loop["stride"] == 0 for i in iterations[:-1])


@pytest.mark.parametrize("engine", ENGINES)
def test_fixed_point_iteration_is_exact(engine):
    source = "x: nat;\nwhile (x < 3) {\n    x = x + 1;\n}\nquery Pr[x == 3];\n"
    result = _run(source, "ppy", engine, decision="iterate:iterations=10")
    loop_step = result["steps"][0]  # a declaration without a value is no instruction
    assert loop_step["kind"] == "while"
    assert loop_step["bound"] == Bound.EXACT
    assert loop_step["loop"]["iterates"][-1]["distribution"]["bound"] == Bound.EXACT
    assert {c["label"]: c["status"] for c in loop_step["loop"]["checks"]}["Residual mass"] == "passed"


@pytest.mark.parametrize("engine", ENGINES)
def test_occupation_time_exploration_iterates(engine):
    result = _run(PPY.replace("observe(c < 2);\n", ""), "ppy", engine, decision="explore-occupation-times:iterations=4")
    loop = next(s for s in result["steps"] if s["kind"] == "while")["loop"]
    masses = [sym(i["distribution"]["mass"]) for i in loop["iterates"]]
    # the first application of Ψ only gives the input, nothing has left the loop yet
    assert masses == [0, sym("1/2"), sym("3/4"), sym("7/8")]
    assert sym(loop["iterates"][-1]["inside_mass"]) == sym("1/8")
    assert all(i["distribution"]["bound"] == Bound.LOWER for i in loop["iterates"])


@pytest.mark.parametrize("engine", ENGINES)
def test_certified_occupation_invariant_lists_its_checks(engine):
    result = _run(PPY.replace("observe(c < 2);\n", ""), "ppy", engine,
                  decision="check-occupation-invariant:invariant=(2*x + 1)/(2 - c)")
    assert result["status"] == "ok", result["error"]
    loop_step = next(s for s in result["steps"] if s["kind"] == "while")
    assert loop_step["bound"] == Bound.EXACT
    checks = loop_step["loop"]["checks"]
    assert [c["label"] for c in checks] == ["Fixed point", "Non-negative", "Finite mass"]
    assert all(c["status"] == "passed" for c in checks)
    # the check of the invariant is a sub-analysis: no steps from inside it
    assert all(s["depth"] == 0 or s["parent"] is not None for s in result["steps"])
    assert not loop_step["loop"]["iterates"]


@pytest.mark.parametrize("engine", ENGINES)
def test_refuted_invariant_explains_why_and_has_no_distribution(engine):
    result = _run(PPY.replace("observe(c < 2);\n", ""), "ppy", engine, decision="check-occupation-invariant:invariant=1/(1-c)")
    assert result["status"] == "error"
    loop_step = next(s for s in result["steps"] if s["kind"] == "while")
    assert loop_step["after"] is None and loop_step["bound"] == Bound.UNKNOWN and loop_step["error"]
    assert loop_step["loop"]["failed"]
    check = loop_step["loop"]["checks"][0]
    assert check["status"] == "failed" and "is not a fixed point" in check["text"] and "occupation_time_step(I) − I" in check["text"]
    assert loop_step is result["steps"][-1] or all(s["index"] < loop_step["index"] for s in result["steps"][:-1])


def test_failed_subinvariant_names_the_negative_coefficient():
    result = _run(PPY.replace("observe(c < 2);\n", ""), "ppy", decision="check-finite-occupation-subinvariant:subinvariant=(x+1)/(1-c)")
    check = next(s for s in result["steps"] if s["kind"] == "while")["loop"]["checks"][0]
    assert check["status"] == "failed"
    assert check["text"].startswith("occupation_time_step(ν) − ν has the negative coefficient -1/2 at")


def test_program_equivalence_is_an_upper_bound_not_exact():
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
    invariant = ("""x: nat;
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
""")
    result = _run(source, "ppy", decision={"strategy": "check-program-equivalence", "params": {"invariant": invariant}})
    assert result["status"] == "ok", result["error"]
    loop_step = result["steps"][1]
    assert loop_step["bound"] == Bound.UPPER and loop_step["after"]["bound"] == Bound.UPPER
    statuses = {c["label"]: c["status"] for c in loop_step["loop"]["checks"]}
    assert statuses == {"Fixed point": "passed", "Superinvariant": "info"}


def test_iterate_after_an_upper_bound_has_no_guarantee():
    session = AnalysisSession(parse_program("x: nat;", "ppy"), record_steps=True)
    tracer = session.tracer
    dist = ForwardAnalysisConfig().factory.parse("x/2", "x")
    frame = _LoopFrame(task=None, entry={}, before=Guarantee(Bound.UPPER))
    tracer._record_iterate(frame, LoopIterate(1, dist, residual=sym("1/2")))  # pylint: disable=protected-access
    snapshot = frame.iterates[0]["distribution"]
    assert snapshot["bound"] == Bound.UNKNOWN and snapshot["residual_mass"] is None
    frame = _LoopFrame(task=None, entry={}, before=Guarantee(Bound.LOWER, "1/4"))
    tracer._record_iterate(frame, LoopIterate(1, dist, residual=sym("1/2")))  # pylint: disable=protected-access
    assert sym(frame.iterates[0]["distribution"]["residual_mass"]) == sym("3/4")


def test_large_closed_forms_are_cut_and_marginals_skipped():
    result = _run(PPY, "ppy", decision="iterate:iterations=6", trace_limits=TraceLimits(closed_form_chars=20))
    loop_step = next(s for s in result["steps"] if s["kind"] == "while")
    assert loop_step["after"]["truncated"] and visible_length(loop_step["after"]["closed_form"]) == 20
    assert loop_step["after"]["size"] > 20 and not loop_step["after"]["marginals"]
    assert loop_step["after"]["marginals_omitted"] == "closed form too large"
    assert any(h["kind"] == "limits" for h in result["trace"]["hints"])


def _all_snapshots(result):
    for step in result["steps"]:
        for key in ("before", "after"):
            if step.get(key):
                yield step[key]
        for iterate in (step.get("loop") or {}).get("iterates") or []:
            yield iterate["distribution"]


def test_iterates_without_marginals_are_marked_not_recorded():
    """Issue #202: a marginal that was not recorded is unknown, not 0; the trace says so."""
    result = _run(PPY, "ppy", decision="iterate:iterations=6", trace_limits=TraceLimits(closed_form_chars=25))
    iterates = next(s for s in result["steps"] if s["kind"] == "while")["loop"]["iterates"]
    recorded = [it for it in iterates if it["distribution"]["marginals"]]
    missing = [it for it in iterates if not it["distribution"]["marginals"]]
    assert recorded and missing
    for iterate in recorded:
        assert iterate["distribution"]["marginals_not_recorded"] == {}
        assert "marginals_omitted" not in iterate["distribution"]
    for iterate in missing:
        snap = iterate["distribution"]
        assert snap["marginals_omitted"] == MARGINALS_TOO_LARGE
        assert snap["marginals_not_recorded"] == {"c": MARGINALS_TOO_LARGE, "x": MARGINALS_TOO_LARGE}
        # the mass still inside the loop is known even without marginals
        assert snap["residual_mass"] is not None and iterate["inside_mass"] is not None


@pytest.mark.parametrize("limits, reason, hint", [
    (TraceLimits(snapshot_budget=0), MARGINALS_OUT_OF_TIME, True),
    (TraceLimits(coefficients=0), MARGINALS_TURNED_OFF, False),
])
def test_every_variable_without_a_marginal_has_a_reason(limits, reason, hint):
    result = _run(PPY, "ppy", trace_limits=limits)
    snapshots = list(_all_snapshots(result))
    assert snapshots
    for snap in snapshots:
        assert snap["marginals"] == {} and snap["marginals_omitted"] == reason
        assert set(snap["marginals_not_recorded"]) <= {"c", "x"}
        assert set(snap["marginals_not_recorded"].values()) <= {reason}
    assert any(snap["marginals_not_recorded"] for snap in snapshots)
    assert any(h["kind"] == "limits" for h in result["trace"]["hints"]) == hint


# a walk with a counter: the iterates are computed as nested sums (GiNaC keeps c*(...)/4 + ...), whose canonical
# form is a short polynomial
WALK_WITH_COUNTER = """x: nat;
c: nat;
x = 2;
c = 0;
while (0 < x and x < 4) {
    { x = x - 1; } [1/2] { x = x + 1; }
    c = c + 1;
}
"""


@pytest.mark.parametrize("engine", ENGINES)
def test_trace_prints_the_canonical_form_while_the_budget_lasts(engine):
    """Decided for #572 PR 7b: every distribution of the trace is printed in the canonical form of the results
    while the snapshot budget lasts, so the same distribution reads the same in the trace and in the result, and
    the marginal tables stay within the size limit."""
    result = _run(WALK_WITH_COUNTER, "ppy", engine=engine, decision="iterate:iterations=12")
    snapshots = list(_all_snapshots(result))
    assert snapshots and all(snap["form"] == "canonical" for snap in snapshots)
    last = result["steps"][-1]["after"]
    assert last["closed_form"] == result["distribution"]["closed_form"]
    assert set(last["marginals"]) == {"c", "x"} and "marginals_omitted" not in last
    assert "(as computed)" not in describe_step(result["steps"][-1])


@pytest.mark.parametrize("engine", ENGINES)
def test_trace_falls_back_to_the_form_as_computed_and_says_so(engine):
    result = _run(WALK_WITH_COUNTER, "ppy", engine=engine, decision="iterate:iterations=12",
                  trace_limits=TraceLimits(snapshot_budget=0))
    snapshots = list(_all_snapshots(result))
    assert snapshots and all(snap["form"] == "as computed" for snap in snapshots if snap["size"] > 1)
    assert describe_step(result["steps"][-1]).splitlines()[1].endswith("(as computed)")


@pytest.mark.parametrize("engine", ENGINES)
def test_a_product_whose_expansion_is_too_long_is_shown_as_computed(engine):
    """Independent variables give a product of generating functions; expanded (the canonical form) it has one
    term per joint value, far beyond the character limit, while the product fits. The trace shows the shorter form
    as computed, so that the size limit does not drop the marginals."""
    source = "x: nat; y: nat; z: nat;\nx = unif(0, 9);\ny = unif(0, 9);\nz = unif(0, 9);\n"
    result = _run(source, "ppy", engine=engine)
    last = result["steps"][-1]["after"]
    canonical = result["distribution"]["closed_form"]
    assert len(canonical) > TraceLimits().closed_form_chars
    assert last["form"] == "as computed" and last["size"] < len(canonical)
    # GiNaC keeps the product (about 200 characters); SymPy expands two of its factors as it computes
    assert last["truncated"] or set(last["marginals"]) == {"x", "y", "z"}
    assert engine != Engine.GINAC or not last["truncated"]


def test_the_character_limit_does_not_count_spaces():
    """The limit counts what is written, not the layout: a product of many factors (spaced ``a * b ** 2``) fits as
    the same product written without spaces does."""
    product = " * ".join(f"v{i} ** 2" for i in range(400))
    assert visible_length(product) == len(product.replace(" ", ""))
    assert cut_visible(product, visible_length(product)) == product
    cut = cut_visible(product, 100)
    assert visible_length(cut) == 100 and product.startswith(cut) and not cut.endswith(" ")


def test_variables_beyond_the_limit_are_marked_not_recorded():
    result = _run(PPY, "ppy", trace_limits=TraceLimits(max_variables=1))
    snapshots = [snap for snap in _all_snapshots(result) if {"c", "x"} <= set(snap["marginals"])
                 | set(snap["marginals_not_recorded"])]
    assert snapshots
    for snap in snapshots:
        assert list(snap["marginals"]) == ["c"] and "marginals_omitted" not in snap
        assert list(snap["marginals_not_recorded"]) == ["x"]
        assert "beyond the limit of 1 variable per" in snap["marginals_not_recorded"]["x"]


def test_without_record_steps_there_is_no_trace():
    session = AnalysisSession(parse_program(PPY, "ppy"), source=PPY, decisions={"0": "iterate"})
    result = session.run().to_json()
    assert result["steps"] == [] and result["trace"] is None and session.tracer is None


def test_normalisation_at_the_end_is_a_step():
    result = _run(PPY.replace("query Pr[c == 0];\n", ""), "ppy")
    last = result["steps"][-1]
    assert last["kind"] == "normalize" and last["line"] is None
    assert sym(last["after"]["mass"]) == sym(result["distribution"]["mass"])


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("source,watch,lower,upper,bound", [
    ("x: nat; x = unif(0, 1); observe(x == 1);", "Pr[x == 1]", "1", "1", Bound.EXACT),
    ("x: nat; x = unif(0, 1); observe(x == 1);", "Ex[x]", "1", "1", Bound.EXACT),
    (PPY.replace("query Pr[c == 0];\n", ""), "Pr[c == 0]", "32/49", "33/49", Bound.LOWER),
])
def test_watches_after_final_conditioning(engine, source, watch, lower, upper, bound):
    result = _run(source, "ppy", engine, watches=[watch])
    assert result["status"] == "ok", result["error"]
    observe, normalized = result["steps"][-2:]
    assert observe["kind"] == "observe" and normalized["kind"] == "normalize"
    for step in (observe, normalized):
        value = step["watches"][0]
        assert sym(value["value"]) == sym(lower)
        assert sym(value["lower"]) == sym(lower) and sym(value["upper"]) == sym(upper)
        assert value["bound"] == bound
    assert sym(normalized["after"]["error_probability"]) == sym(observe["after"]["error_probability"])
    if bound == Bound.LOWER:
        assert sym(normalized["before"]["residual_mass"]) == sym("1/64")
        assert sym(normalized["after"]["residual_mass"]) == sym("1/49")


# ---- watches and checks --------------------------------------------------------------------

def test_parse_watch():
    assert parse_watch("Pr[x == 3]").kind == "probability"
    assert parse_watch("query Ex[x + 1];").kind == "expectation"
    assert parse_watch("query Pr[x == 3];").kind == "probability"
    assert parse_watch("E[x]").kind == "expectation"
    for text in ("Pr[x", "Foo[x]", "Pr[]", "Pr[__import__('os').system('true')]", "Pr[x = = 3]"):
        with pytest.raises(ValueError):
            parse_watch(text)
    with pytest.raises(ValueError, match="not a variable"):
        parse_watch("Pr[y == 1]", ["x"])


def test_certificate_checks_never_claim_unproven_facts():
    checks = certificate_checks({"type": "check-occupation-invariant", "invariant": "I", "nonnegative": None, "finite_mass": None})
    assert [c["status"] for c in checks] == ["passed", "unknown", "unknown"]
    checks = certificate_checks({"type": "check-occupation-invariant", "invariant": "I", "nonnegative": True, "finite_mass": False})
    assert checks[2]["status"] == "unknown" and "spurious" in checks[2]["text"]
    checks = certificate_checks({"type": "check-program-equivalence", "verdict": "unknown", "difference": "d"},
                                failed="Could not determine whether invariant is valid.")
    assert checks[0]["status"] == "unknown"
    assert certificate_checks({}, failed="boom") == [{"label": "Strategy", "status": "failed", "text": "boom"}]


def test_tracer_ignores_silent_scopes():
    session = AnalysisSession(parse_program("x: nat;", "ppy"), record_steps=True)
    with session.sub_analysis("check"):
        assert not session.tracer.wants(None)
    assert isinstance(session.tracer, Tracer) and session.tracer.wants(None)


# ---- command line ------------------------------------------------------------------------------

def _program_file(tmp_path, source=PPY, name="coin.ppy"):
    path = tmp_path / name
    path.write_text(source)
    return str(path)


def test_analyze_steps_json_and_text(tmp_path):
    path = _program_file(tmp_path)
    runner = CliRunner()
    out = runner.invoke(cli, ["analyze", "--steps", "--json", "--watch", "Pr[c == 0]", "--loop", "0=iterate:iterations=4",
                              "--step-iterations", "3", path])
    assert out.exit_code == 0, out.output
    result = json.loads(out.output)
    loop = next(s for s in result["steps"] if s["kind"] == "while")["loop"]
    assert loop["iterates"][-1]["iteration"] == 4 and len(loop["iterates"]) <= 5
    assert result["trace"]["watches"] == [{"text": "Pr[c == 0]", "kind": "probability"}]
    out = runner.invoke(cli, ["analyze", "--steps", "--loop", "0=iterate:iterations=4", path])
    assert out.exit_code == 0, out.output
    assert "line 4: while (x == 1)\n" in out.output and "  line 8: [then] c = 2;" in out.output
    assert "Hint:" in out.output


def test_analyze_rejects_bad_watches(tmp_path):
    path = _program_file(tmp_path)
    out = CliRunner().invoke(cli, ["analyze", "--steps", "--watch", "Pr[y == 1]", "--loop", "0=iterate", path])
    assert out.exit_code == 2 and "not a variable" in out.output
    out = CliRunner().invoke(cli, ["analyze", "--watch", "Pr[c == 1]", "--loop", "0=iterate", path])
    assert out.exit_code == 2 and "--watch needs --steps" in out.output


def test_intermediate_results_and_stepwise_print_the_trace(tmp_path):
    path = _program_file(tmp_path)
    out = CliRunner().invoke(cli, ["--intermediate-results", "main", path, "--loop", "0=iterate:iterations=3"])
    assert out.exit_code == 0, out.output
    assert "line 2: x = 1;" in out.output and "line 4: while (x == 1)\n" in out.output
    out = CliRunner().invoke(cli, ["--stepwise", "main", path, "--loop", "0=iterate:iterations=3"], input="\n" * 20)
    assert out.exit_code == 0, out.output
    assert out.output.count("Next step [Enter]") >= 8


def test_long_closed_forms_have_latex_too():
    """The formula box bounds what is shown, so the LaTeX is not limited to 600 characters (#322)."""
    terms = " + ".join(f"({k + 1}/{k + 20}) * x^{k}*y^{k % 3}" for k in range(60))
    source = "x: nat;\ny: nat;\ny = y + 1;\n"
    result = AnalysisSession(parse_program(source, "ppy"), source=source, record_steps=True,
                             input_distribution=f"({terms}) / 60", capture_output=True).run().to_json()
    after = result["steps"][0]["after"]
    assert after["size"] > 600 and after["latex"]


def test_session_rejects_bad_watches():
    program = parse_program(PPY)
    with pytest.raises(InvalidWatchError, match="not a variable"):
        AnalysisSession(program, source=PPY, watches=["Pr[nope == 1]"])
    with pytest.raises(InvalidWatchError):
        AnalysisSession(program, source=PPY, watches=["Pr[c =="])
