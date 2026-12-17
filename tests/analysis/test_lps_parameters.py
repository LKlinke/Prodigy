"""
The parameters of ``linear-program-search`` (#589): the options of the command ``linear_program_search``, removed in
v0.7.0, as parameters of the strategy. The fixtures in ``data/lps_parameters.json`` were generated with that command
at commit 0cd88f4c (``--show-certificates --json FILE`` and the option named in each case); the strategy with the
corresponding parameter gives the same certificates and bounds.
"""
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pytest

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loops.api import LoopDecision
from prodigy.analysis.loops.invariants.bounds.parameters import parse_template_shapes
from prodigy.analysis.loops.registry import get_loop_strategy
from prodigy.analysis.session import AnalysisSession
from prodigy.language import parse_program
from tests.examples.catalog import example_source

FIXTURES = json.loads((Path(__file__).parent / "data" / "lps_parameters.json").read_text(encoding="utf-8"))
"""The cases: the program, the old command's options, the new parameters and what the old command gave."""


def _run(source, params, engine=ForwardAnalysisConfig.Engine.GINAC):
    session = AnalysisSession(parse_program(source), source=source, config=ForwardAnalysisConfig(engine=engine),
                              decisions={"0": {"strategy": "lps", "params": params}}, capture_output=True)
    result = session.run().to_json()
    assert result["status"] == "ok", result.get("error")
    return result


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _source(case):
    return example_source(case["program"]) + case["added"]


@pytest.mark.parametrize("case", [pytest.param(case, id=case["id"], marks=[pytest.mark.slow] if case["slow"] else [])
                                  for case in FIXTURES["cases"]])
def test_the_parameter_gives_what_the_removed_option_gave(case):
    result = _run(_source(case), case["params"])
    (certificate,) = result["loops"][0]["certificates"]
    assert certificate["termination_probability_exact"] == case["termination"]
    for name in ("lower", "upper"):
        expected, found = case[name], certificate[name]
        if expected is None:
            assert found is None
            continue
        for key in ("rates", "periods", "tail_start", "template_size", "exit_mass", "total_mass"):
            assert found[key] == expected[key], (name, key)
        assert _digest(found["generating_function"]) == expected["generating_function_sha256"], name
    for query in result["queries"]:
        label = f"{'?Pr' if query['kind'] == 'probability' else '?Ex'}[{query['expr']}]"
        lower, upper = case["bounds"][label]
        assert Fraction(query["lower"]) == Fraction(lower), label
        assert query["upper"] is not None and Fraction(query["upper"]) == Fraction(upper), label


def test_every_parameter_has_a_fixture_that_changes_the_result():
    """Each parameter is tested with a value that gives another result than the default on the same program."""
    defaults = {(case["program"], case["added"]): case for case in FIXTURES["cases"] if not case["params"]}
    covered = set()
    for case in FIXTURES["cases"]:
        default = defaults.get((case["program"], case["added"]))
        if case["params"] and default is not None and (case["termination"], case["bounds"]) != \
                (default["termination"], default["bounds"]):
            covered.update(case["params"])
    assert covered == {spec.name for spec in get_loop_strategy("linear-program-search").params}


def test_the_parameters_are_in_the_registry():
    strategy = get_loop_strategy("lps")
    specs = {spec.name: spec for spec in strategy.params}
    assert list(specs) == ["size", "lower", "upper", "objective", "per-query"]
    assert all(spec.optional for spec in specs.values())
    assert specs["upper"].parse(" none ") == "none"
    assert specs["per-query"].choices == ("auto", "always", "never")
    assert specs["objective"].choices == ("auto", "mass")
    assert [p["name"] for p in strategy.to_json()["params"]] == list(specs)


def test_the_command_line_form_keeps_commas_inside_a_value():
    decision = LoopDecision.parse_spec("lps:lower=0,7/8;1,2;24,48|0;1;30, size = 300,per-query=always")
    assert decision == LoopDecision("lps", {"lower": "0,7/8;1,2;24,48|0;1;30", "size": "300",
                                            "per-query": "always"})
    assert LoopDecision.parse_spec(decision.spec()) == decision
    # a comparison in an expression is no separator
    assert LoopDecision.parse_spec("cfos:subinvariant=max(x,y==1)").params == {"subinvariant": "max(x,y==1)"}


def test_template_shapes():
    first, second = parse_template_shapes("0, 7/8 ; 1,2; 24,48 | 1;1;4")
    assert (first.rates, first.periods, first.tail_start, first.reach_box) == \
        ([Fraction(0), Fraction(7, 8)], [1, 2], [24, 48], [24, 51])
    assert (second.rates, second.periods, second.tail_start, second.reach_box) == ([Fraction(1)], [1], [4], [6])
    assert parse_template_shapes(".5;2;3")[0].rates == [Fraction(1, 2)]


@pytest.mark.parametrize("text", ["0;1", "0;1;2;3", "0,1;1;2", "x;1;2", "__import__('os');1;2", "1e3;1;2", "-1;1;2",
                                  "3/2;1;2", "0;0;2", "0;1;-2", "0;1.5;2", "", "0;1;2|"])
def test_inadmissible_template_shapes(text):
    with pytest.raises(ValueError):
        parse_template_shapes(text)


@pytest.mark.parametrize("params, message", [
    ({"lower": "0,1;1,1;3,3"}, "one rate, period and tail start per variable"),
    ({"upper": "0;1;x"}, "not a non-negative number"),
    ({"objective": "moments"}, "must be one of auto, mass"),
    ({"per-query": "yes"}, "must be one of auto, always, never"),
    ({"size": "0"}, "at least 1"),
])
def test_invalid_values_are_reported(params, message):
    source = example_source("escape_walk")
    session = AnalysisSession(parse_program(source), source=source, config=ForwardAnalysisConfig(),
                              decisions={"0": {"strategy": "lps", "params": params}}, capture_output=True)
    result = session.run().to_json()
    assert result["status"] != "ok"
    assert message in json.dumps(result["error"])
