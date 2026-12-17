"""
The parameters of ``linear-program-search`` (#589): the options of the command ``linear_program_search``, removed in
v0.7.0, as parameters of the strategy. The fixtures in ``data/lps_parameters.json`` were generated with that command
at commit 0cd88f4c (``--show-certificates --json FILE`` and the option named in each case); the strategy with the
corresponding parameter gives the same certificates and bounds.

Where the old command's result depends on the floating-point LP, it is the same only on the same platform: the LP is
solved in floating point (HiGHS) and the exact certificate is the vertex reconstructed from the tight rows that a
pivoted QR decomposition selects; at the default template size 1200 the LP of ``escape_noisy`` has several optimal or
nearly optimal vertices, and Linux and macOS reconstruct different ones. Each is a certificate that passed the exact
check (``linear_program_search`` re-verifies every final certificate independently and fails otherwise), so the bounds
are sound on both, but their exact values differ. For those cases the test compares what does not depend on the LP
solver: the template shapes and sizes, and the bounds up to a relative difference of 1e-3 (they must still enclose
each other's values within that); that each parameter reaches the search is tested separately.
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
from prodigy.analysis.loops.invariants.bounds import sandwich
from tests.examples.catalog import example_source

FIXTURES = json.loads((Path(__file__).parent / "data" / "lps_parameters.json").read_text(encoding="utf-8"))
"""The cases: the program, the old command's options, the new parameters and what the old command gave."""

SOLVER_DEPENDENT = {"noisy", "noisy-expectation", "noisy-expectation-objective"}
"""Cases at the default template size whose exact certificates depend on the floating-point LP (see above)."""

NOT_RUN = {"noisy-per-query": "six further LPs of size 1200 (two per ?Pr query) take more than the 120 s a test may "
                              "run on the CI; test_each_parameter_reaches_the_search covers the parameter"}
"""Cases kept as the record of what the old option did (test_every_parameter_has_a_fixture_that_changes_the_result)
but not run."""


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


def _close(found, expected, tolerance=Fraction(1, 1000)):
    found, expected = Fraction(found), Fraction(expected)
    return abs(found - expected) <= tolerance * max(abs(expected), Fraction(1, 10 ** 6))


@pytest.mark.parametrize("case", [pytest.param(case, id=case["id"], marks=[pytest.mark.slow] if case["slow"] else [])
                                  for case in FIXTURES["cases"] if case["id"] not in NOT_RUN])
def test_the_parameter_gives_what_the_removed_option_gave(case):
    exact = case["id"] not in SOLVER_DEPENDENT
    result = _run(_source(case), case["params"])
    (certificate,) = result["loops"][0]["certificates"]
    if exact:
        assert certificate["termination_probability_exact"] == case["termination"]
    else:
        assert all(_close(f, e) for f, e in zip(certificate["termination_probability_exact"], case["termination"],
                                               strict=True))
    for name in ("lower", "upper"):
        expected, found = case[name], certificate[name]
        if expected is None:
            assert found is None
            continue
        for key in ("rates", "periods", "tail_start", "template_size") + (("exit_mass", "total_mass") if exact else ()):
            assert found[key] == expected[key], (name, key)
        if exact:
            assert _digest(found["generating_function"]) == expected["generating_function_sha256"], name
    for query in result["queries"]:
        label = f"{'?Pr' if query['kind'] == 'probability' else '?Ex'}[{query['expr']}]"
        lower, upper = case["bounds"][label]
        assert query["upper"] is not None and Fraction(query["lower"]) <= Fraction(query["upper"]), label
        if exact:
            assert Fraction(query["lower"]) == Fraction(lower), label
            assert Fraction(query["upper"]) == Fraction(upper), label
        else:
            assert _close(query["lower"], lower) and _close(query["upper"], upper), label


@pytest.mark.parametrize("params, expected", [
    ({}, {"size": 1200, "objective": "auto", "with_upper": True, "per_query": None}),
    ({"size": "300"}, {"size": 300}),
    ({"objective": "mass"}, {"objective": "mass"}),
    ({"per-query": "always"}, {"per_query": True}),
    ({"per-query": "never"}, {"per_query": False}),
    ({"upper": "none"}, {"with_upper": False, "upper_shapes": None}),
])
def test_each_parameter_reaches_the_search(monkeypatch, params, expected):
    """The value of each parameter arrives as the corresponding argument of ``linear_program_search``, and
    ``per-query`` switches the refinement of the upper bound per query on and off."""
    calls, refinements = [], []
    search, refine = sandwich.linear_program_search, sandwich.refine_upper_per_query

    def spy_search(problem, **kwargs):
        calls.append(kwargs)
        return search(problem, **kwargs)

    def spy_refine(*args, **kwargs):
        refinements.append(args)
        return refine(*args, **kwargs)

    monkeypatch.setattr(sandwich, "linear_program_search", spy_search)
    monkeypatch.setattr(sandwich, "refine_upper_per_query", spy_refine)
    _run(example_source("escape_walk"), params)
    (arguments,) = calls
    assert {key: arguments[key] for key in expected} == expected
    if params.get("per-query") in ("always", "never"):
        assert bool(refinements) == (params["per-query"] == "always")


def test_explicit_shapes_reach_the_search(monkeypatch):
    calls = []
    search = sandwich.linear_program_search
    monkeypatch.setattr(sandwich, "linear_program_search",
                        lambda problem, **kwargs: calls.append(kwargs) or search(problem, **kwargs))
    _run(example_source("escape_walk"), {"lower": "0;1;30", "upper": "1;1;4|1/2;1;8"})
    (arguments,) = calls
    assert [(s.rates, s.tail_start) for s in arguments["lower_shapes"]] == [([Fraction(0)], [30])]
    assert [(s.rates, s.tail_start) for s in arguments["upper_shapes"]] == [([Fraction(1)], [4]),
                                                                           ([Fraction(1, 2)], [8])]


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
