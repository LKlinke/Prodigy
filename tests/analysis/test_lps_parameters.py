"""
The parameters of ``linear-program-search`` (#589): the options of the command ``linear_program_search``, removed in
v0.7.0, as parameters of the strategy. The fixtures in ``data/lps_parameters.json`` were generated with that command
at commit 0cd88f4c (``--show-certificates --json FILE`` and the option named in each case); the strategy with the
corresponding parameter gives the same certificates and bounds.

Where the old command's result depends on the floating-point LP, its exact values are the same only on the same
platform. The LP is solved in floating point (HiGHS); ``LinearProgram.solve`` reconstructs an exact vertex from the
tight rows that a pivoted QR decomposition selects and returns the first one, over a sequence of column scalings and
margins, that passes the exact check. At the default template size 1200 the LP of ``escape_noisy`` has several
optimal or nearly optimal vertices, and Linux and macOS reconstruct different ones, so the exact certificates and
bounds differ (relatively by 1e-8 to 4e-4 on the CI). The LP objective cannot be compared exactly either: the exit
mass of the returned certificate is optimal only up to the solver's tolerances, and exactly suboptimal when a margin
was needed for the reconstruction. The template the search settles on can differ as well: the candidates are planned without the LP and are the same,
but an upper candidate near the feasibility boundary yields an exact certificate on Linux and not on macOS, which then
takes the next one. For those cases the test checks what holds on every platform (``_compare_solver_dependent``).
That each parameter reaches the search is tested separately.
"""
import hashlib
import json
import re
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
from prodigy.analysis.loops.invariants.bounds.synthesis import verify_certificate
from tests.examples.catalog import example_source

FIXTURES = json.loads((Path(__file__).parent / "data" / "lps_parameters.json").read_text(encoding="utf-8"))
"""The cases: the program, the old command's options, the new parameters and what the old command gave."""

SOLVER_DEPENDENT = {"noisy", "noisy-per-query", "noisy-expectation", "noisy-expectation-objective"}
"""Cases at the default template size whose exact certificates depend on the floating-point LP (see above)."""

RATIONAL = re.compile(r"\d+(/\d+)?")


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


def _capture(monkeypatch):
    """The results of ``linear_program_search`` during the test, with their certificates."""
    results = []
    search = sandwich.linear_program_search

    def spy(problem, **kwargs):
        results.append(search(problem, **kwargs))
        return results[-1]

    monkeypatch.setattr(sandwich, "linear_program_search", spy)
    return results


def _verify_exactly(result):
    for certificate in [result.lower, result.upper, *result.per_query.values()]:
        if certificate is None:
            continue
        init = sandwich._initial_numerator(certificate.calc, result.problem)  # pylint: disable=protected-access
        ok, message = verify_certificate(certificate.calc, init, result.problem.guard, result.problem.body,
                                         certificate.numerator, certificate.kind)
        assert ok, message


def _close(found, expected, tolerance=Fraction(1, 1000)):
    found, expected = Fraction(found), Fraction(expected)
    return abs(found - expected) <= tolerance * max(abs(expected), Fraction(1, 10 ** 6))


LONGER = {"noisy-per-query": 300}
"""Time limits above the 120 s of the other tests, in seconds. ``noisy-per-query`` re-solves the LP of size 1200 twice
per ``?Pr`` query (six times): on one Mac 38-46 s with the old command at 0cd88f4c and 35-36 s with this strategy (so
no regression), about three times as long on the CI runners."""


def _marks(case):
    marks = [pytest.mark.slow] if case["slow"] else []
    if case["id"] in LONGER:
        marks.append(pytest.mark.timeout(LONGER[case["id"]]))
    return marks


@pytest.mark.parametrize("case", [pytest.param(case, id=case["id"], marks=_marks(case)) for case in FIXTURES["cases"]])
def test_the_parameter_gives_what_the_removed_option_gave(case, monkeypatch):
    exact = case["id"] not in SOLVER_DEPENDENT
    searches = _capture(monkeypatch)
    result = _run(_source(case), case["params"])
    (search,) = searches
    _verify_exactly(search)
    (certificate,) = result["loops"][0]["certificates"]
    if exact:
        _compare_exactly(case, certificate, result["queries"])
    else:
        _compare_solver_dependent(case, certificate, result["queries"], search)


def _labelled(queries):
    for query in queries:
        yield f"{'?Pr' if query['kind'] == 'probability' else '?Ex'}[{query['expr']}]", query


def _compare_exactly(case, certificate, queries):
    assert certificate["termination_probability_exact"] == case["termination"]
    for name in ("lower", "upper"):
        expected, found = case[name], certificate[name]
        if expected is None:
            assert found is None
            continue
        for key in ("rates", "periods", "tail_start", "template_size", "exit_mass", "total_mass"):
            assert found[key] == expected[key], (name, key)
        assert _digest(found["generating_function"]) == expected["generating_function_sha256"], name
    for label, query in _labelled(queries):
        assert [Fraction(query["lower"]), Fraction(query["upper"])] == [Fraction(v) for v in case["bounds"][label]]


def _shape_key(rates, periods, tail_start):
    return [Fraction(r) for r in rates], list(periods), list(tail_start)


def _compare_solver_dependent(case, certificate, queries, search):
    """The certificates were checked exactly (``_verify_exactly``). The candidate templates are planned without the
    LP and are the same on every platform; which candidate's LP yields an exact certificate first is not (an upper
    candidate near the feasibility boundary succeeds on Linux and fails on macOS), so the chosen template must be one
    of the planned candidates. The bounds are exact rationals, ordered and overlap the old command's (both enclose
    the same true values); where the same templates were chosen, they are within a relative 1e-3 of the old
    command's (the same LPs, another optimal vertex)."""
    same_templates = True
    for name, planned in (("lower", search.plan.lower), ("upper", search.plan.upper)):
        expected, found = case[name], certificate[name]
        assert (expected is None) == (found is None), name
        if found is None:
            continue
        key = _shape_key(found["rates"], found["periods"], found["tail_start"])
        assert key in [_shape_key(s.rates, s.periods, s.tail_start) for s in planned], name
        assert found["template_size"] <= case["params"].get("size", 1200) * 1.1, name
        same_templates &= key == _shape_key(expected["rates"], expected["periods"], expected["tail_start"])
    pairs = [(certificate["termination_probability_exact"], case["termination"])]
    pairs += [([query["lower"], query["upper"]], case["bounds"][label]) for label, query in _labelled(queries)]
    for (low, high), (old_low, old_high) in pairs:
        assert RATIONAL.fullmatch(low) and RATIONAL.fullmatch(high or "")
        assert Fraction(low) <= Fraction(high)
        assert Fraction(low) <= Fraction(old_high) and Fraction(old_low) <= Fraction(high)
        if same_templates:
            assert _close(low, old_low) and _close(high, old_high)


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
