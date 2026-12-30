"""
A fixed point of the occupation-time step with a proven negative coefficient is refuted, with the coefficient and its
state as the witness (#572): the occupation times of a loop that starts on a measure are non-negative. A sign that is
not decided leaves the result without a guarantee, and a solution for the parameters, or a template of the
enumeration, whose sign is refuted is passed over for the next one.

The class: the symmetric random walk on the naturals from ``k`` has the occupation times ``1`` at 0 and ``2 min(i, k)``
at ``i >= 1``. ``HARMONIC`` (``1/2`` at 0 and ``i`` at ``i``) solves the homogeneous equation, so ``I + c * HARMONIC`` is a
fixed point for every ``c``, and it has negative coefficients for every ``c < 0``.
"""
from fractions import Fraction
from types import SimpleNamespace

import pytest
from prodigy.language import parse_program

from prodigy.analysis.certificate_checks import certificate_checks
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loop_strategies import Bound
from prodigy.analysis.loops.invariants.exact import invariant_synthesis
from prodigy.analysis.session import AnalysisSession
from prodigy.distribution.gf.sympy.engine import SympyGF
from tests.distribution.engines import ENGINES, skip_unless_installed

HARMONIC = "(n/(1-n)^2 + 1/2)"


def walk(start):
    return f"n: nat;\nn = {start};\nwhile (n > 0) {{\n  {{ n = n - 1; }} [1/2] {{ n = n + 1; }}\n}}\nquery Pr[n == 0];\n"


def occupation_times(start):
    """The occupation invariant of ``walk(start)``: sum_i min(i, k) n^i = n (1 + … + n^(k-1)) / (1 - n)."""
    return f"1 + 2*n*({' + '.join(f'n^{i}' for i in range(start))})/(1-n)"


def analyse(source, decisions, engine):
    skip_unless_installed(engine)
    session = AnalysisSession(parse_program(source), source=source, config=ForwardAnalysisConfig(engine=engine),
                              decisions=decisions, capture_output=True)
    return session.run().to_json()


def check(invariant):
    return {"strategy": "check-occupation-invariant", "params": {"invariant": invariant}}


@pytest.mark.parametrize("factor", ["1/2", "1", "4"])
@pytest.mark.parametrize("start", [1, 3])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_fixed_point_with_a_negative_coefficient_is_refuted(engine, start, factor):
    result = analyse(walk(start), {"0": check(f"{occupation_times(start)} - {factor}*{HARMONIC}")}, engine)
    error = result["error"]
    assert result["status"] == "error" and error["type"] == "InvariantRefutedError"
    assert error["verdict"] == error["details"]["verdict"] == "refuted"
    # the witness is a state with a negative coefficient of I
    state, coefficient = error["details"]["at"]["n"], Fraction(error["details"]["coefficient"])
    c = Fraction(factor)
    assert coefficient == (1 - c / 2 if state == 0 else 2 * min(state, start) - c * state) and coefficient < 0
    assert f"negative coefficient {coefficient} at n = {state}" in error["message"]
    # the loop's record explains it as well
    [explained] = certificate_checks(result["loops"][0]["certificates"][0], result["loops"][0]["failed"])
    assert explained["status"] == "failed" and str(coefficient) in explained["text"]


@pytest.mark.parametrize("factor, kind", [("0", Bound.UPPER), ("1", Bound.UPPER), ("a", Bound.UNKNOWN),
                                          ("(0 - 1/20)", Bound.UNKNOWN)])
@pytest.mark.parametrize("engine", ENGINES)
def test_other_signs_keep_their_guarantee(engine, factor, kind):
    """A non-negative fixed point is an upper bound. The sign is undecided with a parameter of unknown sign, or if the
    first negative coefficient (here at 41) lies beyond the coefficients that are searched: then there is no
    guarantee, but no refutation either."""
    result = analyse(walk(1), {"0": check(f"{occupation_times(1)} + {factor}*{HARMONIC}")}, engine)
    assert result["status"] == "ok" and result["bounds"]["kind"] == kind


@pytest.mark.parametrize("engine", ENGINES)
def test_refuted_solutions_do_not_refute_a_candidate_with_parameters(engine):
    """The only solution found has a negative coefficient; the search for solutions is incomplete, so the candidate
    is not proven rather than refuted."""
    result = analyse(walk(1), {"0": check(f"a + 2*n/(1-n) - 4*{HARMONIC}")}, engine)
    assert result["status"] == "error" and result["error"]["verdict"] == "unknown"
    assert result["error"]["details"]["coefficient"] == "-1" and result["error"]["details"]["at"] == {"n": 0}


@pytest.mark.parametrize("order", [("1", "-4"), ("-4", "1")])
def test_a_solution_with_a_refuted_sign_is_passed_over(monkeypatch, order):
    """``I + (a - 1)*HARMONIC + (a - 1)*(a + 4)`` is a fixed point for ``a = 1`` and ``a = -4``, and non-negative only
    for 1."""
    monkeypatch.setattr(SympyGF, "_parameter_solutions", lambda self, parameters: [{"a": value} for value in order])
    result = analyse(walk(1), {"0": check(f"{occupation_times(1)} + (a-1)*{HARMONIC} + (a-1)*(a+4)")},
                     ForwardAnalysisConfig.Engine.SYMPY)
    assert result["status"] == "ok" and result["bounds"]["kind"] == Bound.UPPER
    # the solution that was used comes first
    assert result["loops"][0]["certificates"][0]["solutions"] == [{"a": "1"}, {"a": "-4"}]


@pytest.mark.parametrize("engine", ENGINES)
def test_an_inner_loop_on_a_signed_candidate_does_not_refute_its_invariant(engine):
    """The outer candidate has a negative coefficient, so the inner loop starts on a function that is no measure, and
    its fixed point (correct for that start) is negative as well. Neither is refuted: the inner loop gives no guarantee
    on such a start, so the step of the outer candidate, which differs from it, is not proven to be the exact one."""
    source = ("x: nat;\ny: nat;\nx = 1;\nwhile (x == 1) {\n  while (y == 1) { { y = 0; } [1/2] { skip; } }\n  x = 0;\n}\n"
              "query Pr[x == 0];\n")
    result = analyse(source, {"0": check("1 + x - 2*x*y"), "1": check("0 - x - 4*x*y")}, engine)
    details = result["error"]["details"]
    assert details["verdict"] == "unknown" and "difference" in details and "coefficient" not in details


@pytest.mark.parametrize("engine", ENGINES)
def test_an_inner_fixed_point_with_a_negative_coefficient_is_refuted(engine):
    """The outer candidate is proven to be a measure, so the inner loop starts on one, and its fixed point with a
    negative coefficient is refuted. The outer candidate is not proven then."""
    source = ("x: nat;\nn: nat;\nx = 1;\nwhile (x == 1) {\n  n = 1;\n"
              "  while (n > 0) { { n = n - 1; } [1/2] { n = n + 1; } }\n  x = 0;\n}\nquery Pr[x == 0];\n")
    result = analyse(source, {"0": check("1 + x"), "1": check(f"x*({occupation_times(1)} - 4*{HARMONIC})")}, engine)
    details = result["error"]["details"]
    assert details["verdict"] == "unknown" and "negative coefficient -1 at " in details["reason"]


@pytest.mark.parametrize("engine", ENGINES)
def test_the_enumeration_goes_on_after_a_refuted_sign(engine, monkeypatch):
    """The configured positivity rule decides nothing; the first template has only a fixed point with a negative
    coefficient, which the rules of the premise refute, and the search goes on to the second."""
    templates = [f"a + 2*n/(1-n) - 4*{HARMONIC}", "a + 2*n/(1-n)"]

    def strategy(_strategy, variables, factory, **_heuristics):
        return SimpleNamespace(
            name="two templates",
            template_heuristics=SimpleNamespace(generate=lambda: (factory.parse(t, *variables) for t in templates)),
            positivity_heuristics=SimpleNamespace(is_positive=lambda _: None))

    monkeypatch.setattr(invariant_synthesis.SynthesisStrategies, "make", strategy)
    result = analyse(walk(1), {"0": "rational-function-enumeration"}, engine)
    assert result["status"] == "ok" and result["bounds"]["kind"] == Bound.UPPER
    [candidate] = result["loops"][0]["certificates"][0]["candidates"]
    assert candidate["nonnegative"] is True


def test_the_enumeration_decides_each_function_once(monkeypatch):
    """Larger templates give the same undecided fixed point again: it is checked once, and it is reported once."""
    templates = [f"a + 2*n/(1-n) - 1/20*{HARMONIC}", f"2*n/(1-n) + (a + b*n)/(1-n) - 1/20*{HARMONIC}"]

    def strategy(_strategy, variables, factory, **_heuristics):
        return SimpleNamespace(
            name="two templates",
            template_heuristics=SimpleNamespace(generate=lambda: (factory.parse(t, *variables) for t in templates)),
            positivity_heuristics=SimpleNamespace(is_positive=lambda _: None))

    asked = []
    original = invariant_synthesis.bounds_of_fixed_point
    monkeypatch.setattr(invariant_synthesis.SynthesisStrategies, "make", strategy)
    monkeypatch.setattr(invariant_synthesis, "bounds_of_fixed_point",
                        lambda *arguments: asked.append(arguments) or original(*arguments))
    result = analyse(walk(1), {"0": "rational-function-enumeration"}, ForwardAnalysisConfig.Engine.SYMPY)
    details = result["error"]["details"]
    assert details["templates_tried"] == 2 and details["unproven_fixed_points"] == 1 and len(asked) == 1
