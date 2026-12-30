"""
What the body of a loop does besides moving mass, for the rules on the occupation-time step: an ``observe`` adds
violation mass, on which the output is conditioned, and a call may run a loop that is only approximated. Both can be
in the body or in a function it calls. The classes are a retry loop ``while (x == 1) { x = 1 [1/2] x = 0 [1/4]
observe(false) [1/4] }``, whose output is certain once it is conditioned, and symmetric random walks, whose occupation
invariants have infinite mass.
"""
import pytest

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.session import AnalysisSession
from prodigy.language import parse_program
from tests.distribution.engines import ENGINES, skip_unless_installed

RETRY = "{ {x} = 1; } [1/2] { { {x} = 0; } [1/2] { observe(false); } }"
DIRECT = "x: nat; c: nat; x = 1; while (x == 1) { " + RETRY.replace("{x}", "x") + " c = 1; } query Pr[c == 1];"
CALLED = ("def f() -> nat { r: nat; " + RETRY.replace("{x}", "r") + " return r; } "
          "x: nat; c: nat; x = 1; while (x == 1) { x = f(); c = 1; } query Pr[c == 1];")
NESTED = CALLED.replace("x: nat; c: nat;", "def g() -> nat { s: nat; s = f(); return s; } x: nat; c: nat;").replace(
    "x = f(); c", "x = g(); c")
RETRY_TIMES = "x + c*x + c/2"

# y = 1 is left with 1/2 or violates the observation; then a symmetric walk from 1, which terminates
LATE_WALK = """x: nat; y: nat; x = 1; y = 1;
while (x > 0) {
    if (y == 1) { { y = 0; } [1/2] { observe(false); } } else { { x = x - 1; } [1/2] { x = x + 1; } }
}
query Pr[x == 0];"""
# the walk violates the observation where it would reach 0, so its occupation times bound the violation mass
VIOLATING_WALK = """x: nat; { x = 0; } [1/2] { x = 1; }
while (x > 0) {
    if (x == 1) { { observe(false); } [1/2] { x = 2; } } else { { x = x - 1; } [1/2] { x = x + 1; } }
}
query Pr[x == 0];"""

APPROXIMATED_CALL = """def f() -> nat { y: nat; y = 1; while (y == 1) { { y = 0; } [1/2] { skip; } } return y; }
x: nat; c: nat; x = 0;
while (x < 4) { c = f(); x = x + 1; }
query Pr[x == 4];"""


def _analyse(engine, source, decisions):
    skip_unless_installed(engine)
    session = AnalysisSession(parse_program(source), source=source, config=ForwardAnalysisConfig(engine=engine),
                              decisions=decisions, capture_output=True)
    return session.run().to_json()


def _check(strategy, candidate):
    parameter = "invariant" if strategy == "check-occupation-invariant" else "subinvariant"
    return {"strategy": strategy, "params": {parameter: candidate}}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("source, invariant, kind, upper", [
    (DIRECT, RETRY_TIMES, "exact", "1"),
    (CALLED, RETRY_TIMES, "exact", "1"),
    (NESTED, RETRY_TIMES, "exact", "1"),
    (LATE_WALK, "x*y + 1/2 + x/(1 - x)", "upper", "1"),  # infinite mass; 1/2 without the violation mass
    (VIOLATING_WALK, "1/2 + x/(1 - x) + x/(1 - x)**2", "unknown", None),  # V(I) = 1 bounds nothing
])
def test_an_occupation_invariant_accounts_for_the_violation_mass_of_the_body(engine, source, invariant, kind, upper):
    result = _analyse(engine, source, {"0": _check("check-occupation-invariant", invariant)})
    assert result["status"] == "ok", result["error"]
    assert result["bounds"]["kind"] == kind and result["queries"][0]["upper"] == upper


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("source", [DIRECT, CALLED])
def test_the_enumeration_accounts_for_the_violation_mass_of_the_body(engine, source):
    result = _analyse(engine, source, {"0": "rational-function-enumeration"})
    assert result["status"] == "ok", result["error"]
    assert result["bounds"]["kind"] == "exact" and result["queries"][0]["value"] == "1"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("source", [CALLED, NESTED])
def test_a_finite_subinvariant_refuses_an_observe_in_a_called_function(engine, source):
    result = _analyse(engine, source, {"0": _check("check-finite-occupation-subinvariant", RETRY_TIMES)})
    assert result["status"] == "error" and "observe in the function f" in result["error"]["message"]


@pytest.mark.parametrize("engine", ENGINES)
def test_an_approximated_call_in_the_body(engine):
    """The loop in f stops after one iteration, so each call loses half of the mass; the loop terminates surely. A
    subinvariant of the approximated step is one of the exact step, but its gap says nothing about the lost mass. The
    exact occupation times fail for the approximated step, which does not refute them."""
    truncated = {"strategy": "iterate", "params": {"iterations": 1}}
    lower = _check("check-finite-occupation-subinvariant", "1 + x/2 + x**2/4 + x**3/8 + x**4/16")
    result = _analyse(engine, APPROXIMATED_CALL, {"0": truncated, "1": lower})
    query = result["queries"][0]
    assert (result["bounds"]["kind"], query["lower"], query["upper"]) == ("lower", "1/16", "1")
    for strategy in ("check-finite-occupation-subinvariant", "check-occupation-invariant"):
        times = _check(strategy, "1 + x + x**2 + x**3 + x**4")
        error = _analyse(engine, APPROXIMATED_CALL, {"0": truncated, "1": times})["error"]
        assert error["verdict"] == "unknown", error
