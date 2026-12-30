"""
Conditioning a bound. An ``observe`` after the loop (:mod:`prodigy.analysis.conditioning`, #633): an upper bound stays one
only if the violation mass is proven below 1. The loop is a symmetric random walk from 1, which ends surely. Its
occupation times have infinite mass, so an invariant gives an upper bound: TIGHT leaves the loop with mass 1, LOOSE is a
superinvariant that leaves it with mass 3/2. A query block conditions one variable given the others. It keeps a bound
unless it calls a function with a loop, and its assignment must not read its own variable.
"""
import pytest

from tests.analysis.test_observe_and_calls_in_loop_body import _analyse, _check
from tests.distribution.engines import ENGINES

WALK = "while (x > 0) { { x = x - 1; } [1/2] { x = x + 1; } } "
TIGHT, LOOSE = "1 + 2*x/(1 - x)", "3/2 + 2*x/(1 - x) + x/(1 - x)**2"
OBSERVED = "x: nat; y: nat; x = 1; " + WALK + "{ y = 1; } [%s] { y = 0; } observe(y == 1); query Pr[y == 1];"
WITH_PARAMETER = "param p: real; " + OBSERVED % "p"

# y is 1, 3 or 0 with 1/10, 2/5 and 1/2, and the walk starts only for y = 0: the bound is loose for y = 0 alone
BLOCK = """x: nat; y: nat; z: nat; { y = 1; } [1/10] { { y = 3; } [4/9] { x = 1; } }
""" + WALK + "query { z = unif(1, 2); observe(z == 1); } query Pr[y == 1];"
LOOSE_FOR_ONE_VALUE = "y/10 + 2*y**3/5 + 1 + x/(1 - x) + x/(1 - x)**2"


def _with(engine, source, invariant):
    return _analyse(engine, source, {"0": _check("check-occupation-invariant", invariant)})


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("source, invariant, kind, upper", [
    (WITH_PARAMETER, LOOSE, "unknown", None),  # 3p/(3p - 1), negative for p < 1/3; the value is 1
    (WITH_PARAMETER, TIGHT, "upper", "1"),  # the bound and the violation mass add up to 1 for every p
    (OBSERVED % "9/10", LOOSE, "upper", "27/17"),  # violation mass 3/20
])
def test_an_upper_bound_needs_a_violation_mass_below_one(engine, source, invariant, kind, upper):
    result = _with(engine, source, invariant)
    assert result["status"] == "ok", result["error"]
    assert result["bounds"]["kind"] == kind and result["queries"][0]["upper"] == upper
    assert any("not proven below 1" in warning for warning in result["warnings"]) == (kind == "unknown")


@pytest.mark.parametrize("engine", ENGINES)
def test_a_violation_mass_of_at_least_one_does_not_blame_the_input(engine):
    result = _with(engine, OBSERVED % "1/4", LOOSE)
    assert result["bounds"]["kind"] == "unknown" and result["error"]["type"] == "BoundTooCoarseError"
    assert "9/8" in result["error"]["message"] and "The input has" not in result["error"]["message"]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_query_block_on_an_upper_bound(engine):
    result = _with(engine, BLOCK, LOOSE_FOR_ONE_VALUE)
    assert result["bounds"]["kind"] == "upper" and result["queries"][0]["upper"] == "1/10"


# after one iteration y = 2, with 1/2, is still in the loop: known are y = 1 and y = 3 with 1/10 and 2/5
MISSING = """{ y = 1; } [1/10] { { y = 3; } [4/9] { x = 2; y = 2; } } while (x > 0) { x = x - 1; } """
TRUNCATED = "x: nat; y: nat; z: nat; " + MISSING + "query { z = unif(1, 2); observe(z == 1); } query Pr[y == 1];"
CALLED = ("def f() -> nat { x: nat; y: nat; " + MISSING + "return y; } "
          "y: nat; query { y = f(); observe(y <= 2); } query Pr[y == 1];")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("source, kind, interval", [
    (TRUNCATED, "lower", ("1/10", "3/5")),
    (CALLED, "unknown", (None, None)),  # the state before the block is exact, the called function is not
])
def test_a_query_block_on_a_lower_bound(engine, source, kind, interval):
    result = _analyse(engine, source, {"0": {"strategy": "iterate", "params": {"iterations": 1}}})
    assert result["status"] == "ok", result["error"]
    query = result["queries"][0]
    assert result["bounds"]["kind"] == kind and (query["lower"], query["upper"]) == interval


# y grows with 1/2, y = 3 is conditioned away, and the loop ends with 1/4: linear only if the block does not read y
LOOP = """x: nat; y: nat; z: nat; x = 1; y = 1;
while (x == 1) { { skip; } [1/2] { y = y + 1; } %s { skip; } [3/4] { x = 0; } } query Pr[y == 1];"""


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("source, strategy", [
    ("y: nat; y = unif(1, 3); query { y = y + 0; observe(y <= 2); } query Pr[y == 1];", None),
    # the invariant solves the equation of the non-linear step, which gave 1/3 as exact; iterating gives 0.2828
    (LOOP % "query { y = y + 0; observe(y <= 2); }",
     _check("check-occupation-invariant", "x*(2*y + 2*y**2) + y/3 + 2*y**2/3")),
])
def test_a_query_block_that_reads_its_own_variable_is_not_implemented(engine, source, strategy):
    result = _analyse(engine, source, {"0": strategy} if strategy else {})
    assert result["status"] == "error" and "is not implemented" in str(result["error"]), result


@pytest.mark.parametrize("engine", ENGINES)
def test_a_copy_of_the_variable_draws_again_from_the_old_value(engine):
    source = """y: nat; old: nat; y = unif(0, 1); old = y; query { y = old + unif(0, 1); observe(y >= 1); }
    old = 0; query Pr[y == 1];"""
    result = _analyse(engine, source, {})  # 0 becomes 1, and 1 stays or becomes 2
    assert result["bounds"]["kind"] == "exact" and result["queries"][0]["value"] == "3/4"
