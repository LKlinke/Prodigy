"""
Conditioning an upper bound on an ``observe`` after the loop (:mod:`prodigy.analysis.conditioning`, #633): it stays a
bound only if the violation mass is proven below 1. The loop is a symmetric random walk from 1, which ends surely. Its
occupation times have infinite mass, so an invariant gives an upper bound: TIGHT leaves the loop with mass 1, LOOSE is a
superinvariant that leaves it with mass 3/2.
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
""" + WALK + "query { %s } query Pr[y == 1];"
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
@pytest.mark.parametrize("block, kind, upper", [
    ("y = y + 0; observe(y <= 1);", "unknown", None),  # 3/22 on the bound, below the value 1/6
    ("z = unif(1, 2); observe(z == 1);", "upper", "1/10"),
])
def test_a_query_block_on_an_upper_bound(engine, block, kind, upper):
    result = _with(engine, BLOCK % block, LOOSE_FOR_ONE_VALUE)
    assert result["status"] == "ok", result["error"]
    assert result["bounds"]["kind"] == kind and result["queries"][0]["upper"] == upper
