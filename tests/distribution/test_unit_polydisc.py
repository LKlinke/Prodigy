"""
Criterion (A) of the series identity (#276): convergence of a generating function on the open unit polydisc, in
``prodigy.distribution.gf.rules.unit_polydisc``. How the occupation-time strategies use it is tested in
``tests/analysis/test_occupation_series_identity.py``.
"""
import pytest

from prodigy.distribution.gf.rules.unit_polydisc import converges_on_unit_polydisc

# a fixed point of the closed forms of the reset walk in tests/analysis/test_occupation_series_identity.py; its series has
# radius 1/2
SPURIOUS = "(5/3)/(1-2*x) + (10/3)/(1-x/2) + t"


@pytest.mark.parametrize("expression, expected", [
    ("(x + 1/2)/(1 - c/2)", True),
    ("(1 + x)/(1 - x)", True),
    ("1/((1 - x)*(1 - c))", True),
    ("1/(1 - 2*x)", False),
    ("1/(1 - (x + c)/2)", True),
    ("1/(1 - x*c - x)", False),
    (SPURIOUS, False),
    ("1/(1 - p*x)", None),
    ("(1 - sqrt(1 - c^2))/c", None),
])
def test_converges_on_unit_polydisc(expression, expected):
    assert converges_on_unit_polydisc(expression, ["x", "c", "t"]) is expected
