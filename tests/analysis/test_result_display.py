"""The display forms in the result (marginal rows, tail mass, bounds) are bounded in effort and exact."""
import math

import pytest
import sympy

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.values import sym
from prodigy.analysis.session import AnalysisSession
from prodigy.language import parse_program
from tests.distribution.engines import ENGINES


@pytest.mark.timeout(60)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p", [sympy.Rational(1, 2), sympy.Rational(1, 3)], ids=["half", "third"])
def test_tail_mass_of_a_logarithmic_distribution_is_computed_quickly(engine, p):
    # #252, found by the fuzzing (#183): simplify's logcombine did not finish on the tail mass
    source = f"z: nat;\nz = logdist({p});\nprint;\n"
    session = AnalysisSession(parse_program(source, "ppy"), source=source, config=ForwardAnalysisConfig(engine=engine), capture_output=True)
    result = session.run().to_json()
    assert result["status"] == "ok"
    marginal = result["distribution"]["marginals"]["z"]
    norm = -math.log(1 - float(p))
    exact = sum(float(p) ** k / (k * norm) for k in range(30, 400))  # the rows show the values 0, ..., 29
    assert marginal["tail_mass_float"] == pytest.approx(exact, rel=1e-6)
    assert sym(marginal["rows"][1]["prob"]).equals(-p / sympy.log(1 - p))


@pytest.mark.parametrize("engine", ENGINES)
def test_marginal_lists_the_mass_it_shows(engine):
    # #288: the mass line of the Result tab names the mass shown and the mass beyond it
    source = "y: nat;\ny = geometric(1/3);\n"
    session = AnalysisSession(parse_program(source, "ppy"), source=source, config=ForwardAnalysisConfig(engine=engine), capture_output=True)
    marginal = session.run().to_json()["distribution"]["marginals"]["y"]
    assert marginal["truncated"]
    shown = sum(sym(row["prob"]) for row in marginal["rows"])
    assert sympy.simplify(sym(marginal["shown_mass"]) - shown) == 0
    assert sympy.simplify(sym(marginal["shown_mass"]) + sym(marginal["tail_mass"]) - 1) == 0
    assert marginal["shown_mass_float"] + marginal["tail_mass_float"] == pytest.approx(1)
