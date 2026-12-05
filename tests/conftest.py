import random

import pytest

from prodigy.distribution.pgf.sympy.engine import SympyPGF
from prodigy.distribution.pgf.sympy.settings import GeneratingFunctionSettings
from tests.distribution.engines import FACTORIES


@pytest.fixture(autouse=True)
def reproducible_random(request):
    """
    Several tests draw random distributions. Seeding per test (from the test's id) makes every
    run draw the same values, independent of test order, so a failure can be reproduced.
    """
    state = random.getstate()
    random.seed(request.node.nodeid)
    yield
    random.setstate(state)


@pytest.fixture(autouse=True)
def generating_function_settings_stay_scoped():
    """
    The engine settings of an analysis (ForwardAnalysisConfig.activate) must not outlive it. A
    leaked simplification once made test_get_parameters in tests/distribution/sympy factor a random
    polynomial in up to ten variables, which does not finish; fail at the leaking test instead.
    """
    yield
    assert SympyPGF.settings() == GeneratingFunctionSettings(), \
        "generating function settings leaked out of an analysis"


@pytest.fixture(name="factory", params=FACTORIES)
def _factory(request):
    """
    The factory of an engine: a test that takes ``factory`` runs once per engine of
    ``tests/distribution/engines.py`` (#361, #515); an engine whose bindings are missing is skipped.
    """
    return request.param()
