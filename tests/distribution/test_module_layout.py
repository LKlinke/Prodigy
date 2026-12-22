"""
The layout of ``prodigy.distribution`` (#511, ``docs/source/architecture.md``): the ``Distribution`` interface and
its values import no generating-function logic, the proof rules import no engine and no layer of
``GeneratingFunction``, every engine implements every hook, and the old module paths and names are gone (removed in
v0.7.0 without forwarding).
"""
import importlib
import inspect

import pytest

from prodigy.distribution.gf.hooks import PGFHooks
from prodigy.distribution.gf.generating_function import ABSTRACT_MESSAGE, GeneratingFunction
from tests.distribution.engines import FACTORIES
from tests.test_layering import _imports, _within

INTERFACE = ("prodigy.distribution.distribution", "prodigy.distribution.values", "prodigy.distribution.errors",
             "prodigy.distribution.terms", "prodigy.distribution.engine_text")
LAYERS = ("prodigy.distribution.gf.base", "prodigy.distribution.gf.filtering", "prodigy.distribution.gf.updating",
          "prodigy.distribution.gf.generating_function")
ENGINE_PACKAGES = ("prodigy.distribution.gf.sympy", "prodigy.distribution.gf.ginac")

# old path -> new module (#511, #552, #572); the old paths fail since v0.7.0
MOVED = {f"prodigy.distribution.{name}": f"prodigy.distribution.gf.rules.{name}" for name in (
    "algebraic_comparison", "coefficient_signs", "convergence", "dominant_pole", "equality", "exact_division",
    "exponential_series", "finite_measure", "independent_comparison", "linear_guards", "multisection",
    "negative_values", "product_form", "rational_series", "roots_of_unity", "series_transforms")}
# the order became the obligation leq (#552, rule PR 2)
MOVED["prodigy.distribution.ordering"] = "prodigy.distribution.gf.rules.obligations"
MOVED.update({"prodigy.distribution.coefficient_stream": "prodigy.distribution.gf.coefficient_stream",
              "prodigy.distribution.fast_generating_function": "prodigy.distribution.gf.ginac.engine"})


def _violations(sources, forbidden, runtime=False):
    return [f"{imp.path}:{imp.line} imports {imp.target}" for imp in _imports()
            if (imp.runtime or not runtime) and _within(imp.source, sources) and _within(imp.target, forbidden)]


def test_the_interface_imports_no_generating_function_logic():
    # the factories of the interface return generating functions, so it may name the type
    assert not _violations(INTERFACE, ("prodigy.distribution.gf",), runtime=True)


def test_the_rules_import_no_engine_and_no_layer():
    assert not _violations(("prodigy.distribution.gf.rules",), LAYERS + ENGINE_PACKAGES)


def test_no_engine_imports_another_engine():
    for engine in ENGINE_PACKAGES:
        others = tuple(package for package in ENGINE_PACKAGES if package != engine)
        assert not _violations((engine,), others)


def test_the_layers_import_no_engine():
    assert not _violations(LAYERS + ("prodigy.distribution.gf.hooks",), ENGINE_PACKAGES)


@pytest.mark.parametrize("engine", FACTORIES)
def test_every_engine_implements_every_hook(engine):
    factory = engine()
    assert issubclass(factory, GeneratingFunction)
    assert not inspect.isabstract(factory), sorted(factory.__abstractmethods__)
    # the engine is its own factory (#511)
    assert factory.factory() is factory
    assert isinstance(factory.parse("x", "x"), PGFHooks)


# the distributions of the language, built from the shared table (gf/sampling.py, #511 P4b)
SAMPLING_FACTORIES = ("geometric", "uniform", "bernoulli", "poisson", "log", "binomial", "negative_binomial")


@pytest.mark.parametrize("engine", FACTORIES)
def test_engines_take_iid_and_the_factories_from_the_shared_logic(engine):
    factory = engine()
    for name in SAMPLING_FACTORIES + ("assign_iid_sum",):
        assert name not in vars(factory), f"{factory.__name__} defines {name} itself"
        assert getattr(factory, name).__qualname__.startswith(("GeneratingFunction.", "PGFUpdating.")), name


@pytest.mark.parametrize("old, new", sorted(MOVED.items()))
def test_an_old_path_is_gone(old, new):
    if new.startswith("prodigy.distribution.gf.ginac"):
        pytest.importorskip("prodigy_ginac")
    importlib.import_module(new)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(old)


@pytest.mark.parametrize("module, old", [
    ("prodigy.distribution.gf.ginac.engine", "GinacPGF"), ("prodigy.distribution.gf.ginac.engine", "FPS"),
    ("prodigy.distribution.gf.ginac.engine", "ProdigyPGF"), ("prodigy.distribution.gf.sympy.engine", "SympyPGF"),
    ("prodigy.distribution.gf.sympy.engine", "GeneratingFunctionSettings"),
    ("prodigy.distribution.gf.sympy.settings", "GeneratingFunctionSettings"),
    ("prodigy.distribution.gf.generating_function", "PGF"),
])
def test_an_old_class_name_is_gone(module, old):
    if "ginac" in module:
        pytest.importorskip("prodigy_ginac")
    with pytest.raises(AttributeError):
        getattr(importlib.import_module(module), old)


@pytest.mark.parametrize("engine", FACTORIES)
def test_an_old_method_name_is_gone(engine):
    """The names of ``docs/source/design-measure.md`` §5 replaced these without forwarding (#572, PR 11a)."""
    old = {"get_variables", "get_parameters", "get_symbols", "get_fresh_variable", "set_variables", "set_parameters",
           "filter", "filter_state", "update", "update_iid", "checked_marginal", "finite_support", "hadamard_product",
           "approximate", "approximate_unilaterally", "has_non_finite_value", "evaluate", "evaluate_condition",
           "normalize", "from_expr", "query_marginal", "without_computed_terms", "native_coefficients",
           "constant"}
    assert not old & set(dir(engine()))
    with pytest.raises(ImportError):
        from prodigy.distribution import MarginalType as _  # pylint: disable=import-outside-toplevel,unused-import,no-name-in-module


@pytest.mark.parametrize("package", ["prodigy.distribution.pgf", "prodigy.distribution.pgf.sympy.engine",
                                     "prodigy.pgcl", "prodigy.pgcl.ast"])
def test_an_old_package_is_gone(package):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(package)


def test_the_removed_alias_fails():
    """The alias ``GeneratingFunction`` of ``SympyGF`` and its module are gone (#572, design-measure.md §7.2);
    ``prodigy.distribution.GeneratingFunction`` is the abstract type and has no instances."""
    from prodigy.distribution.gf.sympy.engine import SympyGF  # pylint: disable=import-outside-toplevel
    with pytest.raises(ImportError):
        from prodigy.distribution.gf.sympy.engine import GeneratingFunction as _  # pylint: disable=import-outside-toplevel,unused-import,no-name-in-module
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("prodigy.distribution.generating_function")
    with pytest.raises(TypeError) as error:
        GeneratingFunction("x/2", "x")
    assert str(error.value) == ABSTRACT_MESSAGE and "SympyGF" in str(error.value)
    assert isinstance(SympyGF("x/2", "x"), GeneratingFunction)
    assert isinstance(SympyGF.parse("x/2", "x"), GeneratingFunction)
