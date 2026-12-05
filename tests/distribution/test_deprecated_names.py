"""
The renames of v0.7.0 (#572, ``docs/source/design-measure.md`` §7.2): the package ``prodigy.distribution.pgf`` is
``prodigy.distribution.gf``, ``PGF`` is ``GeneratingFunction``, ``SympyPGF`` is ``SympyGF``, ``GinacPGF`` is
``GinacGF`` and ``GeneratingFunctionSettings`` is ``SympySettings``. Every old module path and every old class name
gives the same object with a ``DeprecationWarning`` until v0.8.0; the removed alias ``GeneratingFunction`` of the
SymPy engine is never forwarded, and the abstract class has no instances.

The package warning is given once per process, so those cases run in a fresh interpreter.
"""
import importlib
import subprocess
import sys

import pytest

from prodigy.distribution import GeneratingFunction
from prodigy.distribution.gf import generating_function
from prodigy.distribution.gf.generating_function import ABSTRACT_MESSAGE
from prodigy.distribution.gf.sympy import engine as sympy_engine, settings
from prodigy.distribution.gf.sympy.engine import SympyGF
from prodigy.distribution.gf.sympy.settings import SympySettings


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-W", "error::DeprecationWarning:__main__", "-c", code],
                          capture_output=True, text=True, timeout=60, check=False)


def test_the_old_package_warns():
    result = _run("import prodigy.distribution.pgf")
    assert result.returncode != 0
    assert "prodigy.distribution.pgf was renamed to prodigy.distribution.gf" in result.stderr


@pytest.mark.parametrize("old, new", [
    ("prodigy.distribution.pgf.pgf", "prodigy.distribution.gf.generating_function"),
    ("prodigy.distribution.pgf.base", "prodigy.distribution.gf.base"),
    ("prodigy.distribution.pgf.hooks", "prodigy.distribution.gf.hooks"),
    ("prodigy.distribution.pgf.filtering", "prodigy.distribution.gf.filtering"),
    ("prodigy.distribution.pgf.updating", "prodigy.distribution.gf.updating"),
    ("prodigy.distribution.pgf.sampling", "prodigy.distribution.gf.sampling"),
    ("prodigy.distribution.pgf.messages", "prodigy.distribution.gf.messages"),
    ("prodigy.distribution.pgf.coefficient_stream", "prodigy.distribution.gf.coefficient_stream"),
    ("prodigy.distribution.pgf.sympy", "prodigy.distribution.gf.sympy"),
    ("prodigy.distribution.pgf.sympy.engine", "prodigy.distribution.gf.sympy.engine"),
    ("prodigy.distribution.pgf.sympy.settings", "prodigy.distribution.gf.sympy.settings"),
    ("prodigy.distribution.pgf.rules", "prodigy.distribution.gf.rules"),
    ("prodigy.distribution.pgf.rules.obligations", "prodigy.distribution.gf.rules.obligations"),
    ("prodigy.distribution.pgf.rules.positivity.logical", "prodigy.distribution.gf.rules.positivity.logical"),
])
def test_old_modules_are_the_new_ones(old, new):
    code = ("import warnings, importlib\n"
            "with warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always', DeprecationWarning)\n"
            f"    old = importlib.import_module({old!r})\n"
            f"assert old is importlib.import_module({new!r})\n"
            "assert any('prodigy.distribution.pgf was renamed' in str(w.message) for w in caught), caught\n")
    result = _run(code)
    assert result.returncode == 0, result.stderr


def test_the_old_ginac_modules_are_the_new_ones():
    pytest.importorskip("prodigy_ginac")
    test_old_modules_are_the_new_ones("prodigy.distribution.pgf.ginac.engine", "prodigy.distribution.gf.ginac.engine")


def test_old_class_names_through_old_module_paths():
    """The deprecated names also resolve through the old module paths, as old code imports them."""
    code = ("import warnings\n"
            "warnings.simplefilter('ignore', DeprecationWarning)\n"
            "from prodigy.distribution.pgf.pgf import PGF\n"
            "from prodigy.distribution.pgf.sympy.engine import SympyPGF, GeneratingFunctionSettings\n"
            "from prodigy.distribution import GeneratingFunction\n"
            "from prodigy.distribution.gf.sympy.engine import SympyGF\n"
            "from prodigy.distribution.gf.sympy.settings import SympySettings\n"
            "assert PGF is GeneratingFunction and SympyPGF is SympyGF and GeneratingFunctionSettings is SympySettings\n")
    result = _run(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module, old, new", [
    (generating_function, "PGF", GeneratingFunction),
    (sympy_engine, "SympyPGF", SympyGF),
    (sympy_engine, "GeneratingFunctionSettings", SympySettings),
    (settings, "GeneratingFunctionSettings", SympySettings),
])
def test_old_class_names_warn_and_are_the_new_classes(module, old, new):
    with pytest.warns(DeprecationWarning, match=f"{old} was renamed to {new.__name__}.*removed in v0.8.0"):
        assert getattr(module, old) is new


@pytest.mark.parametrize("old", ["GinacPGF", "FPS", "ProdigyPGF"])
def test_old_ginac_names_warn_and_are_the_new_class(old):
    pytest.importorskip("prodigy_ginac")
    ginac_engine = importlib.import_module("prodigy.distribution.gf.ginac.engine")
    with pytest.warns(DeprecationWarning, match=f"{old} was renamed to GinacGF"):
        assert getattr(ginac_engine, old) is ginac_engine.GinacGF


def test_the_new_names_carry_no_old_names_by_accident():
    """Unknown names stay the usual error; the old names are not attributes of the modules."""
    for module in (generating_function, sympy_engine, settings):
        assert "PGF" not in vars(module) and "SympyPGF" not in vars(module)
        with pytest.raises(AttributeError, match="no attribute 'NoSuchName'"):
            getattr(module, "NoSuchName")


def test_the_removed_alias_is_never_forwarded():
    message = sympy_engine.REMOVED_ALIAS_MESSAGE
    assert message == ("GeneratingFunction, the alias of SympyPGF, was removed in v0.7.0: use SympyGF; "
                       "prodigy.distribution.GeneratingFunction is now the abstract type of signed generating "
                       "functions")
    with pytest.raises(ImportError) as error:
        from prodigy.distribution.gf.sympy.engine import GeneratingFunction as _  # pylint: disable=import-outside-toplevel,unused-import,no-name-in-module
    assert str(error.value) == message
    code = ("import warnings\n"
            "warnings.simplefilter('ignore', DeprecationWarning)\n"
            "try:\n"
            "    from prodigy.distribution.pgf.sympy.engine import GeneratingFunction\n"
            "except ImportError as error:\n"
            "    assert 'use SympyGF' in str(error), error\n"
            "else:\n"
            "    raise AssertionError('forwarded')\n")
    result = _run(code)
    assert result.returncode == 0, result.stderr


def test_the_abstract_class_has_no_instances():
    with pytest.raises(TypeError) as error:
        GeneratingFunction("x/2", "x")
    assert str(error.value) == ABSTRACT_MESSAGE and "SympyGF" in str(error.value)
    # the backends construct as before
    assert isinstance(SympyGF("x/2", "x"), GeneratingFunction)
    assert isinstance(SympyGF.from_expr("x/2", "x"), GeneratingFunction)
