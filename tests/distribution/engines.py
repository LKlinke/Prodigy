"""
The engines of the test suite, in one place (#515): every test that runs on each engine takes its parameters from
here, so a new engine (e.g. the FLINT kernel, #417) is added to the tests by adding one entry to ``TEST_ENGINES``.

- ``ENGINES``: the engines as :class:`ForwardAnalysisConfig.Engine` members, for ``@pytest.mark.parametrize``;
- ``ENGINE_NAMES``: their names as the CLI and the GUI spell them (``"sympy"``, ``"ginac"``);
- ``FACTORIES``: functions that return an engine's factory; the fixture ``factory`` (``tests/conftest.py``) runs a test of
  the conformance suite (#361) once per engine.

An engine whose bindings are not installed is skipped: by marks on the parameters, and by
:func:`skip_unless_installed` and the factory functions in tests that pair an engine with engine-specific data.

Results are compared as expressions, never as strings: GiNaC's order of terms in ``str()`` changes between runs
(#418), and the engines spell powers differently (``**`` and ``^``).
"""
import importlib.util
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Type, Union

import pytest
import sympy
from _pytest.mark import ParameterSet

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.distribution.distribution import CommonDistributionsFactory, Distribution
from prodigy.distribution.gf.rules.equality import decide_equal
from prodigy.distribution.gf.sympy.engine import SympyGF
from prodigy.distribution.result import NotRepresentable, Result
from prodigy.language import ExprClass
from prodigy.language.normal_form import normal_form
from prodigy.language.ppy_printer import expr_to_ppy
from prodigy.distribution.values import Verdict

Engine = ForwardAnalysisConfig.Engine
Factory = Type[CommonDistributionsFactory]


def sympy_factory() -> Factory:
    """The factory of the SymPy engine (the default)."""
    return SympyGF


def ginac_factory() -> Factory:
    """The factory of the GiNaC engine; skips the test if the bindings are not installed."""
    pytest.importorskip("prodigy_ginac")
    # pylint: disable=import-outside-toplevel
    from prodigy.distribution.gf.ginac.engine import GinacGF
    return GinacGF


@dataclass(frozen=True)
class TestEngine:
    """An engine of the test suite: the analysis' name for it, its factory and the module it needs, if any."""
    __test__ = False  # not a test class, although its name starts with "Test"

    engine: "ForwardAnalysisConfig.Engine"
    factory: Callable[[], Factory]
    requires: Optional[str] = None

    @property
    def name(self) -> str:
        """The engine's name as the CLI and the GUI spell it, and the id of its test parameters."""
        return self.engine.name.lower()

    def installed(self) -> bool:
        """Whether the module the engine needs is installed."""
        return self.requires is None or importlib.util.find_spec(self.requires) is not None

    def marks(self) -> List[pytest.MarkDecorator]:
        """The marks of the engine's test parameters: skipped where its module is not installed."""
        return [] if self.installed() else [pytest.mark.skip(reason=f"{self.requires} is not installed")]


TEST_ENGINES = (
    TestEngine(Engine.SYMPY, sympy_factory),
    TestEngine(Engine.GINAC, ginac_factory, requires="prodigy_ginac"),
)
"""Every engine the tests run on. Adding an engine here adds it to every test that runs on each engine."""

ENGINES: List[ParameterSet] = [pytest.param(e.engine, id=e.name, marks=e.marks()) for e in TEST_ENGINES]
"""The engines as parameters (:class:`ForwardAnalysisConfig.Engine` members)."""

ENGINE_NAMES: List[ParameterSet] = [pytest.param(e.name, id=e.name, marks=e.marks()) for e in TEST_ENGINES]
"""The engines' names as parameters, as the CLI option ``--engine`` and the GUI's requests spell them."""

FACTORIES: List[ParameterSet] = [pytest.param(e.factory, id=e.name) for e in TEST_ENGINES]
"""The engines as parameters: each one a function that returns the factory (or skips)."""

INSTALLED_ENGINES: List["ForwardAnalysisConfig.Engine"] = [e.engine for e in TEST_ENGINES if e.installed()]
"""The engines whose bindings are installed, for a test that compares all engines at once."""

FACTORY_FUNCTIONS: List[Callable[[], Factory]] = [e.factory for e in TEST_ENGINES]
"""The functions that return the engines' factories, for a test that compares all engines at once."""


def engines_with_marks(marks: Dict["ForwardAnalysisConfig.Engine", Sequence[pytest.MarkDecorator]]) -> List[ParameterSet]:
    """``ENGINES`` with further marks on some engines, e.g. an ``xfail`` that names the issue of an engine."""
    return [pytest.param(e.engine, id=e.name, marks=[*e.marks(), *marks.get(e.engine, ())]) for e in TEST_ENGINES]


def _test_engine(engine: Union["ForwardAnalysisConfig.Engine", str]) -> TestEngine:
    """The test engine of ``engine``, given as a member or by its name (as the CLI and the GUI spell it)."""
    if isinstance(engine, str):
        engine = Engine.from_name(engine)
    return next(e for e in TEST_ENGINES if e.engine == engine)


def skip_unless_installed(engine: Union["ForwardAnalysisConfig.Engine", str]) -> None:
    """Skips the test if the bindings of ``engine`` are not installed."""
    requires = _test_engine(engine).requires
    if requires is not None:
        pytest.importorskip(requires)


def engine_factory(engine: "ForwardAnalysisConfig.Engine") -> Factory:
    """The factory of ``engine``; skips the test if the engine's bindings are not installed."""
    return _test_engine(engine).factory()


Value = Union[Distribution, Result, str, sympy.Expr]
"""What the tests compare: a distribution, a result (an expression of the language), engine text or SymPy."""


def symbolic(value: Value) -> sympy.Expr:
    """A distribution, a result, a result string of an engine or an expression as a SymPy expression with plain
    symbols."""
    if isinstance(value, NotRepresentable):
        raise AssertionError(f"the result is {value}")
    if isinstance(value, ExprClass):
        value = expr_to_ppy(value.cast()).replace("∞", "oo")
    if isinstance(value, Distribution):
        value = value._sympy_expression()  # pylint: disable=protected-access
    expression = sympy.sympify(str(value).replace("^", "**")) if isinstance(value, str) else value
    return expression.xreplace({s: sympy.Symbol(s.name) for s in expression.free_symbols})


def printed(value: Result) -> str:
    """A result as the output prints it without the engine's canonical form: its normal form in ``.ppy`` syntax
    (``5/8``, ``∞``, ``1 - p``), or the statement that it is not representable."""
    if isinstance(value, NotRepresentable):
        return str(value)
    return expr_to_ppy(normal_form(value))


def three_valued(verdict: Verdict[object]) -> Optional[bool]:
    """A verdict (#572) as True (proven), False (refuted) or None (undecided), for tables of expected answers."""
    return True if verdict.proven else False if verdict.refuted else None


def same(left: Value, right: Value) -> bool:
    """Whether the two values are provably the same expression."""
    return decide_equal(symbolic(left), symbolic(right)) is True


def in_common_words(message: str) -> str:
    """An error message without the engine's names of temporary variables (``_0`` for SymPy, ``sym_0`` for
    GiNaC); the analysis replaces them by the terms of the program (#349)."""
    return re.sub(r"\b(?:sym)?_\d+\b", "<temporary>", message)


ENGINES_THAT_INTEGRATE = engines_with_marks({
    Engine.GINAC: [pytest.mark.xfail(
        strict=True,
        reason="the GiNaC engine integrates from prodigy-ppl-ginac 0.0.11 on (#611); until then a probability or "
               "unif(0, n) that needs an integral is not implemented on it")]})
"""``ENGINES`` for a test whose result needs an integral (``Distribution.weighted`` with an operator form,
``unif(0, n)`` with infinitely many values of n): the GiNaC engine declines such integrals until the bindings
integrate, which the test expects with a strict ``xfail`` (``test_ginac_declines_integrals`` checks the message)."""
