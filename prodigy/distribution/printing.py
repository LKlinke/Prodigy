"""
------------------
Printing results
------------------

How a result is printed (#572, PR 7b, decided): the engine that computed it brings it into its canonical form
(``canonical``: one fraction with expanded numerator and denominator, no common factor), converts that into the
AST (``to_expression``), the shared :func:`~prodigy.language.normal_form.normal_form` fixes the order of terms
and factors and the signs, and the ``.ppy`` printer writes it. Both engines give the same text for the same
value; no computer algebra of another engine is involved, and no SymPy for GiNaC.

The canonical form is only computed here, right before printing; results that the analysis computes with go
between the engine and the AST without it. Every printed value goes through it, whatever its size (a long bound
whose parts add up to a number prints as that number, with its float); it is skipped (the normal form of the
result as computed is printed) only for numbers, for results with ``∞`` or ``min``/``max`` (which GiNaC cannot
hold), for sparse polynomials of too high a degree (the bound below, #224), and when the engine fails or runs out
of time; :attr:`Printed.canonical` says whether it was used (a number is its own canonical form). The step trace
prints with the time that is left of its budget (``seconds`` of :func:`print_distribution`) and falls back to the
form as computed when it is used up.

Which engine prints a value is the engine of the analysis: :func:`printing_engine` sets it (the analysis does so
in ``ForwardAnalysisConfig.activate``); outside, it is the default engine.
"""
from __future__ import annotations

import contextlib
from fractions import Fraction
from contextvars import ContextVar
from dataclasses import dataclass
import logging
import time
from typing import TYPE_CHECKING, Callable, Iterator, Optional, Type, Union

from prodigy.distribution import result as results
from prodigy.distribution.result import INFINITY_SPELLINGS, NotRepresentable, Result
from prodigy.language.ast import Expr, ExprClass, MathCallExpr, RealLitExpr
from prodigy.language.latex_printer import expr_to_latex
from prodigy.language.normal_form import (NotArithmetic, constant_value, max_exponent, normal_form,
                                          subexpressions)
from prodigy.language.numeric import approximate
from prodigy.language.ppy_printer import PpyPrintError, expr_to_ppy
from prodigy.distribution.measure import function_of
from prodigy.util.logger import log_setup
from prodigy.util.time_limit import TimeLimitReached, time_limit

if TYPE_CHECKING:  # pragma: no cover
    import sympy
    from prodigy.distribution.distribution import Distribution
    from prodigy.distribution.gf.generating_function import GeneratingFunction
    from prodigy.distribution.measure import Measure

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)

__all__ = ["Printed", "canonical_result", "print_result", "print_distribution", "printing_engine", "as_result",
           "ResultLike", "MAX_EXPONENT", "TIME_LIMIT", "CANONICAL_FORM", "COMPUTED_FORM"]

MAX_EXPONENT = 64
"""The canonical form is computed only for results with no natural-number exponent above this one (sparse
polynomials of high degree such as ``x ** (2 ** k)`` make the cancellation explode, #224)."""

TIME_LIMIT = 5.0
"""Seconds for the canonical form of one result (it interrupts pure-Python computer algebra only)."""

_ENGINE: ContextVar[Optional[Type["Distribution"]]] = ContextVar("printing_engine", default=None)


@contextlib.contextmanager
def printing_engine(engine: Type["Distribution"]) -> Iterator[None]:
    """Within the block, results are printed by ``engine`` (a class of distributions, e.g. ``GinacGF``)."""
    token = _ENGINE.set(engine)
    try:
        yield
    finally:
        _ENGINE.reset(token)


def _engine() -> Type["Distribution"]:
    engine = _ENGINE.get()
    if engine is None:
        # the default engine (only analysis.config chooses one; this is the default outside an analysis)
        from prodigy.distribution.gf.sympy.engine import SympyGF  # pylint: disable=import-outside-toplevel
        return SympyGF
    return engine


CANONICAL_FORM = "canonical"
"""The printed form is the engine's canonical form (a number is its own)."""
COMPUTED_FORM = "as computed"
"""The printed form is the result as computed, in the normal form only (the canonical form was skipped, failed or
had no time left)."""


@dataclass(frozen=True)
class Printed:
    """A printed result: its ``.ppy`` text (or the statement that it is not representable), its LaTeX, its
    floating-point approximation (None if it has parameters or is not a finite real number), whether the engine's
    canonical form was printed, and the seconds the printing took."""

    text: Optional[str] = None
    latex: Optional[str] = None
    approx: Optional[float] = None
    canonical: bool = False
    seconds: float = 0.0

    @property
    def form(self) -> str:
        """Which form is printed: :data:`CANONICAL_FORM` or :data:`COMPUTED_FORM`."""
        return CANONICAL_FORM if self.canonical else COMPUTED_FORM


def _skips_canonical(expr: Expr) -> Optional[str]:
    """Why the canonical form of ``expr`` is not computed, or None."""
    if constant_value(expr) is not None:
        return "a number"
    for node in subexpressions(expr):
        if isinstance(node, RealLitExpr) and node.is_infinite():
            return "infinity"
        if isinstance(node, MathCallExpr) and node.function.is_extremum:
            return "min or max"
    if max_exponent(expr) > MAX_EXPONENT:
        return "degree too high"
    return None


def _written(result: Result, canonical: bool, start: float) -> Printed:
    if isinstance(result, NotRepresentable):
        return Printed(str(result), None, None, canonical, time.perf_counter() - start)
    try:
        normal = normal_form(result)
        return Printed(expr_to_ppy(normal), expr_to_latex(normal), approximate(normal), canonical,
                       time.perf_counter() - start)
    except (NotArithmetic, ZeroDivisionError, PpyPrintError, ValueError) as error:
        return Printed(str(NotRepresentable(str(error))), None, None, canonical, time.perf_counter() - start)


def _canonical(make: Callable[[], "Distribution"], seconds: float = TIME_LIMIT) -> Optional[Result]:
    """The canonical form of the distribution ``make()`` as a result, or None if the engine fails or the time
    (``seconds``, at most :data:`TIME_LIMIT`) is up."""
    seconds = min(seconds, TIME_LIMIT)
    try:
        with time_limit(seconds):
            return make().canonical().to_expression()
    except TimeLimitReached:
        logger.info("The canonical form took more than %g s; the result is printed as computed.", seconds)
    except Exception as error:  # pylint: disable=broad-except  # the result as computed is printed then
        logger.info("No canonical form: %s", error)
    return None


def canonical_result(value: Result) -> Optional[Result]:
    """The canonical form of ``value`` by the engine of the analysis; None where it is not computed (see the
    module)."""
    if isinstance(value, NotRepresentable) or _skips_canonical(value) is not None:
        return None
    engine = _engine()
    return _canonical(lambda: engine.from_expression(value))


def print_result(value: ResultLike) -> Printed:
    """``value`` (:func:`as_result`) printed by the engine of the analysis (see the module); ``None`` (unknown)
    stays unknown."""
    start = time.perf_counter()
    result = as_result(value)
    if result is None:
        return Printed()
    if isinstance(result, NotRepresentable):
        return _written(result, False, start)
    try:
        skip = _skips_canonical(result)
    except NotArithmetic:
        skip = "not arithmetic"
    if skip is None:
        engine = _engine()
        canonical = _canonical(lambda: engine.from_expression(result))
        if canonical is not None:
            return _written(canonical, True, start)
    return _written(result, False, start)


def print_distribution(dist: Union["Measure", "GeneratingFunction"], *, seconds: float = TIME_LIMIT) -> Printed:
    """The closed form of ``dist`` printed by its engine (see the module). Its canonical form may take ``seconds``
    (at most :data:`TIME_LIMIT`); with none left (``seconds <= 0``) it is printed as computed. The step trace
    passes what is left of its budget for the distributions it prints after every step."""
    start = time.perf_counter()
    function = function_of(dist, "printing a closed form")
    computed = function.to_expression()
    if isinstance(computed, NotRepresentable):
        return _written(computed, False, start)
    try:
        skip = _skips_canonical(computed)
    except NotArithmetic:
        skip = "not arithmetic"
    if skip is None and seconds > 0:
        canonical_form = _canonical(lambda: function, seconds)
        if canonical_form is not None:
            return _written(canonical_form, True, start)
    return _written(computed, skip == "a number", start)


ResultLike = Union[None, Result, str, int, Fraction, "sympy.Basic"]
"""A value on its way into the output: a result, or a value that the analysis computed itself (an integer, a
fraction, or engine text and SymPy expressions of its own computations, e.g. a residual mass of a loop)."""


def as_result(value: ResultLike) -> Optional[Result]:
    """
    ``value`` as a result. Text and SymPy expressions of the analysis' own computations are engine text
    (:func:`~prodigy.distribution.engine_text.engine_text`), read by the engine of the analysis
    (:meth:`~prodigy.distribution.distribution.Distribution.result_of_text`); a float is not representable.
    """
    if value is None or isinstance(value, NotRepresentable):
        return value
    if isinstance(value, ExprClass):
        return value.cast()
    if isinstance(value, bool):
        raise TypeError("A Boolean is not a result.")
    if isinstance(value, int):
        return results.integer(value)
    if isinstance(value, Fraction):
        return results.rational(value.numerator, value.denominator)
    if isinstance(value, float):
        return NotRepresentable("float")
    # the analysis' own SymPy computations (loop rules, residuals) and engine text, read by the engine
    from prodigy.distribution.engine_text import engine_text  # pylint: disable=import-outside-toplevel
    text = engine_text(value).strip()
    if text in INFINITY_SPELLINGS:
        return results.infinity()
    return _engine().result_of_text(text)
