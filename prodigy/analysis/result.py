"""
------------------------------
Analysis results (JSON format)
------------------------------

:meth:`AnalysisSession.run <prodigy.analysis.session.AnalysisSession.run>` runs an analysis and turns
everything it recorded into an :class:`AnalysisResult`. :meth:`AnalysisResult.to_json`
is the exchange format between Prodigy and its front ends (``prodigy analyze --json``,
the web GUI, a language server). Its top-level keys::

    schema, prodigy_version, status, error, syntax,
    program      variables, parameters, constants, functions, loops, queries
    input        distribution, engine, normalize, decisions
    distribution closed_form, latex, variables, parameters, finite_support, mass,
                 error_probability, expectations, marginals
    bounds       kind, residual_mass, explanation, upper (closed_form, origin) or null
    distributions variable, depends_on_state, values (probability, infer, function, arguments,
                 closed, closed_form, latex, normalizing_constant, mean, finite_support, table)
    queries      kind, expr, value, lower, upper, bound, line, data, error
    loops        id, line, cond, strategy, params, kind, residual_mass, certificates, ...
    steps        index, line, column, kind, instruction, before, after, bound, time, loop, watches, ...
    trace        limits, watches, hints
    warnings, log, timing
    equivalence  only in the result of a comparison of two programs (the GUI's equivalence view):
                 verdict, reason, relation, constraints, witness, check, input, other

Comparing two programs
----------------------
The result of comparing two programs (``POST /api/equivalence``,
:func:`prodigy.web.compare.run_equivalence`) is the result of the first program with the extra key
``equivalence``; ``equivalence.other`` is the result of the second program, in this format as well.
``verdict`` is ``equivalent`` only if equality was proven with both programs analysed exactly,
``not_equivalent`` only with a ``witness`` (an output state whose probabilities provably differ), and
``unknown`` otherwise, with the ``reason``; see :mod:`prodigy.analysis.equivalence.verdict`. Consumers
that do not know the key read the result of the first program as before.

Exact values are expressions of the language, written in ``.ppy`` (``1 - exp(-3)``, ``p * x ** 2 / (2 - x)``,
``∞``) by :func:`~prodigy.distribution.printing.print_result`: the engine's canonical form (one fraction, expanded
numerator and denominator, no common factor), in a normal form of the order of terms and of the signs, so that both
engines print the same text. A value the language cannot write is ``not representable in the language: <construct>``
(a complex number, ``polylog``, a float, …). Every exact value that is a number also comes as ``..._float``, an
approximation. Expressions taken from the program (query expressions, loop guards, the instructions of ``steps``)
are written in ``.ppy`` as well, e.g. ``x == 1 and y ** 2 < 3``; ``syntax`` is always ``ppy`` (kept for
compatibility; the ``.pgcl`` syntax was removed in v0.6.0). ``distribution.latex`` is the LaTeX of the closed form.

Sound intervals
---------------
Each query carries ``lower`` and ``upper``. What they mean depends on the strategies that
were used for the loops (``bounds.kind``):

* ``exact``: lower = upper = value.
* ``lower``: the computed distribution μ_N lies coefficient-wise below the exact output
  distribution μ, and at most the residual mass r is unaccounted for (mass still inside a
  loop after the last iteration, summed over all loops). For an event φ,
  μ_N(φ) ≤ μ(φ) ≤ μ_N(φ) + r. With conditioning, Prodigy divides by D = 1 − (known
  violation mass); the residual is rescaled by 1/D at the same moment, and
  μ_N(φ)/D ≤ μ(φ)/(1 − err) ≤ (μ_N(φ) + r)/D still holds, whatever the unaccounted mass
  does later (terminate in φ, outside φ, violate an observation, or diverge). No
  termination assumption is involved. Expectations of monotone, non-negative expressions
  get the lower bound only (the upper bound is ∞ while r > 0).

  Where a loop strategy proved an upper bound U on the exact output (the sandwich of occupation sub- and
  superinvariants), U is carried through the rest of the program (:mod:`prodigy.analysis.upper_track`), and each upper
  end is min(U, μ_N + r, 1). ``upper_source`` (rows of marginal tables and joint grids, queries) says which end it is:
  ``certificate`` (from U, strictly below μ_N + r) or ``residual`` (μ_N + r, capped at 1). ``bounds.upper`` holds U at
  the end of the program (``closed_form``, ``origin``), or is ``null``.
* ``upper``: the computed distribution lies coefficient-wise above μ (``upper_bound_by_superinvariant``); with
  conditioning the violation mass is over-approximated as well, so values are upper bounds as long as it is proven
  below 1 (:mod:`prodigy.analysis.conditioning`). Otherwise the kind becomes ``unknown`` and a warning says why, or, if
  the bound of the violation mass is at least 1, the analysis ends with the error ``BoundTooCoarseError``.
* ``unknown``: no guaranteed direction (e.g. lower and upper approximations were mixed,
  or a side condition could not be checked); values are reported without interval.

A result whose ``status`` is not ``ok`` (``error``, ``needs_decision``, and ``timeout`` or
``cancelled`` from front ends) never carries a guarantee: its ``bounds.kind`` is ``unknown``
(results made up by a front end may omit ``bounds``) and its residual mass is ``null``.
Queries answered before the failure keep their own intervals, which were computed from the
distribution at that point.

Queries that cannot be computed
-------------------------------
A query does not change the distribution, so a query that cannot be computed (``NotImplementedError``,
e.g. a condition on variables with infinite support that the engine cannot filter on, or a marginal
that is not a finite measure) fails only itself: it keeps its place in ``queries`` with ``error``
``{"type", "message"}``, ``value``, ``lower`` and ``upper`` ``null``, ``bound`` ``unknown`` and the
message in ``note``, and ``warnings`` names it. ``status``, the distribution and the other queries
are not affected. ``error`` is ``null`` for every query that was computed; results from before this
field have no ``error``.

Values of type dist
-------------------
``distributions`` lists the ``dist`` variables at the end of the program (nested inference, see
:mod:`prodigy.analysis.nested_inference`), apart from the joint generating function of the program
state in ``distribution``, which does not contain them. A variable has one entry in ``values`` per
value it can have; ``probability`` is the probability of that value (1 if it does not depend on
the state) and carries the guarantee of ``bounds``. ``closed_form`` is the normalised generating
function of the value, in the name of the variable; it is always exact (``infer`` is only computed
from an exact analysis), as are ``normalizing_constant`` (Z), ``mean`` (``Ex[d]``, maybe ``oo``) and
the coefficients in ``table`` (the format of a marginal). A value whose arguments have infinite
support (``closed`` false) has no closed form. Older results have no ``distributions``; it is
empty for programs without ``dist``.

Undefined values
----------------
A distribution, mass or error probability that contains ``nan``, ``zoo`` (complex infinity) or ``oo``
is not a result: such a run ends with ``status`` ``error`` and ``error.type`` ``NonFiniteResult``. A
query value that contains them gets ``bound`` ``unknown`` without interval and a warning, but does not
fail the analysis (#316). The value ∞ of an expectation or variance query is no such value
(``Ex[x]`` may diverge): it is reported with the guarantee of the result, e.g. ``Ex[x] ≤ ∞`` under an
upper bound.

Failed invariant checks
-----------------------
If a proposed invariant is not certified, ``status`` is ``error`` and ``error.verdict`` (also in
``error.details`` and in the loop's certificates) says why:

* ``refuted``: the invariant is provably wrong (a counterexample, or occupation_time_step(I) − I is a nonzero rational
  function after exact cancellation).
* ``unknown``: the check could neither prove nor refute it (e.g. non-rational expressions, an
  engine whose equality is incomplete, or no parameter values found); the invariant may be correct.
"""
from __future__ import annotations

import logging
import re
import time
import traceback
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from prodigy.analysis.exceptions import ForwardAnalysisError, VerificationError
from prodigy.analysis.loops.api import Bound, DecisionRequired
from prodigy.analysis.values import (ExactFloat, Interval, QueryResult, _safe, bounds_explanation,
                                     describe_distribution, error_type, exact_and_float, is_non_finite)
from prodigy.distribution.measure import function_of
from prodigy.distribution.printing import ResultLike, print_distribution
from prodigy.distribution.result import Result
from prodigy.util.logger import log_setup

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.analysis.config import ForwardAnalysisConfig
    from prodigy.analysis.session import AnalysisSession
    from prodigy.distribution.measure import Measure

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


SCHEMA = "prodigy/analysis-result@1"

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def prodigy_version() -> str:
    """The version of prodigy-ppl, taken from the Git tag ``v<version>`` when it was built or installed.

    It comes from the package metadata, or, when the sources run without being installed, from
    ``prodigy/_version.py``, which every build writes (see ``[tool.hatch.build.hooks.vcs]``).
    """
    # pylint: disable=import-outside-toplevel
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("prodigy-ppl")
    except PackageNotFoundError:
        pass
    try:
        from prodigy._version import __version__  # type: ignore[import-not-found,unused-ignore]
        return str(__version__)
    except ImportError:
        return "unknown"


# ---------------------------------------------------------------------------------------
# Exact values
# ---------------------------------------------------------------------------------------


def _value(value: ExactFloat) -> ResultLike:
    """The result of ``value``, or its printed text if it was made from text."""
    return value.result if value.result is not None else value.exact


def non_finite_parts(result: "AnalysisResult", dist: "Measure") -> List[str]:
    """The parts of an otherwise finished ``result`` that are undefined (see :func:`is_non_finite`);
    the affected queries lose their interval."""
    parts = []
    if is_non_finite(_safe(function_of(dist, "a closed form").to_expression)):
        parts.append("the distribution")
    if result.distribution is not None and is_non_finite(_safe(dist.mass)):
        parts.append("its mass")
    if is_non_finite(result.error_mass):
        parts.append("the error probability")
    for query in result.queries:
        interval = query.interval
        if (is_non_finite(_value(query.value), infinity=query.kind in ("expectation", "variance"))
                or is_non_finite(_value(interval.lower))
                or is_non_finite(_value(interval.upper), infinity=True)):
            query.interval = Interval(upper_source=interval.upper_source, bound=Bound.UNKNOWN,
                                      note="Undefined value (nan or ∞): no guarantee.")
            where = f" (line {query.position.line})" if query.position.line is not None else ""
            parts.append(f"the query {query.expr}{where}")
    return parts


# ---------------------------------------------------------------------------------------
# Coefficient tables
# ---------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------
# Distribution summary
# ---------------------------------------------------------------------------------------


def failure_bounds(status: str) -> Dict[str, Any]:
    """``bounds`` of a result that did not finish (``status`` other than ``ok``): no guarantee.

    The bound state of the session at the moment of a failure describes a distribution that was
    never computed (e.g. the loop whose invariant was refuted has not been booked), so it must
    not be reported."""
    return {
        "kind": Bound.UNKNOWN,
        "residual_mass": None,
        "residual_mass_float": None,
        "explanation": f"No guarantee: the analysis did not finish (status '{status}').",
        "upper": None,
    }


# ---------------------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------------------

# A record: one field per reported value, read by the front ends and the JSON result.
@dataclass
class AnalysisResult:  # pylint: disable=too-many-instance-attributes
    status: str = "ok"
    """``ok``, ``needs_decision``, ``error``; front ends add ``timeout`` and ``cancelled``."""
    error: Optional[Dict[str, Any]] = None
    program: Optional[Dict[str, Any]] = None
    input: Dict[str, Any] = field(default_factory=dict)
    distribution: Optional[Dict[str, Any]] = None
    error_probability: Optional[str] = None
    error_probability_float: Optional[float] = None
    error_mass: Optional[Result] = field(default=None, repr=False)
    """The violation mass as a result (for :func:`non_finite_parts`; not part of the JSON)."""
    bounds: Dict[str, Any] = field(default_factory=dict)
    distributions: List[Dict[str, Any]] = field(default_factory=list)
    """The values of the ``dist`` variables (see "Values of type dist")."""
    queries: List[QueryResult] = field(default_factory=list)
    loops: List[Dict[str, Any]] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    trace: Optional[Dict[str, Any]] = None
    """Limits, watches and diagnosis hints of the step trace (see :mod:`prodigy.analysis.trace`)."""
    warnings: List[str] = field(default_factory=list)
    log: str = ""
    timing: Dict[str, float] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        distribution = dict(self.distribution) if self.distribution is not None else None
        if distribution is not None:
            distribution["error_probability"] = self.error_probability
            distribution["error_probability_float"] = self.error_probability_float
        # A result that did not finish never carries a guarantee, whoever set ``bounds``.
        bounds = self.bounds if self.status == "ok" else failure_bounds(self.status)
        return {
            "schema": SCHEMA,
            "prodigy_version": prodigy_version(),
            "status": self.status,
            "error": self.error,
            # kept in the schema for compatibility: programs and the expressions from them are .ppy
            "syntax": "ppy",
            "program": self.program,
            "input": self.input,
            "distribution": distribution,
            "bounds": bounds,
            "distributions": self.distributions,
            "queries": [q.to_json() for q in self.queries],
            "loops": self.loops,
            "steps": self.steps,
            "trace": self.trace,
            "warnings": self.warnings,
            "log": self.log,
            "timing": self.timing,
        }


def engine_name(config: ForwardAnalysisConfig) -> str:
    return config.engine.name.lower()


def language_warnings(session: Any) -> List[str]:
    """The language warnings of the program (monus, implicit cast; see :mod:`prodigy.language.language_warnings`) as
    ``"line L, column C: message"``; the entries of ``warnings`` are strings, so the position is part of the text."""
    if session.program is None or session.source is None or session.silent:
        return []
    # pylint: disable=import-outside-toplevel
    from prodigy.language.diagnostics import language_warning_diagnostics
    found = language_warning_diagnostics(session.program, session.source)
    return [f"line {d['line']}, column {d['column']}: {d['message']}" for d in found]


# ---------------------------------------------------------------------------------------
# Assembling the result of a session (prodigy.analysis.session.build_result runs the analysis)
# ---------------------------------------------------------------------------------------

def _input_text(distribution: Union[None, str, "Measure"]) -> Optional[str]:
    """The input distribution as the user gave it (text) or printed (a distribution)."""
    if distribution is None or isinstance(distribution, str):
        return distribution
    return print_distribution(distribution).text


def result_input(session: "AnalysisSession") -> Dict[str, Any]:
    """The ``input`` section: the input distribution, the engine, normalisation and the decisions."""
    config = session.config
    return {
        "distribution": _input_text(session.input_distribution),
        "engine": engine_name(config),
        "normalize": config.normalize,
        "decisions": {str(k): v.to_json() for k, v in session.provider.decisions.items()},
    }


def describe_output(result: AnalysisResult, session: "AnalysisSession", final: "Measure",
                    error_prob: "Measure") -> None:
    """The ``bounds``, ``distribution``, ``distributions`` and violation mass of a finished analysis; runs inside
    the session's analysis context (its errors are the analysis' errors)."""
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.nested_inference import dist_values_json  # the nested inference is above this layer
    residual, residual_float = exact_and_float(session.residual)
    track = session.upper
    result.bounds = {
        "kind": session.bound_kind,
        "residual_mass": residual,
        "residual_mass_float": residual_float,
        "explanation": bounds_explanation(session.bound_kind, residual, track is not None),
        "upper": None if track is None else {"closed_form": print_distribution(track.distribution).text,
                                             "origin": track.origin},
    }
    summary_start = time.perf_counter()
    stream = session.progress_callback if session.stream_coefficients else None
    printed = print_distribution(final)
    # the seconds of printing the closed form (canonical form, normal form, printers), e.g. for the golden runs
    result.timing["printing"] = round(printed.seconds, 6)
    result.distribution = describe_distribution(final, limit=session.coefficient_limit, guarantee=session.guarantee,
                                                stream=stream, printed=printed)
    if session.dist_values:
        result.distributions = dist_values_json(session.dist_values, session.coefficient_limit)
    result.timing["summary"] = round(time.perf_counter() - summary_start, 6)
    result.error_mass = _safe(error_prob.mass)
    result.error_probability, result.error_probability_float = exact_and_float(result.error_mass)


def record_failure(result: AnalysisResult, exc: Exception) -> None:
    """The ``status`` and ``error`` of an analysis that ended with ``exc``: a missing decision, a failed
    verification or analysis (with its verdict, if it has one), or any other error (with its traceback)."""
    if isinstance(exc, DecisionRequired):
        result.status = "needs_decision"
        result.error = {"type": "decision", **exc.to_json()}
    elif isinstance(exc, (VerificationError, ForwardAnalysisError)):
        result.status = "error"
        details = getattr(exc, "details", None)
        result.error = {"type": type(exc).__name__, "message": str(exc), "details": details}
        verdict = details.get("verdict") if isinstance(details, dict) else None
        if verdict in ("refuted", "unknown"):
            result.error["verdict"] = verdict
    else:
        result.status = "error"
        result.error = {"type": error_type(exc), "message": str(exc) or type(exc).__name__,
                        "traceback": traceback.format_exc()}


def finish_result(result: AnalysisResult, session: "AnalysisSession", final: Optional["Measure"]) -> None:
    """What the session recorded (queries, loops, steps, trace, warnings, log), and the check that no value of
    the result is undefined (nan or ∞)."""
    result.queries = list(session.queries)
    undefined_queries: List[str] = []
    if result.status == "ok" and final is not None:
        parts = non_finite_parts(result, final)
        # an undefined query value loses its interval but does not fail the analysis (#316): the distribution and
        # the other queries are not affected
        undefined_queries = [part for part in parts if part.startswith("the query")]
        if len(undefined_queries) < len(parts):
            result.status = "error"
            result.error = {
                "type": "NonFiniteResult",
                "message": f"Undefined value (nan or ∞) in {', '.join(parts)}; the result has no guarantee.",
                "details": {"parts": parts},
            }
    if result.status != "ok":
        result.bounds = failure_bounds(result.status)
    result.loops = [record.to_json() for record in session.loop_records.values()]
    result.loops.sort(key=lambda r: (r["id"] is None, r["id"] if r["id"] is not None else 0))
    result.steps = session.steps
    result.trace = session.tracer.to_json() if session.tracer is not None else None
    result.warnings = language_warnings(session) + list(session.warnings) + [
        f"Undefined value (nan or ∞) in {part}; it has no guarantee. The distribution and the other queries "
        "are not affected." for part in undefined_queries]
    result.log = ANSI.sub("", session.log.getvalue())
