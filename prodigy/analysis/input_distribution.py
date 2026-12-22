"""
Validation of input distributions given in closed form (#296).

An input distribution is a generating function typed in by a person: the CLI argument of
``prodigy analyze`` (and ``main``, ``synthesize``), the field of the
GUI's Setup, the ``input_distribution`` of an :class:`~prodigy.analysis.session.AnalysisSession`,
or a generating function of the Python API, which :func:`proven_input` turns into the measure that
:func:`~prodigy.analysis.session.compute_discrete_distribution` takes.
The analysis treats it as a (sub-)probability distribution: residual masses and lower bounds
assume non-negative coefficients, and masses are read off the closed form at 1. So an input is
accepted only when Prodigy *proves* that it is

* a power series at 0 in the program variables,
* with non-negative coefficients,
* and finite mass (the sum of all coefficients).

An input for which one of these is refuted, or cannot be proven, is refused with
:class:`InputDistributionError`, naming the input and the reason. Refusing is preferred over
running the analysis with every guarantee downgraded to ``unknown``: a result without any
guarantee is of little use, and the message tells how to state the input so that it can be
checked.

The proofs are in :mod:`prodigy.distribution.gf.rules.finite_measure`
(:func:`~prodigy.distribution.gf.rules.finite_measure.check_input_expression`); the distribution package uses them as
well, for the convergence of marginals and the arguments of ``sample_pgf`` and ``iid``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Union

import sympy

from prodigy.analysis.exceptions import ForwardAnalysisError
from prodigy.distribution.measure import GFMeasure, MassKnowledge, Measure, ParameterTypeError
from prodigy.language.engine_text import to_engine_text
from prodigy.language.expression_allowlist import MATH_FUNCTIONS, InadmissibleExpression, admissible_expression
from prodigy.language.ppy_parser import parse_ppy_expr
from prodigy.language.substitute import substitute_constants_expr
from prodigy.language.util.ref import Mut

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.analysis.config import ForwardAnalysisConfig
    from prodigy.distribution import GeneratingFunction
    from prodigy.analysis.instructionhandler.program_info import ProgramInfo
    from prodigy.language import Program


class InputDistributionError(ForwardAnalysisError):
    """The input distribution is refused: it is not proven to be a power series at 0 with
    non-negative coefficients and finite mass. ``details["proof"]`` says whether this was refuted
    (``refuted``) or could not be proven (``not_proven``). It is not called ``verdict``, which the
    result views explain as the verdict on a loop invariant."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.details = details or {}


REQUIREMENT = ("Prodigy accepts an input distribution only when it can prove that it is a power series at 0 "
               "in the program variables with non-negative coefficients and finite mass.")


def input_distribution_from_text(config: ForwardAnalysisConfig, text: str, program: Program) -> Measure:
    """The distribution of the closed form ``text`` for ``program``, after checking that ``text``
    is a generating function that is safe to give to the engines (SymPy evaluates Python code)
    and that it is a distribution (:func:`proven_input`). The program's constants are
    substituted, as in the program (#593)."""
    names = [str(v) for v in program.variables] + [str(p) for p in program.parameters] \
        + [str(c) for c in program.constants]
    try:
        spelled = admissible_expression(text, names=names, functions=MATH_FUNCTIONS)
    except InadmissibleExpression as exc:
        raise InputDistributionError(f"The input distribution is refused: {exc}",
                                     details={"type": "input_distribution", "proof": "refuted",
                                              "input": text}) from exc
    if program.constants:
        expression = Mut.alloc(parse_ppy_expr(spelled.replace("^", "**")))
        substitute_constants_expr(program, expression)
        spelled = to_engine_text(expression.val)
    return proven_input(config.factory.parse(spelled, *program.variables.keys()), program)


def proven_input(function: GeneratingFunction, program: Union[Program, ProgramInfo]) -> Measure:
    """``function`` as the input of ``program``: a measure of finite mass
    (:meth:`~prodigy.distribution.measure.GFMeasure.from_input`), which remembers the types of the program's parameters.
    Raises :class:`InputDistributionError` unless ``function`` is proven to be a power series at 0 in its variables (the
    program's and its own) with non-negative coefficients and finite mass. Every symbol that is not a variable is a
    parameter; ``program`` gives their types."""
    variables = sorted({str(v) for v in program.variables} | {str(v) for v in function.variables})
    parameter_types = {str(p): t for p, t in program.parameters.items()}
    text = _plain_text(function)
    measure = GFMeasure.from_input(function, text, variables, parameter_types)
    if isinstance(measure, GFMeasure):
        return measure
    reason = measure.reason
    if measure.refuted:
        message = f"The input distribution {text} is not a distribution: {reason}."
    else:
        message = f"The input distribution {text} is refused: {reason}. {REQUIREMENT}"
    raise InputDistributionError(message, details={"type": "input_distribution", "input": text,
                                                   "proof": "refuted" if measure.refuted else "not_proven",
                                                   "reason": reason})


def require_input_measure(dist: Measure, program: Union[Program, ProgramInfo]) -> Measure:
    """``dist`` as the input of ``program``, without a new proof: :class:`InputDistributionError` if it is not known to
    be a measure of finite mass, or if it was proven for other types of the program's parameters (or with one of its
    variables as a parameter)."""
    if not isinstance(dist, Measure):
        raise TypeError(f"The input of a program is a measure, not {type(dist).__name__}: prove it with proven_input.")
    if dist.unproven_reason is not None:
        raise InputDistributionError(f"The input distribution {dist} is refused: it is not proven to be a measure "
                                     f"({dist.unproven_reason}).",
                                     details={"type": "input_distribution", "input": str(dist), "proof": "not_proven",
                                              "reason": dist.unproven_reason})
    if dist.mass_knowledge is not MassKnowledge.FINITE:
        reason = "its mass is not known to be finite"
        raise InputDistributionError(f"The input distribution {dist} is refused: {reason}. {REQUIREMENT}",
                                     details={"type": "input_distribution", "input": str(dist), "proof": "not_proven",
                                              "reason": reason})
    try:
        dist.with_variables(*{*dist.variables, *map(str, program.variables)})  # none of them is a parameter of dist
        return dist.with_parameter_types({str(p): t for p, t in program.parameters.items()})
    except ParameterTypeError as exc:
        raise InputDistributionError(f"The input distribution {dist} is refused: {exc}",
                                     details={"type": "input_distribution", "input": str(dist), "proof": "not_proven",
                                              "reason": str(exc)}) from exc


def _plain_text(function: GeneratingFunction) -> str:
    """The closed form of ``function`` as plain text (the SymPy engine prints LaTeX under ``use_latex``)."""
    expression = getattr(function, "_function", None)
    return str(expression) if isinstance(expression, sympy.Basic) else str(function)
