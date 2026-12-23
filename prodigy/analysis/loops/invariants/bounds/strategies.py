"""
The strategies with bounds that need no termination proof (:mod:`prodigy.analysis.loops.invariants.bounds`):
``check-finite-occupation-subinvariant`` (a lower bound from a finite occupation subinvariant the user gives, the
generator ``UserInput``) and ``linear-program-search`` (lower and upper bounds; its generator ``LinearProgramSearch``
comes with rule PR 3b of #552).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional

import sympy

from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.context import ProgramState
from prodigy.analysis.loops.api import (Bound, Candidate, CandidateKind, Delivers, Guarantee, LoopOutcome, LoopStrategy,
                                        LoopTask, ParamSpec, QueryInfo, StrategyTexts, only)
from prodigy.analysis.loops.invariants.exact.invariant_verification import UserInput
from prodigy.analysis.loops.registry import register_loop_strategy
from prodigy.distribution import GeneratingFunction, known_convergent_series
from prodigy.analysis.loops.rules.common import RuleOutcome, missing_mass
from prodigy.analysis.loops.invariants.bounds.parameters import SHAPE_SYNTAX, TemplateShape, parse_template_shapes
from prodigy.distribution.measure import GFMeasure, Measure, function_of
from prodigy.distribution.printing import print_result
from prodigy.language import RealLitExpr

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.analysis.loops.invariants.bounds.synthesis import Certificate


def _exact(value: object) -> Optional[sympy.Expr]:
    """A mass of the linear program's certificates (a fraction, a float or ``inf``) as SymPy; ``None`` for ``inf`` and
    for ``None``. The certificates compute in the product form (egcalc) until the linear program becomes a candidate
    generator on the product-form backend (rule PR 3b of #552)."""
    if value is None or value == float("inf"):
        return None
    if isinstance(value, Fraction):
        return sympy.Rational(value.numerator, value.denominator)
    if isinstance(value, (int, float)):
        return sympy.nsimplify(value)
    raise TypeError(f"not a mass of a certificate: {value!r}")


@dataclass
class _Induced:
    """What ``lower_bound_by_finite_subinvariant`` gives the presentation: the subinvariant and the rule's
    result."""
    subinvariant: GeneratingFunction
    result: RuleOutcome


def _finite_subinvariant(task: LoopTask, candidates: Iterable[Candidate[GeneratingFunction]], _: None, __: None
                         ) -> _Induced:
    """The rule ``lower_bound_by_finite_subinvariant`` for the subinvariant of the generator (raises if it is not
    proven)."""
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.loops.invariants.bounds.subinvariant import check_finite_occupation_subinvariant
    subinvariant = only(candidates).value
    # the body runs on the candidate, which is not proven to be a finite measure yet (#393)
    with known_convergent_series(False):
        result = check_finite_occupation_subinvariant(task.frame, task.instruction, task.state, subinvariant)
    return _Induced(subinvariant, result)


def _subinvariant_outcome(task: LoopTask, induced: _Induced) -> LoopOutcome:
    # The output lies coefficient-wise above the lower bound; the mass it misses is at most
    # |occupation_time_step(nu)| - |nu|, and at most the mass that entered the loop minus the mass of the lower bound
    # (the guarantee of the rule).
    result = induced.result
    data, how = result.values, [verdict.reason for verdict in result.verdicts.values()]
    certificate = {
        "type": "check-finite-occupation-subinvariant",
        "subinvariant": str(induced.subinvariant),
        "mass": str(data.get("mass")),
        "nonnegative": how[0],
        "subinvariance": how[1],
        "missing_mass": print_result(result.guarantee.residual).text,
    }
    return LoopOutcome(ProgramState(data["exit_part"], task.error_prob), result.guarantee, certificate=certificate)


NO_UPPER = "none"
"""The value of the parameter ``upper`` of ``linear-program-search`` that searches no upper bound."""

_PER_QUERY: Dict[str, Optional[bool]] = {"auto": None, "always": True, "never": False}
"""The values of the parameter ``per-query`` of ``linear-program-search``: when the upper certificate is optimised
again for every ?Pr query (``auto``: only if its exit mass is infinite)."""


def _shapes(task: LoopTask, name: str, variables: List[str]) -> Optional[List[TemplateShape]]:
    """The template shapes of the parameter ``name`` (``lower`` or ``upper``), ``None`` if missing (the search
    chooses them); each lists one rate, period and tail start per variable of the problem (raises ``ValueError``
    otherwise)."""
    text = task.param(name)
    if text is None:
        return None
    shapes = parse_template_shapes(text)
    for shape in shapes:
        if len(shape.rates) != len(variables):
            raise ValueError(f"parameter {name!r} of strategy linear-program-search: the template shape "
                             f"{shape.describe()} needs one rate, period and tail start per variable "
                             f"({', '.join(variables)})")
    return shapes


def _exit_part(task: LoopTask, certificate: Certificate, variables: List[str]) -> Measure:
    """The exit part of a certificate as a measure. Its non-negativity and its finite mass are proven by the exact
    checker on the certificate's own representation, not by the rules on closed forms."""
    function = task.config.factory.parse(certificate.calc.to_expr(certificate.exit_numerator), *variables)
    return GFMeasure.from_checked_certificate(
        function, f"exact check of the certificate: {certificate.extra.get('check')}")


def _linear_program_search(task: LoopTask, _: Iterable[Candidate[GeneratingFunction]], __: None, ___: None
                           ) -> LoopOutcome:
    """Lower and upper bounds from the linear program on eventually geometric templates, both checked exactly
    (until rule PR 3b of #552 the whole strategy; then its generator ``LinearProgramSearch``)."""
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.loops.invariants.bounds.egcalc import directed_decimal
    from prodigy.analysis.loops.invariants.bounds.problem import problem_from_loop, queries_after
    from prodigy.analysis.loops.invariants.bounds.sandwich import linear_program_search
    variables = [str(v) for v in task.prog_info.program.variables.keys()]
    start = function_of(task.distribution, "the linear program search")
    problem = problem_from_loop(task.instruction, variables, str(start))
    problem.queries = queries_after(task.prog_info.program, task.instruction)
    upper_text = task.param("upper")
    result = linear_program_search(
        problem, lower_shapes=_shapes(task, "lower", problem.variables),
        upper_shapes=None if upper_text == NO_UPPER else _shapes(task, "upper", problem.variables),
        size=task.param("size"), objective=task.param("objective"), with_upper=upper_text != NO_UPPER,
        per_query=_PER_QUERY[task.param("per-query")])
    if result.lower is None:
        raise VerificationError("No finite occupation subinvariant found for the lower bound.")
    lower = _exit_part(task, result.lower, variables)
    mass_low, mass_high = (_exact(m) for m in result.mass_bounds)
    residual: Any  # the difference of the certificates' masses, or a result
    if mass_low is not None and mass_high is not None:
        residual = mass_high - mass_low
    else:
        missing = missing_mass(task.distribution, lower)
        residual = missing if missing is not None else RealLitExpr.infinity()
    low, high = result.mass_bounds
    certificate: Dict[str, Any] = {
        "type": "linear-program-search",
        # rounded outwards, so the interval stays sound; the exact values follow
        "termination_probability": [directed_decimal(low, False), directed_decimal(high, True)],
        "termination_probability_exact": [str(mass_low), str(mass_high) if mass_high is not None else None],
    }
    for name, cert in (("lower", result.lower), ("upper", result.upper)):
        summary = None
        if cert is not None:
            summary = cert.to_json()
            summary.pop("numerator", None)  # the generating function says the same
            summary["exit_mass_rounded"] = directed_decimal(cert.verified_exit_mass(), name == "upper")
            summary["check"] = cert.extra.get("check")
        certificate[name] = summary
    query_bounds = {bound.query.key: (_exact(bound.lower), _exact(bound.upper))
                    for bound in result.bounds}
    # the values on the lower bound itself, computed from the certificate (no epilogue: `lower` is its exit part)
    query_values = {}
    if not problem.epilogue:
        query_values = {bound.query.key: _exact(bound.value)
                        for bound in result.bounds if bound.value is not None}
    # upper_bound_by_superinvariant: the output lies coefficient-wise below [not guard]·I. The certificate checked
    # I >= 0, so this is a power series with non-negative coefficients; it is kept (LoopOutcome.upper) if its mass is
    # finite.
    upper = None
    if result.upper is not None and result.upper.verified_exit_mass() != float("inf"):
        upper = _exit_part(task, result.upper, variables)
        certificate["upper"]["per_state"] = True
    elif result.upper is not None:
        certificate["upper"]["per_state"] = False
    return LoopOutcome(ProgramState(lower, task.error_prob), Guarantee(Bound.LOWER, residual, upper=upper),
                       certificate=certificate, queries=QueryInfo(bounds=query_bounds, values=query_values))


register_loop_strategy(LoopStrategy(
    name="check-finite-occupation-subinvariant",
    texts=StrategyTexts(
        title="Check finite occupation subinvariant",
        description="Checks that a generating function nu with finite mass satisfies nu ≤ Ψ(nu) "
                    "coefficient-wise, Ψ the occupation-time step. Then [¬guard]·nu is a lower bound on the output, "
                    "without any termination assumption; the missing mass is at most |Ψ(nu)| − |nu|. "
                    "Not for loops with observe in the body or in a function it calls.",
        summary="A lower bound without termination assumption; you provide a generating function with finite "
                "mass below one more iteration of itself; one check, usually fast.",
        outcome="lower bound"),
    group="lower_bound",
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER), Delivers(Bound.EXACT, "the subinvariant misses no mass")),
    params=(ParamSpec("subinvariant", "expression", "Finite occupation subinvariant nu",
                      prompt="Enter finite occupation subinvariant: ",
                      help="Generating function over the program variables with finite mass, "
                           "e.g. (1 + d/3)/(1 - 3/5*c)."),),
    generator=functools.partial(UserInput, param="subinvariant", kind=CandidateKind.FINITE_SUBINVARIANT),
    rule=_finite_subinvariant,
    outcome=_subinvariant_outcome,
))

register_loop_strategy(LoopStrategy(
    name="linear-program-search",
    texts=StrategyTexts(
        title="Linear program search",
        description="Searches a finite occupation subinvariant (lower bound) and an occupation superinvariant "
                    "(upper bound) with eventually geometric templates by linear programming, checks both exactly, "
                    "and bounds the ?Pr and ?Ex queries right after the loop from both sides. A superinvariant of "
                    "finite mass also bounds every state from above, through the loop-free code after the loop. "
                    "Needs a rational input distribution and no observe.",
        summary="Lower and upper bounds for the queries right after the loop, both searched and checked by "
                "Prodigy; you provide nothing; needs a rational input and no observe.",
        outcome="lower and upper bounds"),
    group="two_sided_bound",
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER),
              Delivers(Bound.UPPER, "a superinvariant is found: for the queries right after the loop, and with "
                                    "finite mass for every state")),
    params=(ParamSpec("size", "int", "Template size", default=1200, minimum=1, optional=True,
                      help="Budget for the number of template values of the lower bound's certificate, used where "
                           "the search chooses the template shapes."),
            ParamSpec("lower", "shapes", "Template shapes of the lower bound", optional=True,
                      help=f"Template shapes of the finite occupation subinvariant, {SHAPE_SYNTAX}; tried in order "
                           f"(default: chosen by exploring the loop)."),
            ParamSpec("upper", "shapes", "Template shapes of the upper bound", optional=True, choices=(NO_UPPER,),
                      help=f"Template shapes of the occupation superinvariant, {SHAPE_SYNTAX}, or {NO_UPPER} to "
                           f"search no upper bound (default: chosen by exploring the loop)."),
            ParamSpec("objective", "choice", "Objective of the upper bound", default="auto", optional=True,
                      choices=("auto", "mass"),
                      help="What the upper bound's linear program minimises: auto (the exit mass plus the moments "
                           "of the ?Ex queries) or mass (the exit mass)."),
            ParamSpec("per-query", "choice", "Upper bound per query", default="auto", optional=True,
                      choices=tuple(_PER_QUERY),
                      help="Optimise the upper bound again for every ?Pr query: auto (only if its exit mass is "
                           "infinite), always or never.")),
    rule=_linear_program_search,
    requires_unconditioned=True,
))
