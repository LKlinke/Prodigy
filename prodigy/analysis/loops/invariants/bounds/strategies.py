"""
The strategies with bounds that need no termination proof (:mod:`prodigy.analysis.loops.invariants.bounds`):
``evt_subinvariant`` (a lower bound from a finite occupation subinvariant, a preset of
:mod:`prodigy.analysis.loops.presets`) and ``evt_sandwich`` (lower and upper bounds; a preset with its LP source in
rule PR 3 of #552).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator

from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.context import ProgramState
from prodigy.analysis.loops.api import (Bound, Delivers, Guarantee, LoopOutcome, LoopStrategy, LoopTask, ParamSpec,
                                       QueryInfo, StrategyTexts)
from prodigy.analysis.loops.presets import SUBINVARIANT, Candidate, Preset, Presentation, one, only, user
from prodigy.analysis.loops.registry import register_loop_strategy
from prodigy.distribution import known_convergent_series
from prodigy.analysis.loops.common import _mass
from prodigy.analysis.loops.rules.common import RuleOutcome, as_exact, require_unconditioned
from prodigy.distribution.distribution import Distribution


@dataclass
class _Induced:
    """What ``lower_bound_by_finite_subinvariant`` gives the presentation: the subinvariant and the rule's
    result."""
    subinvariant: Distribution
    result: RuleOutcome


def _finite_subinvariant(task: LoopTask, candidates: Iterator[Candidate], _: None, __: None) -> _Induced:
    """The rule ``lower_bound_by_finite_subinvariant`` for the subinvariant of the source (raises if it is not
    proven)."""
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.loops.invariants.bounds.subinvariant import evt_subinvariant_verification
    variables = [str(v) for v in task.prog_info.program.variables.keys()]
    subinvariant = task.config.factory.from_expr(only(candidates).value, *variables)
    # the body runs on the candidate, which is not proven to be a finite measure yet (#393)
    with known_convergent_series(False):
        result = evt_subinvariant_verification(task.frame, task.instruction, task.state, subinvariant)
    return _Induced(subinvariant, result)


def _subinvariant_outcome(task: LoopTask, induced: _Induced) -> LoopOutcome:
    # The output lies coefficient-wise above the lower bound; the mass it misses is at most
    # |occupation_time_step(nu)| - |nu|, and at most the mass that entered the loop minus the mass of the lower bound
    # (the guarantee of the rule).
    result = induced.result
    data, how = result.values, [verdict.reason for verdict in result.verdicts.values()]
    certificate = {
        "type": "evt_subinvariant",
        "subinvariant": str(induced.subinvariant),
        "mass": str(data.get("mass")),
        "nonnegative": how[0],
        "subinvariance": how[1],
        "missing_mass": str(result.guarantee.residual),
    }
    return LoopOutcome(ProgramState(data["exit_part"], task.error_prob), result.guarantee, certificate=certificate)


EVT_SUBINVARIANT: Preset[None, _Induced] = Preset(
    source=user("subinvariant", SUBINVARIANT), rule=_finite_subinvariant, stop=one,
    present=Presentation(_subinvariant_outcome))
"""``evt_subinvariant``: the user's generating function, the rule ``lower_bound_by_finite_subinvariant``."""


def _strategy_evt_sandwich(task: LoopTask) -> LoopOutcome:
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.loops.invariants.bounds.egcalc import directed_decimal
    from prodigy.analysis.loops.invariants.bounds.problem import problem_from_loop, queries_after
    from prodigy.analysis.loops.invariants.bounds.sandwich import evt_sandwich
    require_unconditioned(task)
    variables = [str(v) for v in task.prog_info.program.variables.keys()]
    problem = problem_from_loop(task.instruction, variables, str(task.distribution))
    problem.queries = queries_after(task.prog_info.program, task.instruction)
    result = evt_sandwich(problem)
    if result.lower is None:
        raise VerificationError("No finite occupation subinvariant found for the lower bound.")
    lower = task.config.factory.from_expr(result.lower.calc.to_expr(result.lower.exit_numerator), *variables)
    mass_low, mass_high = (as_exact(m) for m in result.mass_bounds)
    if mass_low is not None and mass_high is not None:
        residual = mass_high - mass_low
    else:
        residual = _mass(task.distribution) - _mass(lower)
    low, high = result.mass_bounds
    certificate: Dict[str, Any] = {
        "type": "evt_sandwich",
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
    query_bounds = {bound.query.key: (as_exact(bound.lower), as_exact(bound.upper))
                    for bound in result.bounds}
    # the values on the lower bound itself, computed from the certificate (no epilogue: `lower` is its exit part)
    query_values = {}
    if not problem.epilogue:
        query_values = {bound.query.key: as_exact(bound.value)
                        for bound in result.bounds if bound.value is not None}
    # upper_bound_by_superinvariant: the output lies coefficient-wise below [not guard]·I. The certificate checked
    # I >= 0, so this is a power series with non-negative coefficients; it is kept (LoopOutcome.upper) if its mass is
    # finite.
    upper = None
    if result.upper is not None and result.upper.verified_exit_mass() != float("inf"):
        upper = task.config.factory.from_expr(result.upper.calc.to_expr(result.upper.exit_numerator), *variables)
        certificate["upper"]["per_state"] = True
    elif result.upper is not None:
        certificate["upper"]["per_state"] = False
    return LoopOutcome(ProgramState(lower, task.error_prob), Guarantee(Bound.LOWER, residual, upper=upper),
                       certificate=certificate, queries=QueryInfo(bounds=query_bounds, values=query_values))


register_loop_strategy(LoopStrategy(
    name="evt_subinvariant",
    texts=StrategyTexts(
        title="Check EVT sub-invariant",
        description="Checks that a generating function nu with finite mass satisfies nu ≤ Φ(nu) "
                    "coefficient-wise. By lower induction [¬guard]·nu is then a lower bound on the output, "
                    "without any termination assumption; the missing mass is at most |Φ(nu)| − |nu|. "
                    "Not for loops with observe in the body.",
        summary="A lower bound without termination assumption; you provide a generating function with finite "
                "mass below one more iteration of itself; one check, usually fast.",
        outcome="lower bound"),
    group="bounds",
    legacy_key="7",
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER), Delivers(Bound.EXACT, "the sub-invariant misses no mass")),
    params=(ParamSpec("subinvariant", "expression", "EVT sub-invariant nu", prompt="Enter EVT sub-invariant: ",
                      help="Generating function over the program variables with finite mass, "
                           "e.g. (1 + d/3)/(1 - 3/5*c)."),),
    run=EVT_SUBINVARIANT.run,
))

register_loop_strategy(LoopStrategy(
    name="evt_sandwich",
    texts=StrategyTexts(
        title="EVT sandwich",
        description="Synthesises a finite-mass EVT sub-invariant (lower bound) and an EVT super-invariant "
                    "(upper bound, Park) with eventually geometric templates by linear programming, checks "
                    "both exactly, and bounds the ?Pr and ?Ex queries right after the loop from both sides. "
                    "A super-invariant of finite mass also bounds every state from above, through the "
                    "loop-free code after the loop. Needs a rational input distribution and no observe.",
        summary="Lower and upper bounds for the queries right after the loop, both searched and checked by "
                "Prodigy; you provide nothing; needs a rational input and no observe.",
        outcome="lower and upper bounds"),
    group="bounds",
    legacy_key="8",
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER),
              Delivers(Bound.UPPER, "a super-invariant is found: for the queries right after the loop, and with "
                                    "finite mass for every state")),
    run=_strategy_evt_sandwich,
    requires_unconditioned=True,
))
