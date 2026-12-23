"""
The strategies with occupation invariants, fixed points of the occupation-time step: ``check-occupation-invariant``
(check a given invariant, the generator ``UserInput``) and ``rational-function-enumeration`` (the generator
:class:`~prodigy.analysis.loops.invariants.exact.invariant_synthesis.RationalFunctionEnumeration`), with the pair of
rules ``upper_bound_by_superinvariant`` and ``lower_bound_by_finite_subinvariant``
(:mod:`prodigy.analysis.loops.invariants.exact.fixed_point`), whose premises make the fixed point exact
(non-negative coefficients, finite mass) or an upper bound (the series identity).
"""
from __future__ import annotations

import dataclasses
import functools
import itertools
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from prodigy.analysis.loops.invariants.exact.heuristics.strategies import DEFAULT_MAX_DEGREE
from prodigy.analysis.loops.invariants.exact.invariant_synthesis import (DEFAULT_SYNTHESIS_TIME_LIMIT,
                                                                         DEFAULT_TEMPLATE_TIME_LIMIT,
                                                                         RationalFunctionEnumeration)
from prodigy.analysis.loops.invariants.exact.invariant_verification import FixedPointCheckFailed, UserInput
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.context import ProgramState
from prodigy.analysis.loops.api import (Bound, Candidate, CandidateKind, Delivers, LoopOutcome, LoopStrategy, LoopTask,
                                        ParamSpec, StrategyTexts)
from prodigy.analysis.loops.registry import register_loop_strategy
from prodigy.analysis.loops.rules.operators import exit_part
from prodigy.analysis.loops.invariants.exact.candidate import candidate_measure
from prodigy.analysis.loops.invariants.exact.fixed_point import FixedPointBounds, bounds_of_fixed_point
from prodigy.analysis.loops.rules.common import (LOWER_BOUND_BY_FINITE_SUBINVARIANT, NON_NEGATIVE,
                                                 UPPER_BOUND_BY_SUPERINVARIANT, finite_mass,
                                                 negative_coefficient, three_valued)
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import Measure, as_unproven_measure
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import Result
from prodigy.distribution.values import Verdict
from prodigy.util.color import Style
from prodigy.util.logger import log_setup
from prodigy.analysis.loops.common import InvariantRefutedError


logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def _occupation_invariant_certificate(strategy: str, task: LoopTask, check: FixedPointBounds,
                                      invariant: str) -> Dict[str, Any]:
    """The certificate of the pair of rules on a fixed point for the strategy ``strategy``."""
    data = check.upper.values
    return {
        "type": strategy,
        "rule": f"{UPPER_BOUND_BY_SUPERINVARIANT} + {LOWER_BOUND_BY_FINITE_SUBINVARIANT}"
                if check.guarantee.kind == Bound.EXACT else UPPER_BOUND_BY_SUPERINVARIANT,
        "equation": f"I = G + ⟦body⟧(⟨I⟩_({task.session.spell(task.instruction.cond)}))",
        "invariant": invariant,
        "nonnegative": data["nonnegative"],
        "finite_mass": data["finite_mass"],
        "mass": str(data["mass"]) if data["mass"] is not None else None,
        "series_identity": data["series_identity"],
    }


@dataclass
class _Fixed:
    """What the rules give the presentation: the candidate as given (as text), the loop's result ⟨I⟩_¬G, the
    invariant I they were applied to (as text), their outcome and what the presentation adds to the certificate."""
    candidate: str
    result: Measure
    invariant: str
    check: FixedPointBounds
    certificate: Dict[str, Any]


def _result(task: LoopTask, check: FixedPointBounds, invariant: GeneratingFunction) -> Measure:
    """⟨I⟩_¬G as the state after the loop. If I is not proven to be a measure, there is no guarantee
    (:func:`~prodigy.analysis.loops.invariants.exact.fixed_point.combine`), and the state says why."""
    if check.result is not None:
        return check.result
    assert check.guarantee.kind == Bound.UNKNOWN
    return as_unproven_measure(exit_part(invariant, task.instruction.cond),
                               f"the invariant {invariant} is not proven non-negative "
                               f"({check.upper.verdicts[NON_NEGATIVE].reason})")


def _state(task: LoopTask, fixed: _Fixed) -> ProgramState[Measure]:
    """The state after the loop: ⟨I⟩_¬G and the violation mass, which is zero before the loop
    (``requires_unconditioned``); an ``observe`` in the body adds V(I). If V(I) is zero, the state keeps the violation
    mass before the loop, which does not have the parameters of the body."""
    violation = fixed.check.violation
    if violation is None or violation.is_literally_zero():
        violation = task.error_prob
    return ProgramState(fixed.result, violation)


def _refuted_by_sign(task: LoopTask, candidate: Candidate[GeneratingFunction], sign: Verdict[object]
                     ) -> InvariantRefutedError:
    """The error for a proven fixed point I with a negative coefficient. The loop starts on a measure, so its
    occupation times are non-negative and I cannot be them: I is refuted, with the coefficient and its state as the
    witness. If I is one of the solutions for the parameters of the candidate, other values may still make the
    candidate an invariant (the search for solutions is incomplete), so the candidate itself is not proven."""
    given, negative = candidate.certificate["candidate"], negative_coefficient(sign)
    witness = f"the negative coefficient {negative['coefficient']} at " \
              + ", ".join(f"{name} = {value}" for name, value in negative["at"].items()) \
        if negative else f"a negative coefficient ({sign.reason})"
    if candidate.certificate["solutions"]:
        verdict = "unknown"
        message = f"The occupation invariant {given} is not proven: with every solution found for its parameters it " \
                  f"has a negative coefficient, e.g. {candidate.value} has {witness}; other values may be correct"
    else:
        verdict = "refuted"
        message = f"The occupation invariant {given} is refuted: it is a fixed point, but it has {witness}, and " \
                  "occupation times are non-negative"
    return InvariantRefutedError(message, details={"type": task.strategy.name, "invariant": given, "verdict": verdict,
                                                   "reason": message, "method": sign.reason, **negative})


def _given_fixed_point(task: LoopTask, candidates: Iterable[Candidate[GeneratingFunction]], _: None, __: None
                       ) -> _Fixed:
    """The pair of rules for the candidate the user gives, with its parameters solved for: the generator proves its
    fixed-point equation first (:class:`UserInput`), or the candidate is refuted or not proven. A solution whose sign
    is refuted is passed over; if there is no other one, the candidate fails (:func:`_refuted_by_sign`). This needs a
    start that is a measure: inside the check of a candidate of an outer loop, or after a result without a guarantee,
    the start may have negative coefficients, and then so may its occupation times."""
    fixed_points = iter(candidates)
    try:
        with task.session.sub_analysis("occupation invariant check") as scope:
            first = next(fixed_points)  # solves for the parameters and proves the equations of all fixed points
    except FixedPointCheckFailed as exc:
        given = exc.details["candidate"]
        message = f"The occupation invariant {given} is refuted" if exc.verdict == "refuted" \
            else f"The occupation invariant {given} is not proven (it may still be correct)"
        raise InvariantRefutedError(message, details={"type": "check-occupation-invariant", "invariant": given,
                                                      "verdict": exc.verdict, "difference": exc.difference,
                                                      "reason": str(exc)}) from exc
    except VerificationError as exc:
        given = exc.details.get("candidate", "")
        raise InvariantRefutedError(f"Could not validate the occupation invariant {given}",
                                    details={"type": "check-occupation-invariant", "invariant": given,
                                             "verdict": "unknown", "reason": str(exc)}) from exc
    refuted: Optional[InvariantRefutedError] = None
    for candidate in itertools.chain([first], fixed_points):
        assert candidate.equation is not None
        invariant = candidate.value
        check = bounds_of_fixed_point(task.frame, task.instruction, invariant, candidate.equation, scope.kind)
        sign = check.upper.verdicts[NON_NEGATIVE]
        if sign.refuted and task.distribution.unproven_reason is None:
            refuted = refuted or _refuted_by_sign(task, candidate, sign)
            continue
        solution = _result(task, check, invariant)
        task.session.report(f"{Style.OKGREEN}Continuing with {solution}{Style.RESET}")
        return _Fixed(candidate.certificate["candidate"], solution, str(invariant), check,
                      {"solutions": candidate.certificate["solutions"]})
    assert refuted is not None
    task.session.report(f"{Style.OKRED}{refuted}.{Style.RESET}")
    raise refuted


def _occupation_invariant_outcome(task: LoopTask, fixed: _Fixed) -> LoopOutcome:
    certificate = _occupation_invariant_certificate(task.strategy.name, task, fixed.check, fixed.invariant)
    certificate["candidate"] = fixed.candidate
    certificate.update(fixed.certificate)
    return LoopOutcome(_state(task, fixed), fixed.check.guarantee, certificate=certificate,
                       messages=[fixed.check.message])


def _choose(task: LoopTask, distributions: List[GeneratingFunction]) -> int:
    """The stopping policy of ``rational-function-enumeration``: the candidate to continue with is the session's
    decision (by default the first)."""
    task.session.report("Continuing with the following distributions is possible:")
    for i, d in enumerate(distributions):
        task.session.report(f"{i + 1}.\t{d}")
    index = task.session.provider.choose_candidate(task, [str(d) for d in distributions])
    task.session.report(f"Continue with distribution: {Style.CYAN}{distributions[index]}{Style.RESET}")
    return index


Choice = Callable[[LoopTask, List[GeneratingFunction]], int]
"""A stopping policy among candidates: which one the rule continues with."""


def _chosen_fixed_point(task: LoopTask, candidates: Iterable[Candidate[GeneratingFunction]], choose: Choice,
                        _: None) -> _Fixed:
    """The pair of rules on a fixed point for the candidate that ``choose`` picks among the generator's, whose
    fixed-point equation the enumeration proved, with the body analysed with the guarantee of its sub-analysis."""
    logger.debug("Using invariant synthesis.")
    with task.session.sub_analysis("occupation invariant synthesis") as scope:
        invariants = list(candidates)
    # the terminating part of each candidate
    distributions = [exit_part(candidate.value, task.instruction.cond) for candidate in invariants]
    index = choose(task, distributions)
    chosen = dataclasses.replace(invariants[index], scope_kind=scope.kind)
    assert chosen.equation is not None and chosen.scope_kind is not None
    check = bounds_of_fixed_point(task.frame, task.instruction, chosen.value, chosen.equation, chosen.scope_kind)
    table = []
    for i, candidate in enumerate(invariants):
        finite, mass = _mass_of_candidate(task, candidate, check if i == index else None)
        table.append({"index": i, "invariant": candidate.text, "result": str(distributions[i]),
                      "nonnegative": candidate.nonnegative, "finite_mass": finite,
                      "mass": print_result(mass).text if mass is not None else None})
    return _Fixed(chosen.text, _result(task, check, chosen.value), chosen.text, check,
                  {"chosen": index, "candidates": table})


def _mass_of_candidate(task: LoopTask, candidate: Candidate[GeneratingFunction], check: Optional[FixedPointBounds]
                       ) -> Tuple[Optional[bool], Optional[Result]]:
    """Whether a candidate has finite mass, and its mass, for the table of candidates, if the enumeration has proven
    its sign. The candidate that the rules were applied to has both in ``check``, so its sign is not proven again."""
    if not candidate.nonnegative:
        return None, None
    if check is not None:
        return check.upper.values["finite_mass"], check.upper.values["mass"]
    measure = candidate_measure(task.config, list(task.prog_info.program.variables), candidate.value)
    if not isinstance(measure, Measure):
        return None, None
    finite, mass = finite_mass(measure)
    return three_valued(finite), mass


def _enumeration_outcome(task: LoopTask, fixed: _Fixed) -> LoopOutcome:
    certificate = _occupation_invariant_certificate(task.strategy.name, task, fixed.check, fixed.invariant)
    certificate.update(fixed.certificate)
    certificate["synthesis_strategy"] = task.config.strategy.name
    certificate["max_degree"] = task.param("max-degree")
    return LoopOutcome(_state(task, fixed), fixed.check.guarantee, certificate=certificate,
                       messages=[fixed.check.message])


_OCCUPATION_INVARIANT_DELIVERS = (
    Delivers(Bound.EXACT, "I has non-negative coefficients and finite mass"),
    Delivers(Bound.UPPER, "I has non-negative coefficients and the equation holds for its power series"),
)

register_loop_strategy(LoopStrategy(
    name="check-occupation-invariant",
    texts=StrategyTexts(
        title="Check occupation invariant",
        description="Checks a generating function I of the occupation times against I = G + ⟦body⟧(⟨I⟩_guard), "
                    "solving for its parameters. With non-negative coefficients the result is an upper bound, and "
                    "exact if I has finite mass. Choice probabilities α + β/(k + a) in a counter k act as "
                    "integral operators; then I may be an exponential polynomial A·exp(c·k) + B, e.g. for a "
                    "Poisson output (#323).",
        summary="An upper bound, exact if your invariant has finite mass; you provide a generating function of the "
                "occupation times; one check, usually fast.",
        outcome="exact or upper bound"),
    group="upper_bound",
    soundness=Bound.UPPER,
    delivers=_OCCUPATION_INVARIANT_DELIVERS,
    params=(ParamSpec("invariant", "expression", "Occupation invariant I", prompt="Enter occupation invariant: ",
                      help="Generating function over the program variables, e.g. 1/(1-c/2)."),),
    generator=functools.partial(UserInput, param="invariant", kind=CandidateKind.SUPERINVARIANT),
    rule=_given_fixed_point,
    outcome=_occupation_invariant_outcome,
    requires_unconditioned=True,
))

register_loop_strategy(LoopStrategy(
    name="rational-function-enumeration",
    texts=StrategyTexts(
        title="Rational function enumeration",
        description="Enumerates rational-function templates up to a maximal degree, solves for their parameters a "
                    "fixed point of the occupation-time step and checks non-negativity heuristically (synthesis "
                    "strategy from the settings). Without an invariant within the degree bound or the time limit "
                    "the result is unknown.",
        summary="Like Check occupation invariant, but Prodigy searches the invariant; you provide nothing; seconds "
                "up to the time limit (60 s), and no result if none is found.",
        outcome="exact or upper bound"),
    group="upper_bound",
    soundness=Bound.UPPER,
    delivers=_OCCUPATION_INVARIANT_DELIVERS,
    params=(ParamSpec("candidate", "int", "Candidate", default=None, minimum=0, optional=True,
                      help="Index of the candidate to continue with (default: the first certified one)."),
            ParamSpec("max-degree", "int", "Maximal template degree", default=DEFAULT_MAX_DEGREE, minimum=0,
                      optional=True,
                      help="Templates N/D up to this degree of N in each variable (D has at most N's "
                           "degrees in total)."),
            ParamSpec("time-limit", "int", "Time limit (seconds)", default=DEFAULT_SYNTHESIS_TIME_LIMIT,
                      minimum=1, optional=True,
                      help="The enumeration stops after this time, also inside a solver call."),
            ParamSpec("template-time-limit", "int", "Time limit per template (seconds)",
                      default=DEFAULT_TEMPLATE_TIME_LIMIT, minimum=1, optional=True,
                      help="A template whose equations are not solved within this time is skipped.")),
    generator=RationalFunctionEnumeration,
    rule=_chosen_fixed_point,
    stop=lambda task: _choose,
    outcome=_enumeration_outcome,
    requires_unconditioned=True,
))
