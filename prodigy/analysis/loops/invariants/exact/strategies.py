"""
The strategies with occupation invariants, fixed points of the occupation-time step: ``evt_invariant`` (check a
given invariant) and ``evt_synthesis`` (synthesise one), presets (:mod:`prodigy.analysis.loops.presets`) of a
candidate source (the user, :func:`templates`) and the pair of rules ``upper_bound_by_superinvariant`` and
``lower_bound_by_finite_subinvariant`` (:mod:`prodigy.analysis.loops.invariants.exact.fixed_point`), whose premises
make the fixed point exact (non-negative coefficients, finite mass) or an upper bound (the series identity).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List

from prodigy.analysis.loops.invariants.exact.heuristics.strategies import (DEFAULT_MAX_DEGREE, SynthesisStrategy,
                                                                  SynthesisStrategies)
from prodigy.analysis.loops.invariants.exact.invariant_synthesis import (DEFAULT_SYNTHESIS_TIME_LIMIT,
                                                                DEFAULT_TEMPLATE_TIME_LIMIT, SynthesisRun,
                                                                synthesize_evt_invariants)
from prodigy.analysis.loops.invariants.exact.invariant_verification import FixedPointCheckFailed, evt_invariant_check
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.context import ProgramState
from prodigy.analysis.loops.api import Bound, Delivers, LoopOutcome, LoopStrategy, LoopTask, ParamSpec, StrategyTexts
from prodigy.analysis.loops.presets import INVARIANT, TEMPLATES, Candidate, Preset, Presentation, one, only, user
from prodigy.analysis.loops.registry import register_loop_strategy
from prodigy.analysis.loops.invariants.exact.fixed_point import FixedPointBounds, bounds_of_fixed_point
from prodigy.analysis.loops.rules.common import (LOWER_BOUND_BY_FINITE_SUBINVARIANT, UPPER_BOUND_BY_SUPERINVARIANT,
                                                 finite_mass)
from prodigy.distribution import Distribution
from prodigy.distribution.values import Proven, Verdict
from prodigy.util.color import Style
from prodigy.util.logger import log_setup
from prodigy.analysis.loops.common import InvariantRefutedError


logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def _evt_certificate(kind_name: str, task: LoopTask, check: FixedPointBounds, invariant: str) -> Dict[str, Any]:
    """The certificate of the pair of rules on a fixed point for the strategy ``kind_name``."""
    data = check.upper.values
    return {
        "type": kind_name,
        "rule": f"{UPPER_BOUND_BY_SUPERINVARIANT} + {LOWER_BOUND_BY_FINITE_SUBINVARIANT}"
                if check.guarantee.kind == Bound.EXACT else UPPER_BOUND_BY_SUPERINVARIANT,
        "equation": f"I = G + ⟦body⟧(⟨I⟩_({task.session.spell(task.instruction.cond)}))",
        "invariant": invariant,
        "nonnegative": data["nonnegative"],
        "finite_mass": data["finite_mass"],
        "mass": str(data["mass"]) if data["mass"] is not None else None,
        "series_identity": data["series_identity"],
    }


def _check(task: LoopTask, invariant: Distribution, result: Distribution, equation: Verdict[object],
           scope_kind: str) -> FixedPointBounds:
    """The pair of rules for an invariant whose fixed-point equation is ``equation``: proven by
    :func:`~prodigy.analysis.loops.rules.operators.is_occupation_time_fixed_point` in the check of a given candidate
    or in the synthesis, which accept only proven fixed points."""
    return bounds_of_fixed_point(task.frame, task.instruction, invariant, result, equation, scope_kind)


@dataclass
class _Fixed:
    """What the rules give the presentation: the candidate as given (as text), the loop's result ⟨I⟩_¬G, the
    invariant I they were applied to (as text), their outcome and what the presentation adds to the certificate."""
    candidate: str
    result: Distribution
    invariant: str
    check: FixedPointBounds
    certificate: Dict[str, Any]


def _given_fixed_point(task: LoopTask, candidates: Iterator[Candidate], _: None, __: None) -> _Fixed:
    """The pair of rules for the candidate the user gives, with its parameters solved for: its fixed-point equation
    is proven first (:func:`evt_invariant_check`), or the candidate is refuted or not proven."""
    variables = list(task.prog_info.program.variables.keys())
    evt_inv = task.config.factory.from_expr(only(candidates).value, *variables)
    try:
        with task.session.sub_analysis("occupation invariant check") as scope:
            solution, full_invariant, solutions, equation = evt_invariant_check(task.frame, task.instruction,
                                                                                task.distribution, evt_inv)
    except FixedPointCheckFailed as exc:
        message = f"The occupation invariant {evt_inv} is refuted" if exc.verdict == "refuted" \
            else f"The occupation invariant {evt_inv} is not proven (it may still be correct)"
        raise InvariantRefutedError(message, details={"type": "evt_invariant", "invariant": str(evt_inv),
                                                      "verdict": exc.verdict, "difference": exc.difference,
                                                      "reason": str(exc)}) from exc
    except VerificationError as exc:
        raise InvariantRefutedError(f"Could not validate the occupation invariant {evt_inv}",
                                    details={"type": "evt_invariant", "invariant": str(evt_inv),
                                             "verdict": "unknown", "reason": str(exc)}) from exc
    task.session.report(f"{Style.OKGREEN}Continuing with {solution}{Style.RESET}")
    return _Fixed(str(evt_inv), solution, str(full_invariant),
                  _check(task, full_invariant, solution, equation, scope.kind), {"solutions": solutions})


def _evt_invariant_outcome(task: LoopTask, fixed: _Fixed) -> LoopOutcome:
    certificate = _evt_certificate("evt_invariant", task, fixed.check, fixed.invariant)
    certificate["candidate"] = fixed.candidate
    certificate.update(fixed.certificate)
    return LoopOutcome(ProgramState(fixed.result, task.error_prob), fixed.check.guarantee, certificate=certificate,
                       messages=[fixed.check.message])


EVT_INVARIANT: Preset[None, _Fixed] = Preset(source=user("invariant", INVARIANT), rule=_given_fixed_point, stop=one,
                                             present=Presentation(_evt_invariant_outcome))
"""``evt_invariant``: the user's candidate, the pair of rules on a fixed point."""


def templates(task: LoopTask, _: object) -> Iterator[Candidate]:
    """The template source: the synthesised fixed points of the occupation-time step, certified ones first, so that the
    default candidate 0 is a certified one (#337). Its fixed-point equations are proven, with the body analysed with the
    guarantee ``scope_kind`` of each candidate. Ends with ``SynthesisBoundReached`` (verdict unknown) if there is none
    up to the degree bound or within the time limit (the parameters ``max_degree``, ``time_limit`` and
    ``template_time_limit``)."""
    strategy: SynthesisStrategy = SynthesisStrategies.from_config(task.config, task.prog_info.variables.keys(),
                                                                  task.param("max_degree"))
    with task.session.sub_analysis("occupation invariant synthesis") as scope:
        invariants = synthesize_evt_invariants(
            task.frame, task.instruction, task.distribution, strategy,
            SynthesisRun(time_limit=task.param("time_limit"), template_time_limit=task.param("template_time_limit"),
                         progress=lambda tried: task.progress(tried, None, f"{tried} template(s) tried")))
    for invariant, positive in sorted(invariants, key=lambda elem: 1 if elem[1] else 0, reverse=True):
        yield Candidate(INVARIANT, invariant, TEMPLATES, nonnegative=positive, scope_kind=scope.kind)


def _choose(task: LoopTask, distributions: List[Distribution]) -> int:
    """The stopping policy of ``evt_synthesis``: the candidate to continue with is the session's decision (by default
    the first)."""
    task.session.report("Continuing with the following distributions is possible:")
    for i, d in enumerate(distributions):
        task.session.report(f"{i + 1}.\t{d}")
    index = task.session.provider.choose_candidate(task, [str(d) for d in distributions])
    task.session.report(f"Continue with distribution: {Style.CYAN}{distributions[index]}{Style.RESET}")
    return index


Choice = Callable[[LoopTask, List[Distribution]], int]
"""A stopping policy among candidates: which one the rule continues with."""


def _chosen_fixed_point(task: LoopTask, candidates: Iterator[Candidate], choose: Choice, _: None) -> _Fixed:
    """The pair of rules on a fixed point for the candidate that ``choose`` picks among the source's, whose
    fixed-point equation the synthesis proved."""
    logger.debug("Using invariant synthesis.")
    invariants = list(candidates)
    # the terminating part of each candidate
    distributions = [candidate.value - candidate.value.filter(task.instruction.cond) for candidate in invariants]
    index = choose(task, distributions)
    variables = list(task.prog_info.program.variables.keys())
    table = []
    for i, candidate in enumerate(invariants):
        finite, mass = finite_mass(str(candidate.value), variables) if candidate.nonnegative else (None, None)
        table.append({"index": i, "invariant": str(candidate.value), "result": str(distributions[i]),
                      "nonnegative": candidate.nonnegative, "finite_mass": finite,
                      "mass": str(mass) if mass is not None else None})
    chosen = invariants[index]
    assert chosen.scope_kind is not None
    equation = Proven("the synthesis accepts only proven fixed points (is_occupation_time_fixed_point)")
    check = _check(task, chosen.value, distributions[index], equation, chosen.scope_kind)
    return _Fixed(str(chosen.value), distributions[index], str(chosen.value), check,
                  {"chosen": index, "candidates": table})


def _evt_synthesis_outcome(task: LoopTask, fixed: _Fixed) -> LoopOutcome:
    certificate = _evt_certificate("evt_synthesis", task, fixed.check, fixed.invariant)
    certificate.update(fixed.certificate)
    certificate["synthesis_strategy"] = task.config.strategy.name
    certificate["max_degree"] = task.param("max_degree")
    return LoopOutcome(ProgramState(fixed.result, task.error_prob), fixed.check.guarantee, certificate=certificate,
                       messages=[fixed.check.message])


EVT_SYNTHESIS: Preset[Choice, _Fixed] = Preset(source=templates, rule=_chosen_fixed_point, stop=lambda task: _choose,
                                              present=Presentation(_evt_synthesis_outcome))
"""``evt_synthesis``: the template source, the pair of rules on a fixed point for the chosen candidate."""

_EVT_INVARIANT_DELIVERS = (
    Delivers(Bound.EXACT, "I has non-negative coefficients and finite mass"),
    Delivers(Bound.UPPER, "I has non-negative coefficients and the equation holds for its power series"),
)

register_loop_strategy(LoopStrategy(
    name="evt_invariant",
    texts=StrategyTexts(
        title="Check EVT invariant",
        description="Checks a generating function I against I = G + ⟦body⟧(⟨I⟩_guard), solving for its "
                    "parameters. With non-negative coefficients the result is an upper bound (Park), and "
                    "exact if I has finite mass. Choice probabilities α + β/(k + a) in a counter k act as "
                    "integral operators; then I may be an exponential polynomial A·exp(c·k) + B, e.g. for a "
                    "Poisson output (#323).",
        summary="Exact if your invariant has finite mass, otherwise an upper bound; you provide a generating "
                "function of the expected visiting times; one check, usually fast.",
        outcome="exact or upper bound"),
    group="exact",
    legacy_key="5",
    soundness=Bound.UPPER,
    delivers=_EVT_INVARIANT_DELIVERS,
    params=(ParamSpec("invariant", "expression", "EVT invariant I", prompt="Enter EVT invariant: ",
                      help="Generating function over the program variables, e.g. 1/(1-c/2)."),),
    run=EVT_INVARIANT.run,
    requires_unconditioned=True,
))

register_loop_strategy(LoopStrategy(
    name="evt_synthesis",
    texts=StrategyTexts(
        title="Synthesise EVT invariant",
        description="Searches rational-function templates up to a maximal degree for a fixed point of the "
                    "EVT operator and checks non-negativity heuristically (synthesis strategy from the "
                    "settings). Without an invariant within the degree bound or the time limit the result "
                    "is unknown.",
        summary="Like Check EVT invariant, but Prodigy searches the invariant; you provide nothing; seconds up to "
                "the time limit (60 s), and no result if none is found.",
        outcome="exact or upper bound"),
    group="exact",
    legacy_key="6",
    soundness=Bound.UPPER,
    delivers=_EVT_INVARIANT_DELIVERS,
    params=(ParamSpec("candidate", "int", "Candidate", default=None, minimum=0, optional=True,
                      help="Index of the synthesised candidate to continue with (default: the first "
                           "certified one)."),
            ParamSpec("max_degree", "int", "Maximal template degree", default=DEFAULT_MAX_DEGREE, minimum=0,
                      optional=True,
                      help="Templates N/D up to this degree of N in each variable (D has at most N's "
                           "degrees in total)."),
            ParamSpec("time_limit", "int", "Time limit (seconds)", default=DEFAULT_SYNTHESIS_TIME_LIMIT,
                      minimum=1, optional=True,
                      help="The synthesis stops after this time, also inside a solver call."),
            ParamSpec("template_time_limit", "int", "Time limit per template (seconds)",
                      default=DEFAULT_TEMPLATE_TIME_LIMIT, minimum=1, optional=True,
                      help="A template whose equations are not solved within this time is skipped.")),
    run=EVT_SYNTHESIS.run,
    requires_unconditioned=True,
))
