"""
The strategies with exact EVT invariants: ``evt_invariant`` (check a given invariant) and ``evt_synthesis``
(synthesise one), each a candidate source followed by the rule ``exact_fixed_point``
(:mod:`prodigy.analysis.loops.rules.exact_fixed_point`), whose side conditions make the fixed point exact
(non-negative coefficients, finite mass) or an upper bound (the series identity, Park's lemma).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from prodigy.analysis.loops.invariants.exact.heuristics.strategies import (DEFAULT_MAX_DEGREE, SynthesisStrategy,
                                                                  SynthesisStrategies)
from prodigy.analysis.loops.invariants.exact.invariant_synthesis import (DEFAULT_SYNTHESIS_TIME_LIMIT,
                                                                DEFAULT_TEMPLATE_TIME_LIMIT, SynthesisRun,
                                                                synthesize_evt_invariants)
from prodigy.analysis.loops.invariants.exact.invariant_verification import FixedPointCheckFailed, evt_invariant_check
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.context import ProgramState
from prodigy.analysis.loops.api import Bound, Delivers, LoopOutcome, LoopStrategy, LoopTask, ParamSpec
from prodigy.analysis.loops.registry import register_loop_strategy
from prodigy.analysis.loops.rules.common import Obligation, RuleResult, finite_mass, require_unconditioned
from prodigy.analysis.loops.rules.exact_fixed_point import EQUAL, FixedPoint, exact_fixed_point
from prodigy.distribution import Distribution
from prodigy.util.color import Style
from prodigy.util.logger import log_setup
from prodigy.analysis.loops.common import InvariantRefutedError


logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def _evt_certificate(kind_name: str, task: LoopTask, check: RuleResult) -> Dict[str, Any]:
    """The certificate of ``exact_fixed_point`` for the strategy ``kind_name``."""
    data = check.evidence.data
    return {
        "type": kind_name,
        "rule": "Park + finite-mass lower induction" if check.guarantee.kind == Bound.EXACT else "Park",
        "equation": f"I = G + ⟦body⟧(⟨I⟩_({task.session.spell(task.instruction.cond)}))",
        "invariant": data["invariant"],
        "nonnegative": data["nonnegative"],
        "finite_mass": data["finite_mass"],
        "mass": str(data["mass"]) if data["mass"] is not None else None,
        "series_identity": data["series_identity"],
    }


def _check(task: LoopTask, invariant: Distribution, result: Distribution, scope_kind: str) -> RuleResult:
    """``exact_fixed_point`` for an invariant whose fixed-point equation is proven (by the check of a given candidate
    or the synthesis, which accept only proven fixed points)."""
    check = exact_fixed_point(task.frame, task.instruction, FixedPoint(
        invariant, result, Obligation(EQUAL, True, "decide_equal(I, Ψ(I)) is True"), scope_kind))
    check.evidence.data["invariant"] = str(invariant)
    return check


def _strategy_evt_invariant(task: LoopTask) -> LoopOutcome:
    """The rule ``exact_fixed_point`` for the candidate the user gives, with its parameters solved for."""
    require_unconditioned(task)
    variables = list(task.prog_info.program.variables.keys())
    evt_inv = task.config.factory.from_expr(task.param("invariant"), *variables)
    try:
        with task.session.sub_analysis("EVT invariant check") as scope:
            solution, full_invariant, solutions = evt_invariant_check(task.frame, task.instruction, task.distribution,
                                                                      evt_inv)
    except FixedPointCheckFailed as exc:
        message = f"The EVT invariant {evt_inv} is refuted" if exc.verdict == "refuted" \
            else f"The EVT invariant {evt_inv} is not proven (it may still be correct)"
        raise InvariantRefutedError(message, details={"type": "evt_invariant", "invariant": str(evt_inv),
                                                      "verdict": exc.verdict, "difference": exc.difference,
                                                      "reason": str(exc)}) from exc
    except VerificationError as exc:
        raise InvariantRefutedError(f"Could not validate the EVT invariant {evt_inv}",
                                    details={"type": "evt_invariant", "invariant": str(evt_inv),
                                             "verdict": "unknown", "reason": str(exc)}) from exc
    print(f"{Style.OKGREEN}Continuing with {solution}{Style.RESET}")
    check = _check(task, full_invariant, solution, scope.kind)
    certificate = _evt_certificate("evt_invariant", task, check)
    certificate["candidate"] = str(evt_inv)
    certificate["solutions"] = solutions
    return LoopOutcome(ProgramState(solution, task.error_prob), check.guarantee, certificate=certificate,
                       messages=check.evidence.messages)


def _candidates(task: LoopTask, max_degree: int) -> Tuple[List[Tuple[Distribution, Optional[bool]]], str]:
    """The synthesised fixed points of Ψ (the template source), certified ones first, so that the default candidate
    0 is a certified one (#337), and the guarantee with which the body was analysed. Ends with
    ``SynthesisBoundReached`` (verdict unknown) if there is none up to the degree bound or within the time limit."""
    strategy: SynthesisStrategy = SynthesisStrategies.from_config(task.config, task.prog_info.variables.keys(),
                                                                  max_degree)
    with task.session.sub_analysis("EVT invariant synthesis") as scope:
        invariants = synthesize_evt_invariants(
            task.frame, task.instruction, task.distribution, strategy,
            SynthesisRun(time_limit=task.param("time_limit"), template_time_limit=task.param("template_time_limit"),
                         progress=lambda tried: task.progress(tried, None, f"{tried} template(s) tried")))
    return sorted(invariants, key=lambda elem: 1 if elem[1] else 0, reverse=True), scope.kind


def _choose(task: LoopTask, distributions: List[Distribution]) -> int:
    """The candidate to continue with: the session's decision (by default the first)."""
    print("Continuing with the following distributions is possible:")
    for i, d in enumerate(distributions):
        print(f"{i + 1}.\t{d}")
    index = task.session.provider.choose_candidate(task, [str(d) for d in distributions])
    print(f"Continue with distribution: {Style.CYAN}{distributions[index]}{Style.RESET}")
    return index


def _strategy_evt_synthesis(task: LoopTask) -> LoopOutcome:
    """The template source, then the rule ``exact_fixed_point`` for the chosen candidate."""
    require_unconditioned(task)
    logger.debug("Using invariant synthesis.")
    max_degree = task.param("max_degree")
    invariants, scope_kind = _candidates(task, max_degree)
    # the terminating part of each candidate
    distributions = [inv - inv.filter(task.instruction.cond) for inv, _ in invariants]
    index = _choose(task, distributions)
    variables = list(task.prog_info.program.variables.keys())
    candidates = []
    for i, (inv, positive) in enumerate(invariants):
        finite, mass = finite_mass(str(inv), variables) if positive else (None, None)
        candidates.append({"index": i, "invariant": str(inv), "result": str(distributions[i]),
                           "nonnegative": positive, "finite_mass": finite,
                           "mass": str(mass) if mass is not None else None})
    check = _check(task, invariants[index][0], distributions[index], scope_kind)
    certificate = _evt_certificate("evt_synthesis", task, check)
    certificate["chosen"] = index
    certificate["candidates"] = candidates
    certificate["synthesis_strategy"] = task.config.strategy.name
    certificate["max_degree"] = max_degree
    return LoopOutcome(ProgramState(distributions[index], task.error_prob), check.guarantee, certificate=certificate,
                       messages=check.evidence.messages)

_EVT_INVARIANT_DELIVERS = (
    Delivers(Bound.EXACT, "I has non-negative coefficients and finite mass"),
    Delivers(Bound.UPPER, "I has non-negative coefficients and the equation holds for its power series"),
)

register_loop_strategy(LoopStrategy(
    name="evt_invariant",
    title="Check EVT invariant",
    group="exact",
    outcome="exact or upper bound",
    summary="Exact if your invariant has finite mass, otherwise an upper bound; you provide a generating "
            "function of the expected visiting times; one check, usually fast.",
    legacy_key="5",
    soundness=Bound.UPPER,
    delivers=_EVT_INVARIANT_DELIVERS,
    description="Checks a generating function I against I = G + ⟦body⟧(⟨I⟩_guard), solving for its "
                "parameters. With non-negative coefficients the result is an upper bound (Park), and "
                "exact if I has finite mass. Choice probabilities α + β/(k + a) in a counter k act as "
                "integral operators; then I may be an exponential polynomial A·exp(c·k) + B, e.g. for a "
                "Poisson output (#323).",
    params=(ParamSpec("invariant", "expression", "EVT invariant I", prompt="Enter EVT invariant: ",
                      help="Generating function over the program variables, e.g. 1/(1-c/2)."),),
    run=_strategy_evt_invariant,
    requires_unconditioned=True,
))

register_loop_strategy(LoopStrategy(
    name="evt_synthesis",
    title="Synthesise EVT invariant",
    group="exact",
    outcome="exact or upper bound",
    summary="Like Check EVT invariant, but Prodigy searches the invariant; you provide nothing; seconds up to "
            "the time limit (60 s), and no result if none is found.",
    legacy_key="6",
    soundness=Bound.UPPER,
    delivers=_EVT_INVARIANT_DELIVERS,
    description="Searches rational-function templates up to a maximal degree for a fixed point of the "
                "EVT operator and checks non-negativity heuristically (synthesis strategy from the "
                "settings). Without an invariant within the degree bound or the time limit the result "
                "is unknown.",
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
    run=_strategy_evt_synthesis,
    requires_unconditioned=True,
))
