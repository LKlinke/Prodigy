"""
The strategies that unroll a loop: ``unroll`` (N iterations) and ``mass_threshold`` (until the captured mass
reaches a threshold): the rule ``kleene`` (:mod:`prodigy.analysis.loops.rules.kleene`) in exit-part form with two
stopping policies. Both give a lower bound; exact if no mass is left inside the loop or an iteration reaches a fixed
point (#508), where they stop early.
"""
from __future__ import annotations

import logging
from fractions import Fraction
from typing import Any, Dict, List, Optional

from prodigy.analysis.context import ProgramState
from prodigy.analysis.loops.api import Bound, Delivers, LoopOutcome, LoopStrategy, LoopTask, ParamSpec
from prodigy.analysis.loops.registry import register_loop_strategy
from prodigy.analysis.loops.rules.common import RuleResult
from prodigy.analysis.loops.rules.kleene import Hooks, Iteration, kleene
from prodigy.distribution.distribution import NonFiniteMarginalError
from prodigy.util.logger import log_setup


logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def _outcome(iteration: Iteration, result: RuleResult, certificate: Dict[str, Any], lower: str) -> LoopOutcome:
    """The outcome of an unrolling: the terminated part with the guarantee of ``kleene``; ``lower`` is the message
    of a lower bound."""
    remaining = result.evidence.data["remaining"]
    certificate["remaining_mass"] = str(remaining)
    if iteration.fixpoint:
        certificate["fixpoint"] = True
        messages = _fixed_point_messages(iteration.iterations, remaining)
    elif result.guarantee.kind == Bound.EXACT:
        messages = [f"Exact: no mass is left inside the loop after {iteration.iterations} iterations."]
    else:
        messages = [lower]
    return LoopOutcome(ProgramState(iteration.terminated, iteration.error), result.guarantee,
                       certificate=certificate, messages=messages)


def _fixed_point_messages(done: int, remaining: Any) -> List[str]:
    messages = [f"Exact: the iteration reached a fixed point after {done} step(s)."]
    if remaining != 0:
        messages.append(f"Mass {remaining} stays inside the loop forever (divergence).")
    return messages


def _strategy_unroll(task: LoopTask) -> LoopOutcome:
    """Unrolls the loop at most N times (``kleene`` in exit-part form). It stops early, exactly, when no mass is left
    inside the loop, or when an iteration reaches a fixed point; otherwise the mass still inside the loop is the
    residual of a lower bound."""
    max_iter = task.param("iterations")
    logger.debug("Compute %i iterations", max_iter)
    iteration = Iteration.start(task.instruction, task.state)
    task.iterate(0, iteration.terminated, inside=iteration.inside)
    result = kleene(task.frame, task.instruction, iteration, lambda it: it.iterations >= max_iter,
                    Hooks(before_step=lambda it: task.progress(it.iterations + 1, max_iter),
                          after_step=lambda it: task.iterate(it.iterations, it.terminated, inside=it.inside)))
    return _outcome(iteration, result,
                    {"type": "unrolling", "iterations": max_iter, "iterations_done": iteration.iterations},
                    f"Lower bound after {max_iter} iterations; mass {result.evidence.data['remaining']} is still "
                    "inside the loop.")


def _captured(iteration: Iteration) -> Optional[Fraction]:
    """The mass that has left the loop or was conditioned away, or ``None`` if it is not finite (the infinite-mass
    test distribution of the second-order check, #403)."""
    try:
        return Fraction(iteration.captured.get_probability_mass())
    except NonFiniteMarginalError:
        return None


class _Threshold:
    """The stopping policy of ``mass_threshold``: the captured mass reaches the threshold (an infinite one does), or
    the cap is reached."""

    def __init__(self, threshold: Fraction, cap: Optional[int]):
        self.threshold, self.cap = threshold, cap
        self.captured: Optional[Fraction] = Fraction(0)
        self.capped = False

    def __call__(self, iteration: Iteration) -> bool:
        self.captured = _captured(iteration)
        if self.captured is None or self.captured >= self.threshold:
            return True
        if self.cap is not None and iteration.iterations >= self.cap:
            self.capped = True
            return True
        return False

    def percent(self, iteration: Iteration) -> int:
        captured = _captured(iteration)
        return 100 if captured is None else min(100, int((captured / self.threshold) * 100))


def _strategy_mass_threshold(task: LoopTask) -> LoopOutcome:
    """Iterates (``kleene`` in exit-part form) until the terminated and violated mass reaches the threshold (or the
    cap). Like ``unroll``, it stops early, exactly, when no mass is left inside the loop or an iteration reaches a
    fixed point, also if the threshold is never reached then (#508)."""
    stop = _Threshold(Fraction(task.param("threshold")), task.param("max_iterations"))
    iteration = Iteration.start(task.instruction, task.state)
    task.iterate(0, iteration.terminated, inside=iteration.inside)

    def after_step(it: Iteration) -> None:
        task.iterate(it.iterations, it.terminated, inside=it.inside)
        task.progress(stop.percent(it), 100, f"{it.iterations} iterations")

    result = kleene(task.frame, task.instruction, iteration, stop,
                    Hooks(before_step=lambda it: logger.info("Collected %f of the desired mass",
                                                             float((stop.captured or 0) / stop.threshold) * 100),
                          after_step=after_step))
    certificate: Dict[str, Any] = {"type": "mass_threshold", "threshold": str(stop.threshold),
                                   "iterations": iteration.iterations,
                                   "captured_mass": str(iteration.captured.get_probability_mass())}
    return _outcome(iteration, result, certificate,
                    f"Lower bound after {iteration.iterations} iterations"
                    f"{' (the cap, before reaching the threshold)' if stop.capped else ''}; mass "
                    f"{result.evidence.data['remaining']} is still inside the loop.")


register_loop_strategy(LoopStrategy(
    name="unroll",
    title="Unroll N iterations",
    group="bounds",
    outcome="lower bound",
    summary="A lower bound whose missing mass makes every query an interval; you provide N; the cost grows "
            "with N.",
    legacy_key="2",
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER),
              Delivers(Bound.EXACT, "no mass is left inside the loop, or the iteration reaches a fixed point")),
    description="Executes at most N iterations. Mass that is still inside the loop afterwards is "
                "reported as residual mass, which turns every query into a sound interval.",
    params=(ParamSpec("iterations", "int", "Iterations N", prompt="Specify a maximum iteration limit: ",
                      default=50, minimum=0, help="Maximal number of loop iterations."),),
    run=_strategy_unroll,
))

register_loop_strategy(LoopStrategy(
    name="mass_threshold",
    title="Iterate until mass captured",
    group="bounds",
    outcome="lower bound",
    summary="A lower bound that captures at least the given mass; you provide the mass, e.g. 0.99; may not "
            "stop if the loop rarely terminates.",
    legacy_key="3",
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER),
              Delivers(Bound.EXACT, "no mass is left inside the loop, or the iteration reaches a fixed point")),
    description="Iterates until the terminated (or conditioned-away) mass reaches the threshold. "
                "Does not terminate if the loop does not terminate with at least this probability.",
    params=(ParamSpec("threshold", "probability", "Threshold", prompt="Enter the probability threshold: ",
                      default="0.99", help="Probability mass to capture, e.g. 0.999 or 999/1000."),
            ParamSpec("max_iterations", "int", "Iteration cap", default=None, minimum=1, optional=True,
                      help="Optional safety cap on the number of iterations.")),
    run=_strategy_mass_threshold,
))
