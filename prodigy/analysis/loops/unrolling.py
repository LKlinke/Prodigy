"""
The strategies that unroll a loop: ``unroll`` (N iterations) and ``mass_threshold`` (until the captured mass reaches a
threshold): the rule ``lower_bound_by_iteration`` (:mod:`prodigy.analysis.loops.rules.lower_bound_by_iteration`) in
exit-part form with two stopping policies, as presets without a candidate source
(:mod:`prodigy.analysis.loops.presets`). Both give a lower bound; exact if no mass is left inside the loop or an
iteration reaches a fixed point (#508), where they stop early.
"""
from __future__ import annotations

import logging
from fractions import Fraction
from dataclasses import dataclass
from typing import Any, Callable, Dict, Generic, Iterator, List, Optional, TypeVar

from prodigy.analysis.context import ProgramState
from prodigy.analysis.loops.api import Bound, Delivers, LoopOutcome, LoopStrategy, LoopTask, ParamSpec, StrategyTexts
from prodigy.analysis.loops.presets import Candidate, Preset, Presentation
from prodigy.analysis.loops.registry import register_loop_strategy
from prodigy.analysis.loops.rules.common import RuleOutcome
from prodigy.analysis.loops.rules.lower_bound_by_iteration import Hooks, Iteration, iterate_to_lower_bound
from prodigy.distribution.distribution import NonFiniteMarginalError
from prodigy.util.logger import log_setup


logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)

P = TypeVar("P", bound=Callable[[Iteration], bool])
"""A stopping policy of the unrolling."""


@dataclass
class _Unrolled(Generic[P]):
    """What the rule ``lower_bound_by_iteration`` in exit-part form gives the presentation: the iteration, the rule's
    result and the stopping policy it ran under."""
    iteration: Iteration
    result: RuleOutcome
    stop: P


def _unrolled(task: LoopTask, _: Iterator[Candidate], stop: P, hooks: Hooks[Iteration]) -> _Unrolled[P]:
    """The rule ``lower_bound_by_iteration`` in exit-part form (no candidate) until the stopping policy ``stop`` says
    so."""
    iteration = Iteration.start(task.instruction, task.state)
    task.iterate(0, iteration.terminated, inside=iteration.inside)
    return _Unrolled(iteration, iterate_to_lower_bound(task.frame, task.instruction, iteration, stop, hooks), stop)


def _outcome(unrolled: _Unrolled[Any], certificate: Dict[str, Any], lower: str) -> LoopOutcome:
    """The outcome of an unrolling: the terminated part with the guarantee of ``lower_bound_by_iteration``; ``lower`` is
    the message of a lower bound."""
    iteration, result = unrolled.iteration, unrolled.result
    remaining = result.values["remaining"]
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


class _Steps:
    """The stopping policy of ``unroll``: N steps."""

    def __init__(self, steps: int):
        self.steps = steps
        logger.debug("Compute %i iterations", steps)

    def __call__(self, iteration: Iteration) -> bool:
        return iteration.iterations >= self.steps


def _unroll_shown(task: LoopTask, stop: _Steps) -> Hooks[Iteration]:
    """``unroll`` shows its progress before each step and each iterate after it."""
    return Hooks(before_step=lambda it: task.progress(it.iterations + 1, stop.steps),
                 after_step=lambda it: task.iterate(it.iterations, it.terminated, inside=it.inside))


def _unroll_outcome(task: LoopTask, unrolled: _Unrolled[_Steps]) -> LoopOutcome:
    del task
    max_iter, remaining = unrolled.stop.steps, unrolled.result.values["remaining"]
    return _outcome(unrolled,
                    {"type": "unrolling", "iterations": max_iter, "iterations_done": unrolled.iteration.iterations},
                    f"Lower bound after {max_iter} iterations; mass {remaining} is still inside the loop.")


UNROLL: Preset[_Steps, _Unrolled[_Steps]] = Preset(
    source=None, rule=_unrolled, stop=lambda task: _Steps(task.param("iterations")),
    present=Presentation(_unroll_outcome, _unroll_shown))
"""``unroll``: at most N steps of ``lower_bound_by_iteration`` in exit-part form. It stops early, exactly, when no mass
is left inside the loop, or when an iteration reaches a fixed point; otherwise the mass still inside the loop is the
residual of a lower bound."""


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


def _threshold_shown(task: LoopTask, stop: _Threshold) -> Hooks[Iteration]:
    """``mass_threshold`` shows each iterate and the captured share of the threshold after each step."""

    def after_step(it: Iteration) -> None:
        task.iterate(it.iterations, it.terminated, inside=it.inside)
        task.progress(stop.percent(it), 100, f"{it.iterations} iterations")

    return Hooks(before_step=lambda it: logger.info("Collected %f of the desired mass",
                                                    float((stop.captured or 0) / stop.threshold) * 100),
                 after_step=after_step)


def _threshold_outcome(task: LoopTask, unrolled: _Unrolled[_Threshold]) -> LoopOutcome:
    del task
    iteration, stop = unrolled.iteration, unrolled.stop
    certificate: Dict[str, Any] = {"type": "mass_threshold", "threshold": str(stop.threshold),
                                   "iterations": iteration.iterations,
                                   "captured_mass": str(iteration.captured.get_probability_mass())}
    return _outcome(unrolled, certificate,
                    f"Lower bound after {iteration.iterations} iterations"
                    f"{' (the cap, before reaching the threshold)' if stop.capped else ''}; mass "
                    f"{unrolled.result.values['remaining']} is still inside the loop.")


MASS_THRESHOLD: Preset[_Threshold, _Unrolled[_Threshold]] = Preset(
    source=None, rule=_unrolled,
    stop=lambda task: _Threshold(Fraction(task.param("threshold")), task.param("max_iterations")),
    present=Presentation(_threshold_outcome, _threshold_shown))
"""``mass_threshold``: ``lower_bound_by_iteration`` in exit-part form until the terminated and violated mass reaches the
threshold (or the cap). Like ``unroll``, it stops early, exactly, when no mass is left inside the loop or an iteration
reaches a fixed point, also if the threshold is never reached then (#508)."""


register_loop_strategy(LoopStrategy(
    name="unroll",
    texts=StrategyTexts(
        title="Unroll N iterations",
        description="Executes at most N iterations. Mass that is still inside the loop afterwards is "
                    "reported as residual mass, which turns every query into a sound interval.",
        summary="A lower bound whose missing mass makes every query an interval; you provide N; the cost grows "
                "with N.",
        outcome="lower bound"),
    group="bounds",
    legacy_key="2",
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER),
              Delivers(Bound.EXACT, "no mass is left inside the loop, or the iteration reaches a fixed point")),
    params=(ParamSpec("iterations", "int", "Iterations N", prompt="Specify a maximum iteration limit: ",
                      default=50, minimum=0, help="Maximal number of loop iterations."),),
    run=UNROLL.run,
))

register_loop_strategy(LoopStrategy(
    name="mass_threshold",
    texts=StrategyTexts(
        title="Iterate until mass captured",
        description="Iterates until the terminated (or conditioned-away) mass reaches the threshold. "
                    "Does not terminate if the loop does not terminate with at least this probability.",
        summary="A lower bound that captures at least the given mass; you provide the mass, e.g. 0.99; may not "
                "stop if the loop rarely terminates.",
        outcome="lower bound"),
    group="bounds",
    legacy_key="3",
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER),
              Delivers(Bound.EXACT, "no mass is left inside the loop, or the iteration reaches a fixed point")),
    params=(ParamSpec("threshold", "probability", "Threshold", prompt="Enter the probability threshold: ",
                      default="0.99", help="Probability mass to capture, e.g. 0.999 or 999/1000."),
            ParamSpec("max_iterations", "int", "Iteration cap", default=None, minimum=1, optional=True,
                      help="Optional safety cap on the number of iterations.")),
    run=MASS_THRESHOLD.run,
))
