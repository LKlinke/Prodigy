"""
The strategy ``iterate``: the rule ``lower_bound_by_iteration``
(:mod:`prodigy.analysis.loops.rules.lower_bound_by_iteration`) in exit-part form, without a candidate generator, for
at most N iterations; the option ``threshold`` stops earlier once that mass is captured (``iterations=unlimited``:
only the threshold stops it). It gives a lower bound; exact if no mass is left inside the loop or an iteration
reaches a fixed point (#508), where it stops early.
"""
from __future__ import annotations

import dataclasses
import logging
from fractions import Fraction
from dataclasses import dataclass
from typing import Any, Callable, Dict, Generic, Iterable, List, Optional, TypeVar, Union

from prodigy.analysis.context import ProgramState
from prodigy.analysis.loops.api import (Bound, Candidate, Delivers, LoopOutcome, LoopStrategy, LoopTask, MenuEntry,
                                        ParamSpec, StrategyTexts)
from prodigy.analysis.loops.registry import register_loop_strategy
from prodigy.analysis.loops.rules.common import RuleOutcome
from prodigy.analysis.loops.rules.lower_bound_by_iteration import Hooks, Iteration, iterate_to_lower_bound
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.distribution import NonFiniteMarginalError
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import NotRepresentable
from prodigy.language.normal_form import constant_value
from prodigy.util.logger import log_setup


logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)

P = TypeVar("P", bound=Callable[[Iteration], bool])
"""A stopping policy of the iteration."""


@dataclass
class _Iterated(Generic[P]):
    """What the rule ``lower_bound_by_iteration`` in exit-part form gives the presentation: the iteration, the rule's
    result and the stopping policy it ran under."""
    iteration: Iteration
    result: RuleOutcome
    stop: P


def _iterated(task: LoopTask, _: Iterable[Candidate[GeneratingFunction]], stop: P,
              hooks: Hooks[Iteration]) -> _Iterated[P]:
    """The rule ``lower_bound_by_iteration`` in exit-part form (no candidate) until the stopping policy ``stop`` says
    so."""
    iteration = Iteration.start(task.instruction, task.state)
    task.iterate(0, iteration.terminated, inside=iteration.inside)
    return _Iterated(iteration, iterate_to_lower_bound(task.frame, task.instruction, iteration, stop, hooks), stop)


def _outcome(iterated: _Iterated[Any], certificate: Dict[str, Any], lower: str) -> LoopOutcome:
    """The outcome of an iteration: the terminated part with the guarantee of ``lower_bound_by_iteration``; ``lower`` is
    the message of a lower bound."""
    iteration, result = iterated.iteration, iterated.result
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
    """The stopping policy of ``iterate`` without a threshold: N steps."""

    def __init__(self, steps: int):
        self.steps = steps
        logger.debug("Compute %i iterations", steps)

    def __call__(self, iteration: Iteration) -> bool:
        return iteration.iterations >= self.steps


def _steps_shown(task: LoopTask, stop: _Steps) -> Hooks[Iteration]:
    """``iterate`` without a threshold shows its progress before each step and each iterate after it."""
    return Hooks(before_step=lambda it: task.progress(it.iterations + 1, stop.steps),
                 after_step=lambda it: task.iterate(it.iterations, it.terminated, inside=it.inside))


def _steps_outcome(task: LoopTask, iterated: _Iterated[_Steps]) -> LoopOutcome:
    del task
    max_iter, remaining = iterated.stop.steps, iterated.result.values["remaining"]
    return _outcome(iterated,
                    {"type": "iterate", "iterations": max_iter, "iterations_done": iterated.iteration.iterations},
                    f"Lower bound after {max_iter} iterations; mass {remaining} is still inside the loop.")


def _captured(iteration: Iteration) -> Optional[Fraction]:
    """The mass that has left the loop or was conditioned away, or ``None`` if it is not finite (the infinite-mass
    test distribution of the second-order check, #403)."""
    try:
        mass = iteration.captured.mass()
    except NonFiniteMarginalError:
        return None
    value = None if isinstance(mass, NotRepresentable) else constant_value(mass)
    if value is None:
        raise ValueError(f"The captured mass {print_result(mass).text} is not a number.")
    return value


class _Threshold:
    """The stopping policy of ``iterate`` with a threshold: the captured mass reaches the threshold (an infinite one
    does), or the cap of N iterations is reached."""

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
    """``iterate`` with a threshold shows each iterate and the captured share of the threshold after each step."""

    def after_step(it: Iteration) -> None:
        task.iterate(it.iterations, it.terminated, inside=it.inside)
        task.progress(stop.percent(it), 100, f"{it.iterations} iterations")

    return Hooks(before_step=lambda it: logger.info("Collected %f of the desired mass",
                                                    float((stop.captured or 0) / stop.threshold) * 100),
                 after_step=after_step)


def _threshold_outcome(task: LoopTask, iterated: _Iterated[_Threshold]) -> LoopOutcome:
    del task
    iteration, stop = iterated.iteration, iterated.stop
    certificate: Dict[str, Any] = {"type": "iterate", "threshold": str(stop.threshold),
                                   "iterations": iteration.iterations,
                                   "captured_mass": print_result(iteration.captured.mass()).text}
    return _outcome(iterated, certificate,
                    f"Lower bound after {iteration.iterations} iterations"
                    f"{' (the cap, before reaching the threshold)' if stop.capped else ''}; mass "
                    f"{iterated.result.values['remaining']} is still inside the loop.")


_THRESHOLD = ParamSpec("threshold", "probability", "Threshold", prompt="Enter the probability threshold: ",
                       default=None, optional=True,
                       help="Stop once this probability mass has left the loop (or was conditioned away), e.g. 0.999 "
                            "or 999/1000; 0.99 if empty and the iterations are unlimited.")

_THRESHOLD_ASKED = dataclasses.replace(_THRESHOLD, default="0.99", optional=False)
"""The threshold, asked for when the iterations are ``unlimited`` (the default of the former ``mass_threshold``)."""


def _stop(task: LoopTask) -> Union[_Steps, _Threshold]:
    """The stopping policy of ``iterate``: N steps, or with a threshold the captured mass, capped at N steps if N is
    not ``unlimited``. Without a limit the threshold is needed: it is asked for (by default 0.99)."""
    iterations: Optional[int] = task.param("iterations")
    threshold: Optional[str] = task.param("threshold")
    if threshold is None and iterations is None:
        threshold = task.session.ask_param(task, _THRESHOLD_ASKED)
    if threshold is None:
        assert iterations is not None
        return _Steps(iterations)
    return _Threshold(Fraction(threshold), iterations)


def _shown(task: LoopTask, stop: Union[_Steps, _Threshold]) -> Hooks[Iteration]:
    return _steps_shown(task, stop) if isinstance(stop, _Steps) else _threshold_shown(task, stop)


def _iterate_outcome(task: LoopTask, iterated: _Iterated[Any]) -> LoopOutcome:
    if isinstance(iterated.stop, _Steps):
        return _steps_outcome(task, iterated)
    return _threshold_outcome(task, iterated)


register_loop_strategy(LoopStrategy(
    name="iterate",
    texts=StrategyTexts(
        title="Iterate",
        description="Executes at most N iterations; with a threshold it stops earlier, once the terminated (or "
                    "conditioned-away) mass reaches it. Mass that is still inside the loop afterwards is reported "
                    "as residual mass, which turns every query into a sound interval. With iterations=unlimited "
                    "only the threshold stops it, which does not happen if the loop terminates with a smaller "
                    "probability.",
        summary="A lower bound whose missing mass makes every query an interval; you provide N, and optionally "
                "the mass that stops it earlier; the cost grows with N.",
        outcome="lower bound"),
    group="lower_bound",
    menu=(MenuEntry(text="Iterate N times: A lower bound whose missing mass makes every query an interval; "
                              "you provide N; the cost grows with N."),
          MenuEntry(params=(("iterations", "unlimited"),),
                    text="Iterate until mass captured: A lower bound that captures at least the given mass; you "
                         "provide the mass, e.g. 0.99; may not stop if the loop rarely terminates.")),
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER),
              Delivers(Bound.EXACT, "no mass is left inside the loop, or the iteration reaches a fixed point")),
    params=(ParamSpec("iterations", "int", "Iterations N", prompt="Specify a maximum iteration limit: ",
                      default=50, minimum=0, unlimited=True,
                      help="Maximal number of loop iterations, or unlimited (with a threshold)."),
            _THRESHOLD),
    rule=_iterated,
    stop=_stop,
    during=_shown,
    outcome=_iterate_outcome,
))
