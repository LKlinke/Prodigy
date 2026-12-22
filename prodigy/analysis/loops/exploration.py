"""
--------------------------
Exploring occupation times
--------------------------

The exploration mode ``explore-occupation-times`` (registered here like a strategy, and listed apart from them)
iterates the occupation-time step Ψ_G(H) = G + ⟦body⟧(⟨H⟩_guard) from 0 (the rule ``lower_bound_by_iteration``,
:mod:`prodigy.analysis.loops.rules.lower_bound_by_iteration`).
Its iterates H_N are not output distributions: the coefficient of a state σ in H_N is its occupation time within N
iterations, the expected number of times the loop head is reached in σ. Watching them grow with N helps to guess an
occupation invariant (the limit H = lim H_N), which ``check-occupation-invariant`` then checks exactly (#324). The
loop's result is the terminating part of H_N, a lower bound.

This module also turns some iterates into data for front ends (closed forms, a coefficient table per state) and
proposes a candidate (the generator :class:`RationalFunctionFit`). The candidate is only a guess: nothing here is a
result, and the loop's outcome does not depend on it. The mode has no candidate generator itself:
``lower_bound_by_iteration`` on Ψ for N steps, shown with the exploration.
"""
from __future__ import annotations

import functools
import itertools
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Type

import sympy

from prodigy.analysis.context import ProgramState, Scope
from prodigy.analysis.loops.api import (EXPLORATION, Bound, Candidate, CandidateKind, Delivers, LoopOutcome,
                                        LoopStrategy, LoopTask, ParamSpec, StrategyTexts)
from prodigy.analysis.loops.registry import register_loop_strategy
from prodigy.analysis.loops.rules.common import RuleOutcome, body_premise, missing_mass
from prodigy.analysis.loops.rules.lower_bound_by_iteration import (SOUND_BODIES, Hooks, OccupationTimes, iterate,
                                                                   lower_bound_by_iteration)
from prodigy.analysis.loops.rules.operators import exit_part
from prodigy.distribution.engine_text import parse_value
from prodigy.distribution.measure import function_of
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import Result
from prodigy.language import RealLitExpr
from prodigy.util.logger import log_setup

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.distribution import GeneratingFunction
    from prodigy.distribution.measure import Measure
    from prodigy.distribution.distribution import CommonDistributionsFactory

MAX_SAMPLES = 12
"""Iterates kept for the exploration (spread evenly over 1 … N, the last one always)."""

MAX_STATES = 30
"""Rows of the coefficient table."""

MAX_TERMS = 2000
"""Terms read from an iterate (an iterate of a loop whose input has infinite support has infinitely many)."""

MAX_CLOSED_FORM = 3000
"""Characters of a closed form that are kept."""

MAX_GUESS_SLICES = 8
"""Slices (values of the other variables) for which a univariate rational function is guessed."""

_EXPLORATION = "the exploration of occupation times"
"""What needs the closed forms of the iterates (:func:`~prodigy.distribution.measure.function_of`)."""

State = Tuple[int, ...]


def sample_points(iterations: int, limit: int = MAX_SAMPLES) -> List[int]:
    """The values of N whose iterates are kept: at most ``limit``, spread evenly over 1 … ``iterations``."""
    if iterations <= 0:
        return []
    if iterations <= limit:
        return list(range(1, iterations + 1))
    points = {1 + round(i * (iterations - 1) / (limit - 1)) for i in range(limit)}
    return sorted(points)


def coefficients(dist: "Measure", variables: Sequence[str], limit: int = MAX_TERMS
                 ) -> Tuple[Dict[State, str], bool]:
    """The coefficients of ``dist`` by state (values of ``variables`` in this order), and whether there were
    more than ``limit`` terms."""
    table: Dict[State, str] = {}
    complete = True
    for index, (prob, state) in enumerate(function_of(dist, _EXPLORATION)):
        if index >= limit:
            complete = False
            break
        if str(prob) in ("0", ""):
            continue
        key = tuple(int(state[v]) if v in state else 0 for v in variables)
        table[key] = str(prob)
    return table, not complete


def _parse(text: str) -> Optional[sympy.Expr]:
    try:
        return parse_value(text)
    except Exception:  # pylint: disable=broad-except
        return None


def _number(text: str) -> Optional[sympy.Expr]:
    value = _parse(text)
    return value if value is not None and value.is_Rational else None


def _float(text: str) -> Optional[float]:
    value = _parse(text)
    if value is None or not value.is_number:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extrapolate(last: Sequence[Dict[State, str]]) -> Dict[State, sympy.Expr]:
    """Estimates of lim H_N per state from the coefficients of three consecutive iterates (Aitken's Δ²
    process, which is exact for coefficients that converge like a + b·q^N); a coefficient that did not
    change is kept. Only rational coefficients; an empty dict if there are others."""
    parsed = [{state: _number(text) for state, text in table.items()} for table in last]
    if any(v is None for table in parsed for v in table.values()):
        return {}
    first, second, third = ({state: v for state, v in table.items() if v is not None} for table in parsed)
    zero = sympy.S(0)
    limits: Dict[State, sympy.Expr] = {}
    for state, x2 in third.items():
        x0, x1 = first.get(state, zero), second.get(state, zero)
        step, curvature = x2 - x1, (x2 - x1) - (x1 - x0)
        if step == 0 or curvature == 0 or x0 == 0:
            limits[state] = x2
        else:
            limits[state] = x2 - step ** 2 / curvature
    return limits


def rational_guess(table: Dict[State, Any], variables: Sequence[str]) -> Optional[sympy.Expr]:
    """A rational generating function that matches the coefficients in ``table``, or None.

    For one variable v at a time, the states are split into slices by the values of the other variables;
    for every slice, SymPy guesses a rational function of v from the coefficients along v (a short slice is
    taken as the polynomial it is). The guess is the sum of the slices, each times the monomial of its other
    values. Only rational coefficients are used. This is a heuristic; the guess has to be checked."""
    if not table or not variables:
        return None
    values = {state: value if isinstance(value, sympy.Basic) else _number(value) for state, value in table.items()}
    if any(value is None for value in values.values()):
        return None
    symbols = [sympy.Symbol(v) for v in variables]
    # variables with long slices first: they carry the structure
    order = sorted(range(len(variables)), key=lambda i: -max(state[i] for state in table))
    for axis in order:
        slices: Dict[State, Dict[int, sympy.Expr]] = {}
        for state, value in values.items():
            rest = state[:axis] + state[axis + 1:]
            slices.setdefault(rest, {})[state[axis]] = value
        if len(slices) > MAX_GUESS_SLICES:
            continue
        guess = _guess_slices(slices, axis, symbols)
        if guess is not None:
            return guess
    return None


def _guess_slices(slices: Dict[State, Dict[int, sympy.Expr]], axis: int, symbols: List[sympy.Symbol]
                  ) -> Optional[sympy.Expr]:
    # pylint: disable=import-outside-toplevel
    from sympy.concrete.guess import guess_generating_function_rational
    variable = symbols[axis]
    others = symbols[:axis] + symbols[axis + 1:]
    total = sympy.S(0)
    for rest, entries in slices.items():
        sequence = [entries.get(k, sympy.S(0)) for k in range(max(entries) + 1)]
        if len(sequence) > 6:
            # the coefficients near the frontier of H_N have not converged yet
            sequence = sequence[:max(6, -(-2 * len(sequence) // 3))]
        if len(sequence) <= 3:
            part = sum((c * variable ** k for k, c in enumerate(sequence)), sympy.S(0))
        else:
            part = guess_generating_function_rational(sequence, X=variable)
            if part is None:
                return None
        monomial = sympy.Mul(*(s ** e for s, e in zip(others, rest, strict=True)))
        total += monomial * part
    return sympy.factor(sympy.together(total))


def _closed_form(dist: "Measure") -> Tuple[str, bool]:
    text = str(function_of(dist, _EXPLORATION))
    return (text[:MAX_CLOSED_FORM], True) if len(text) > MAX_CLOSED_FORM else (text, False)


def _tables(iterates: Sequence[Tuple[int, "Measure"]], variables: List[str]
            ) -> Tuple[List[Dict[State, str]], bool]:
    """The coefficients of each kept iterate, and whether an iterate had more terms than were read."""
    tables = []
    truncated_terms = False
    for _, dist in iterates:
        table, more = coefficients(dist, variables)
        tables.append(table)
        truncated_terms = truncated_terms or more
    return tables, truncated_terms


def _rows(tables: List[Dict[State, str]], states: List[State], variables: List[str]) -> List[Dict[str, Any]]:
    """The coefficient table: per state, its value in each kept iterate."""
    # pylint: disable=import-outside-toplevel
    from prodigy.language.expression_allowlist import to_ppy
    rows = []
    for state in states[:MAX_STATES]:
        exact = [table.get(state, "0") for table in tables]
        rows.append({"state": dict(zip(variables, state, strict=True)),
                     "values": [to_ppy(v) for v in exact],
                     "floats": [_float(v) for v in exact]})
    return rows


def _forms(iterates: Sequence[Tuple[int, "Measure"]]) -> List[Dict[str, Any]]:
    """The closed form of each kept iterate (cut after :data:`MAX_CLOSED_FORM` characters)."""
    # pylint: disable=import-outside-toplevel
    from prodigy.language.expression_allowlist import to_ppy
    forms = []
    for (n, dist) in iterates:
        text, cut = _closed_form(dist)
        forms.append({"n": n, "closed_form": to_ppy(text), "truncated": cut})
    return forms


class RationalFunctionFit:
    """The candidate generator of the exploration: fits a rational function to the coefficients extrapolated from the
    last three iterates of the occupation times (or to the last table), and proposes it as an occupation invariant.
    Unlike the other generators it proposes from a run of ``explore-occupation-times``, not from the task; the user
    checks the candidate with ``check-occupation-invariant``. A guess is optional, so any failure proposes nothing."""

    def __init__(self, tables: List[Dict[State, str]], variables: List[str], last: Sequence["Measure"],
                 factory: Type["CommonDistributionsFactory"]):
        self.tables, self.variables, self.last, self.factory = tables, variables, last, factory

    def __iter__(self) -> Iterator[Candidate["GeneratingFunction"]]:
        # pylint: disable=import-outside-toplevel
        from prodigy.language.expression_allowlist import to_ppy
        try:
            consecutive = [coefficients(dist, self.variables)[0] for dist in self.last] if len(self.last) == 3 else []
            limits = extrapolate(consecutive) if consecutive else {}
            fit = rational_guess(limits or self.tables[-1], self.variables)
            if fit is None:
                return
            text = to_ppy(str(fit))
            value = self.factory.parse(text, *self.variables)
        except Exception:  # pylint: disable=broad-except  # a guess is optional
            return
        yield Candidate(CandidateKind.SUPERINVARIANT, value, text, type(self).__name__)


def _fit(tables: List[Dict[State, str]], variables: List[str], last: Sequence["Measure"],
         factory: Type["CommonDistributionsFactory"]) -> Optional[Dict[str, str]]:
    """The candidate of :class:`RationalFunctionFit` for front ends, or None."""
    guess = next(iter(RationalFunctionFit(tables, variables, last, factory)), None)
    return {"candidate": guess.text, "method": "rational_fit"} if guess is not None else None


def exploration(iterates: Sequence[Tuple[int, "Measure"]], variables: Sequence[str],
                last: Sequence["Measure"] = ()) -> Dict[str, Any]:
    """Data for front ends: the kept iterates (N, closed form), the coefficients of the first states per
    iterate, and a candidate occupation invariant (a rational fit, or None). ``last`` are the last three consecutive
    iterates, for extrapolating the coefficients to N → ∞."""
    variables = [str(v) for v in variables]
    tables, truncated_terms = _tables(iterates, variables)
    states = sorted(set(itertools.chain.from_iterable(tables)), key=lambda s: (sum(s), s))
    rows = _rows(tables, states, variables)
    factory = function_of(iterates[-1][1], _EXPLORATION).factory()
    forms = _forms(iterates)
    return {
        "variables": variables,
        "iterates": forms,
        "states": rows,
        "states_total": len(states),
        "terms_truncated": truncated_terms,
        "guess": None if truncated_terms else _fit(tables, variables, last, factory),
    }


# ------------------------------------------------------------------------------------------- the strategy
logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


class _Samples:
    """The iterates kept for the exploration (#324): H_N is no output distribution, but shows the occupation times,
    from which a user (or a rational fit) guesses an occupation invariant. ``recent`` are the last three."""

    def __init__(self, iterations: int, collect: bool):
        self.points = set(sample_points(iterations)) if collect else set()
        self.kept: List[Tuple[int, "Measure"]] = []
        self.recent: List["Measure"] = []

    def add(self, visits: OccupationTimes) -> None:
        if self.points:
            self.recent = (self.recent + [visits.current])[-3:]
            if visits.iterations in self.points:
                self.kept.append((visits.iterations, visits.current))


def _certificate(task: LoopTask, visits: OccupationTimes, remaining: Result, samples: _Samples) -> Dict[str, Any]:
    certificate: Dict[str, Any] = {"type": "explore-occupation-times", "iterations": visits.iterations,
                                   "remaining_mass": print_result(remaining).text,
                                   "occupation_times": str(visits.current)}
    if samples.kept:
        try:
            certificate["exploration"] = exploration(
                samples.kept, [str(v) for v in task.prog_info.program.variables.keys()], samples.recent)
        except Exception as exc:  # pylint: disable=broad-except  # the exploration is optional
            logger.debug("The exploration of the occupation times failed: %s", exc)
    return certificate


class _Steps:
    """The stopping policy of ``explore-occupation-times``: N steps."""

    def __init__(self, steps: int):
        self.steps = steps
        logger.debug("Compute %i iterations of the occupation-time step", steps)

    def __call__(self, visits: OccupationTimes) -> bool:
        return visits.iterations >= self.steps


class _Shown:
    """What ``explore-occupation-times`` shows while it iterates Ψ: the progress, the terminating part of each
    iterate with its guarantee in the step trace, and the iterates kept for the exploration."""

    def __init__(self, task: LoopTask, stop: _Steps):
        self.task, self.steps = task, stop.steps
        self.samples = _Samples(stop.steps, task.session.collect_details)

    def hooks(self, scope: Scope) -> Hooks[OccupationTimes]:
        """The hooks of the iteration inside the sub-analysis ``scope``."""
        task, loop = self.task, self.task.instruction

        def before_step(state: OccupationTimes) -> None:
            logger.debug("Iteration %i", state.iterations)
            task.progress(state.iterations + 1, self.steps)

        def after_step(state: OccupationTimes) -> None:
            # the terminating part of the iterate, a lower bound unless inner loops were over-approximated; the
            # mass not accounted for is what has not left the loop yet
            task.iterate(state.iterations, functools.partial(exit_part, state.current, loop.cond),
                         residual=lambda exit_dist: _remaining(task.distribution, exit_dist),
                         kind=Bound.LOWER if body_premise(scope.kind, SOUND_BODIES).proven else Bound.UNKNOWN)
            self.samples.add(state)

        return Hooks(before_step, after_step)


def _remaining(entered: "Measure", left: "Measure") -> Result:
    """The mass that entered the loop and has not left it yet
    (:func:`~prodigy.analysis.loops.rules.common.missing_mass`),
    ``∞`` if it cannot be computed (an unbounded residual keeps the lower bound sound)."""
    missing = missing_mass(entered, left)
    return missing if missing is not None else RealLitExpr.infinity()


@dataclass
class _Visited:
    """What ``lower_bound_by_iteration`` on Ψ gives the presentation: the last iterate, its terminating part, the mass
    not accounted for, the rule's result and the kept iterates."""
    visits: OccupationTimes
    result: "Measure"
    remaining: Result
    rule: RuleOutcome
    samples: _Samples
    steps: int


def _iterate_occupation_times(task: LoopTask, _: Iterable[Candidate[GeneratingFunction]], stop: _Steps,
                              shown: _Shown) -> _Visited:
    """N steps of the iteration on Ψ itself
    (:class:`~prodigy.analysis.loops.rules.lower_bound_by_iteration.OccupationTimes`), with the guarantee of the rule
    ``lower_bound_by_iteration``."""
    loop = task.instruction
    # the violation mass of the entry, zero by requires_unconditioned
    visits = OccupationTimes.zero(task.distribution, task.error_prob)
    with task.session.sub_analysis("occupation-time iteration") as scope:
        iterate(task.frame, loop, visits, stop, shown.hooks(scope))
    result = visits.terminated(loop)
    remaining = _remaining(task.distribution, result)
    return _Visited(visits, result, remaining, lower_bound_by_iteration(remaining, scope_kind=scope.kind),
                    shown.samples, stop.steps)


def _exploration_outcome(task: LoopTask, visited: _Visited) -> LoopOutcome:
    rule, remaining, max_iter = visited.rule, visited.remaining, visited.steps
    certificate = _certificate(task, visited.visits, remaining, visited.samples)
    if rule.guarantee.kind == Bound.UNKNOWN:
        messages = ["Loops inside the body were over-approximated; no guarantee."]
    elif rule.guarantee.kind == Bound.EXACT:
        messages = [f"Exact: all mass has left the loop within {max_iter} iterations."]
    else:
        messages = [f"Lower bound from {max_iter} iterations of the occupation-time step; mass "
                    f"{print_result(remaining).text} is not "
                    "accounted for. The iterates H_N are occupation times, not the output distribution."]
    return LoopOutcome(ProgramState(visited.result, task.error_prob), rule.guarantee, certificate=certificate,
                       messages=messages)


register_loop_strategy(LoopStrategy(
    name="explore-occupation-times",
    texts=StrategyTexts(
        title="Explore occupation times",
        description="Iterates the occupation-time step Ψ_G(H) = G + ⟦body⟧(⟨H⟩_guard) N times from 0. The "
                    "coefficient of a state in H_N is its occupation time within N iterations: the expected number "
                    "of times the loop head is reached in that state. The GUI shows how they grow with N and a "
                    "guessed occupation invariant to check with Check occupation invariant. The loop's result is "
                    "the terminating part of H_N, a lower bound (the mass that left the loop within N iterations).",
        summary="Shows the iterates H_N of the occupation times (not the output distribution) to help you guess an "
                "occupation invariant; you provide N; the result is only a lower bound.",
        outcome="exploration"),
    group=EXPLORATION,
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER), Delivers(Bound.EXACT, "no mass is left inside the loop")),
    params=(ParamSpec("iterations", "int", "Iterations N", prompt="Enter the number of iterations: ",
                      default=50, minimum=0, help="Number of applications of the occupation-time step."),),
    rule=_iterate_occupation_times,
    stop=lambda task: _Steps(task.param("iterations")),
    during=_Shown,
    outcome=_exploration_outcome,
    requires_unconditioned=True,
))
