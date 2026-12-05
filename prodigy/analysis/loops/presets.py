"""
Loop strategies as presets (``docs/source/loop-rules.md`` §1, §5): each built-in strategy is a combination of

* a **candidate source** (:data:`Source`), which only proposes candidates: the user's parameter (:func:`user`), the
  template synthesis (``exact/strategies.templates``), a language model (``ai.LanguageModel``) and the
  extrapolation of the occupation times (``exploration.extrapolation``); the LP source of ``evt_sandwich`` follows with
  rule PR 3 of #552;
* a **proof rule** of :mod:`prodigy.analysis.loops.rules`, applied to the candidates (or, for
  ``lower_bound_by_iteration``, to none), which alone decides the guarantee;
* a **stopping policy**, built from the strategy's parameters: N steps, a captured mass, the candidate the session
  chooses, the number of attempts;
* a **presentation**: what is shown while the rule runs (progress, the iterates of the step trace) and the outcome
  (certificate, messages).

:class:`Preset` puts the four together; the strategies register ``Preset.run`` under their names
(:mod:`prodigy.analysis.loops.builtin`), so the CLI, ``prodigy analyze --loop`` and the GUI list the same strategies
as before. ``ai_invariant`` is a preset over presets (its rule runs the preset of the chosen form on each candidate),
and ``auto`` a sequence of presets with an acceptance condition; ``evt_sandwich`` becomes a preset with rule PR 3.

The matrix:

==================== ============== =================================== ===================== =========================
strategy             source         rule                                stopping              presentation
==================== ============== =================================== ===================== =========================
``unroll``           –              ``lower_bound_by_iteration``,       N steps               iterates in the trace
                                    exit part
``mass_threshold``   –              ``lower_bound_by_iteration``,       captured mass, cap    iterates, progress in %
                                    exit part
``evt_iterate``      –              ``lower_bound_by_iteration`` on Ψ   N steps               iterates, exploration
``invariant``        user (program) ``upper_bound_by_second_order_``    the one candidate     constraints, witness
                                    ``superinvariant``
``evt_invariant``    user (GF)      the pair on a fixed point           the one candidate     certificate
``evt_synthesis``    templates      the pair on a fixed point           the chosen candidate  all candidates
``evt_subinvariant`` user (GF)      ``lower_bound_by_finite_``          the one candidate     certificate
                                    ``subinvariant``
``ai_invariant``     language model the preset of the form              attempts, first final per-attempt history
==================== ============== =================================== ===================== =========================

The pair on a fixed point is ``upper_bound_by_superinvariant`` and ``lower_bound_by_finite_subinvariant`` on the same
candidate (:mod:`prodigy.analysis.loops.invariants.exact.fixed_point`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, Iterator, Optional, TypeVar

from prodigy.analysis.loops.api import LoopOutcome, LoopTask
from prodigy.analysis.loops.rules.common import require_unconditioned

__all__ = ["Candidate", "EXTRAPOLATION", "INVARIANT", "LANGUAGE_MODEL", "PROGRAM", "Preset", "Presentation", "Source",
           "SUBINVARIANT", "TEMPLATES", "USER", "one", "only", "user"]

# what a candidate is
INVARIANT = "invariant"
"""An occupation invariant, a generating function I with I = Ψ(I) (or I ⪰ Ψ(I)), Ψ the occupation-time step."""
SUBINVARIANT = "subinvariant"
"""A finite occupation subinvariant ν ⪯ Ψ(ν)."""
PROGRAM = "program"
"""A second-order superinvariant: a loop-free program I with Φ(I) ≡ I, Φ the second-order step."""

# where a candidate comes from
USER = "user"
TEMPLATES = "templates"
LANGUAGE_MODEL = "language model"
EXTRAPOLATION = "extrapolation"


@dataclass(frozen=True)
class Candidate:
    """A candidate for a proof rule, as its source proposes it: nothing about it is proven."""

    kind: str
    """:data:`INVARIANT`, :data:`SUBINVARIANT` or :data:`PROGRAM`."""
    value: Any
    """The candidate as the source gives it: the text of a generating function or a program, or a distribution."""
    origin: str
    """:data:`USER`, :data:`TEMPLATES`, :data:`LANGUAGE_MODEL` or :data:`EXTRAPOLATION`."""
    nonnegative: Optional[bool] = None
    """What the source found about its coefficients (the templates' positivity rule); the rule decides again."""
    scope_kind: Optional[str] = None
    """The guarantee with which the source analysed the loop body while proposing the candidate (the template source
    proves the fixed-point equation of each candidate, the rule takes that proof over); ``None`` if it did not."""


Source = Callable[[LoopTask, Any], Iterator[Candidate]]
"""A candidate source: proposes candidates for the task's loop under the preset's stopping policy (e.g. at most as
many as the attempts allow), lazily (a source may ask a model or run a solver per candidate)."""


def user(param: str, kind: str) -> Source:
    """The source that proposes the strategy parameter ``param``, as the user gave it."""

    def source(task: LoopTask, _: object) -> Iterator[Candidate]:
        yield Candidate(kind, task.param(param), USER)

    return source


S = TypeVar("S")
"""The stopping policy of a preset."""
A = TypeVar("A")
"""What the rule gives the presentation."""


@dataclass(frozen=True)
class Presentation(Generic[S, A]):
    """What a preset shows: ``during`` makes what is shown while the rule runs (e.g. the
    :class:`~prodigy.analysis.loops.rules.lower_bound_by_iteration.Hooks` of an iteration) for the stopping policy,
    ``outcome`` turns what the rule gives into the loop's outcome (certificate, messages)."""

    outcome: Callable[[LoopTask, A], LoopOutcome]
    during: Optional[Callable[[LoopTask, S], Any]] = None


@dataclass(frozen=True)
class Preset(Generic[S, A]):
    """A loop strategy as a candidate source, a proof rule, a stopping policy and a presentation (module docstring).

    ``rule(task, candidates, stop, shown)`` applies the proof rule to the candidates of ``source`` (none if the
    preset has no source) under the stopping policy ``stop(task)``, which the source gets as well; ``shown`` is what
    ``present.during`` makes for it (``None`` without one). Only the rule decides the guarantee; the presentation
    only shows it."""

    source: Optional[Callable[[LoopTask, S], Iterator[Candidate]]]
    rule: Callable[[LoopTask, Iterator[Candidate], S, Any], A]
    stop: Callable[[LoopTask], S]
    present: Presentation[S, A]

    def run(self, task: LoopTask) -> LoopOutcome:
        """The strategy: the rule on the source's candidates, presented. A strategy registered with
        ``requires_unconditioned`` refuses a violation mass on entry first, before it asks for its parameters."""
        if task.strategy.requires_unconditioned:
            require_unconditioned(task)
        stop = self.stop(task)
        shown = self.present.during(task, stop) if self.present.during is not None else None
        candidates = self.source(task, stop) if self.source is not None else iter(())
        return self.present.outcome(task, self.rule(task, candidates, stop, shown))


def one(_: LoopTask) -> None:
    """The stopping policy of a source with one candidate: the rule runs on it."""
    return None


def only(candidates: Iterator[Candidate]) -> Candidate:
    """The one candidate of a source that proposes exactly one (:func:`user`)."""
    return next(candidates)
