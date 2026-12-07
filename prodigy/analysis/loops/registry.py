"""
The registry of loop strategies.

Strategies register by name at import time (:func:`register_loop_strategy`); the built-in ones are registered by
:mod:`prodigy.analysis.loops.builtin`. The CLI menu, the JSON API and the GUI list them (:func:`loop_strategies`,
:func:`strategy_groups`, :func:`exploration_modes`); :func:`strategies_for` finds the strategies that can give a
guarantee.

The strategy names of v0.6 were removed in v0.7.0 without aliases (#572, decided: no deprecation period): an old
name is an unknown strategy, and the error lists the known ones.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from prodigy.analysis.loops.api import LoopDecision, LoopStrategy, MenuEntry

__all__ = ["STRATEGY_GROUPS", "exploration_modes", "get_loop_strategy", "loop_strategies", "menu_entries",
           "register_loop_strategy", "strategies_for", "strategy_groups"]


STRATEGY_GROUPS: Tuple[Tuple[str, str, str], ...] = (
    ("upper_bound", "Upper bound",
     "Prove that the loop's output lies below the result, with an invariant; exact as well if the invariant has "
     "finite mass."),
    ("lower_bound", "Lower bound",
     "Sound lower bounds without proving termination: the missing mass turns every query into an interval."),
    ("two_sided_bound", "Two-sided bound", "Lower and upper bounds at once: every query becomes an interval."),
    ("exact", "Exact", "A result that is guaranteed to be exact: a two-sided bound whose interval is a point."),
    ("other", "More", "Strategies registered by extensions."),
)
"""The groups of loop strategies, in menu order: (key, title, one sentence). The group of a strategy is the result
that is guaranteed if it succeeds. ``auto`` has no group, and the exploration mode is listed apart."""


def strategy_groups() -> List[Tuple[str, str, str, List[LoopStrategy]]]:
    """The non-empty groups with their strategies, in menu order (within a group in the order of
    :func:`loop_strategies`); strategies with an unknown group go to ``other``. ``auto`` (no group) and the
    exploration modes are not in a group."""
    known = {key for key, _, _ in STRATEGY_GROUPS}
    strategies = [s for s in loop_strategies() if s.group is not None and not s.is_exploration]
    groups = []
    for key, title, text in STRATEGY_GROUPS:
        members = [s for s in strategies if (s.group if s.group in known else "other") == key]
        if members:
            groups.append((key, title, text, members))
    return groups


def exploration_modes() -> List[LoopStrategy]:
    """The exploration modes (``explore_occupation_times``), which the front ends list apart from the strategies."""
    return [s for s in loop_strategies() if s.is_exploration]


_REGISTRY: Dict[str, LoopStrategy[Any, Any]] = {}


def register_loop_strategy(strategy: LoopStrategy[Any, Any], *, replace: bool = False) -> LoopStrategy[Any, Any]:
    """Makes ``strategy`` available to the CLI menu, the JSON API and the web GUI."""
    if strategy.name in _REGISTRY and not replace:
        raise ValueError(f"A loop strategy named {strategy.name!r} is already registered")
    _REGISTRY[strategy.name] = strategy
    return strategy


def _menu_key(strategy: LoopStrategy[Any, Any]) -> int:
    """``auto`` first, then the groups in the order of :data:`STRATEGY_GROUPS` (an unknown group as ``other``), the
    exploration modes last; within a group the order of registration (the sort is stable)."""
    if strategy.is_exploration:
        return len(STRATEGY_GROUPS) + 1
    if strategy.group is None:
        return 0
    keys = [key for key, _, _ in STRATEGY_GROUPS]
    return 1 + keys.index(strategy.group if strategy.group in keys else "other")


def loop_strategies() -> List[LoopStrategy[Any, Any]]:
    """All registered strategies and exploration modes, in menu order (:func:`_menu_key`). The built-in ones are
    registered by :mod:`prodigy.analysis.loops.builtin` (imported by the session and the front-end module
    :mod:`prodigy.analysis.loop_strategies`)."""
    return sorted(_REGISTRY.values(), key=_menu_key)


def menu_entries() -> List[Tuple[str, LoopStrategy[Any, Any], LoopDecision, str]]:
    """The entries of the interactive CLI menu: (key, strategy, the decision it makes, its text), numbered from 1 in
    the order of :func:`loop_strategies`; a strategy has one entry unless it declares several
    (:attr:`~prodigy.analysis.loops.api.LoopStrategy.menu`)."""
    entries: List[Tuple[str, LoopStrategy[Any, Any], LoopDecision, str]] = []
    for strategy in loop_strategies():
        for entry in strategy.menu or (MenuEntry(),):
            entries.append((str(len(entries) + 1), strategy, LoopDecision(strategy.name, dict(entry.params)),
                            entry.text or strategy.menu_line))
    return entries


def get_loop_strategy(name: str) -> LoopStrategy[Any, Any]:
    """The registered strategy ``name``; raises :class:`KeyError` naming the known ones."""
    if name in _REGISTRY:
        return _REGISTRY[name]
    known = ", ".join(s.name for s in loop_strategies())
    raise KeyError(f"Unknown loop strategy {name!r}. Known strategies: {known}")


def strategies_for(goal: str) -> List[LoopStrategy[Any, Any]]:
    """The strategies that can give the guarantee ``goal`` (one of :class:`~prodigy.analysis.loops.api.Bound`),
    unconditionally or under their declared condition (:attr:`~prodigy.analysis.loops.api.LoopStrategy.guarantees`),
    in the order of :func:`loop_strategies` (the cheapest first among the built-in ones); exploration modes are not
    strategies."""
    return [strategy for strategy in loop_strategies()
            if not strategy.is_exploration and any(given.bound == goal for given in strategy.guarantees)]
