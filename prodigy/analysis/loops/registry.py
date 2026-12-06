"""
The registry of loop strategies.

Strategies register by name at import time (:func:`register_loop_strategy`); the built-in ones are registered by
:mod:`prodigy.analysis.loops.builtin`. The CLI menu, the JSON API and the GUI list them (:func:`loop_strategies`,
:func:`strategy_groups`, :func:`exploration_modes`); :func:`strategies_for` finds the strategies that can give a
guarantee.

The old names of the strategies (v0.6) are deprecated aliases until v0.8.0: :data:`STRATEGY_ALIASES` is the one
table of them, and :func:`resolve_decision` turns an old decision into the new one where decisions are read (the
CLI's ``--loop`` and ``--decisions``, the catalog, the interactive CLI, the GUI's requests; the GUI also maps the
setups it saved through the same table, which ``/api/meta`` sends).
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Tuple

from prodigy.analysis.loops.api import EXPLORATION, LoopDecision, LoopStrategy

__all__ = ["STRATEGY_ALIASES", "STRATEGY_GROUPS", "exploration_modes", "get_loop_strategy", "loop_strategies",
           "menu_entries", "register_loop_strategy", "resolve_decision", "strategies_for", "strategy_groups"]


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


STRATEGY_ALIASES: Tuple[Dict[str, Any], ...] = (
    {"old": "invariant", "new": "check_program_equivalence"},
    {"old": "evt_invariant", "new": "check_occupation_invariant"},
    {"old": "evt_synthesis", "new": "rational_function_enumeration"},
    {"old": "ai_invariant", "when": {"form": "evt_subinvariant"}, "new": "ask_language_model_for_subinvariant",
     "drop": ["form"]},
    {"old": "ai_invariant", "new": "ask_language_model_for_superinvariant", "drop": ["form"]},
    {"old": "unroll", "new": "iterate"},
    {"old": "mass_threshold", "new": "iterate", "rename": {"max_iterations": "iterations"},
     "default": {"iterations": "unlimited"}},
    {"old": "evt_subinvariant", "new": "check_finite_occupation_subinvariant"},
    {"old": "evt_sandwich", "new": "linear_program_search"},
    {"old": "evt_iterate", "new": "explore_occupation_times"},
)
"""The deprecated strategy names of v0.6 (until v0.8.0), as data that ``/api/meta`` sends to the GUI: a row maps the
decision ``old`` (if its parameters match ``when``) to ``new``, renaming the parameters of ``rename``, dropping those
of ``drop`` and adding those of ``default`` that are missing. The first matching row applies."""


def _matches(row: Mapping[str, Any], params: Mapping[str, Any]) -> bool:
    return all(str(params.get(key, "")).strip() == value for key, value in row.get("when", {}).items())


def resolve_decision(decision: LoopDecision) -> LoopDecision:
    """``decision`` under the new strategy names: an old name of :data:`STRATEGY_ALIASES` becomes the new decision
    with the same meaning, with a ``DeprecationWarning`` that names the new spelling; any other decision is returned
    as it is."""
    for row in STRATEGY_ALIASES:
        if row["old"] != decision.strategy or not _matches(row, decision.params):
            continue
        params: Dict[str, Any] = {}
        for key, value in decision.params.items():
            if key not in row.get("drop", ()):
                params[row.get("rename", {}).get(key, key)] = value
        for key, value in row.get("default", {}).items():
            params.setdefault(key, value)
        resolved = LoopDecision(row["new"], params)
        warnings.warn(f"The loop strategy {decision.strategy!r} was renamed in v0.7.0; the old name is removed in "
                      f"v0.8.0. Use {resolved.spec()}", DeprecationWarning, stacklevel=2)
        return resolved
    return decision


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
    """Makes ``strategy`` available to the CLI menu, the JSON API and the web GUI. A name that is a deprecated alias
    of :data:`STRATEGY_ALIASES` is refused, since decisions with it mean the new strategy."""
    if strategy.name in _REGISTRY and not replace:
        raise ValueError(f"A loop strategy named {strategy.name!r} is already registered")
    if any(row["old"] == strategy.name for row in STRATEGY_ALIASES):
        raise ValueError(f"{strategy.name!r} is a deprecated name of a built-in loop strategy")
    _REGISTRY[strategy.name] = strategy
    return strategy


def _menu_key(strategy: LoopStrategy[Any, Any]) -> Tuple[int, int, str]:
    keys = [int(entry.key) for entry in strategy.menu if entry.key.isdigit()]
    return (0, min(keys), "") if keys else (1, 0, strategy.name)


def loop_strategies() -> List[LoopStrategy[Any, Any]]:
    """All registered strategies and exploration modes, in the order of the historic menu first. The built-in ones
    are registered by :mod:`prodigy.analysis.loops.builtin` (imported by the session and the front-end module
    :mod:`prodigy.analysis.loop_strategies`)."""
    return sorted(_REGISTRY.values(), key=_menu_key)


def menu_entries() -> List[Tuple[str, LoopStrategy[Any, Any], LoopDecision, str]]:
    """The entries of the interactive CLI menu: (key, strategy, the decision it makes, its text). The keys of the
    historic menu stay; a strategy without one gets the next free key, in the order of :func:`loop_strategies`."""
    taken = [int(entry.key) for s in _REGISTRY.values() for entry in s.menu if entry.key.isdigit()]
    extra = max(taken, default=0) + 1
    entries = []
    for strategy in loop_strategies():
        if not strategy.menu:
            entries.append((str(extra), strategy, LoopDecision(strategy.name), strategy.menu_line))
            extra += 1
        for entry in strategy.menu:
            entries.append((entry.key, strategy, LoopDecision(strategy.name, dict(entry.params)),
                            entry.text or strategy.menu_line))
    return sorted(entries, key=lambda item: (not item[0].isdigit(), int(item[0]) if item[0].isdigit() else 0))


def _alias_target(name: str) -> Optional[str]:
    """The strategy that the old name ``name`` means without parameters (the last row of its aliases)."""
    rows = [row for row in STRATEGY_ALIASES if row["old"] == name]
    return rows[-1]["new"] if rows else None


def get_loop_strategy(name: str) -> LoopStrategy[Any, Any]:
    """The registered strategy ``name`` (raises :class:`KeyError` naming the known ones). A deprecated name gives the
    strategy it means without parameters, with a ``DeprecationWarning``; decisions with parameters go through
    :func:`resolve_decision`."""
    if name in _REGISTRY:
        return _REGISTRY[name]
    target = _alias_target(name)
    if target is not None and target in _REGISTRY:
        warnings.warn(f"The loop strategy {name!r} was renamed to {target!r} in v0.7.0; the old name is removed in "
                      "v0.8.0", DeprecationWarning, stacklevel=2)
        return _REGISTRY[target]
    known = ", ".join(s.name for s in loop_strategies())
    raise KeyError(f"Unknown loop strategy {name!r}. Known strategies: {known}")


def strategies_for(goal: str) -> List[LoopStrategy[Any, Any]]:
    """The strategies that can give the guarantee ``goal`` (one of :class:`~prodigy.analysis.loops.api.Bound`),
    unconditionally or under their declared condition (:attr:`~prodigy.analysis.loops.api.LoopStrategy.guarantees`),
    in the order of :func:`loop_strategies` (the cheapest first among the built-in ones); exploration modes are not
    strategies."""
    return [strategy for strategy in loop_strategies()
            if not strategy.is_exploration and any(given.bound == goal for given in strategy.guarantees)]
