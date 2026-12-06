"""
-----------------------------------
Loop strategies (front-end API)
-----------------------------------

The loop strategies for the front ends (CLI, web GUI, scripts): the registry and its vocabulary from
:mod:`prodigy.analysis.loops.api` and :mod:`prodigy.analysis.loops.registry`, with the built-in strategies
registered. The analysis itself imports
:mod:`prodigy.analysis.loops.api`, never this module (``docs/source/architecture.md``, T1).
"""
# registers the built-in strategies
import prodigy.analysis.loops.builtin  # pylint: disable=unused-import
from prodigy.analysis.loops.api import (Bound, Candidate, CandidateGenerator, CandidateKind, Delivers, LoopDecision,
                                        LoopOutcome, LoopStrategy, LoopTask, MenuEntry, ParamSpec, StrategyTexts)
from prodigy.analysis.loops.registry import (STRATEGY_ALIASES, STRATEGY_GROUPS, exploration_modes, get_loop_strategy,
                                             loop_strategies, menu_entries, register_loop_strategy, resolve_decision,
                                             strategies_for, strategy_groups)

__all__ = ["STRATEGY_ALIASES", "STRATEGY_GROUPS", "Bound", "Candidate", "CandidateGenerator", "CandidateKind",
           "Delivers", "LoopDecision", "LoopOutcome", "LoopStrategy", "LoopTask", "MenuEntry", "ParamSpec",
           "StrategyTexts", "exploration_modes", "get_loop_strategy", "loop_strategies", "menu_entries",
           "register_loop_strategy", "resolve_decision", "strategies_for", "strategy_groups"]
