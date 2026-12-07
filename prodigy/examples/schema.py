"""
The vocabularies of the example catalog (``docs/source/examples.md``).

A program of ``pgfexamples`` has a sidecar ``<name>.toml`` next to it. Its keys and the values they may take are
listed here; :mod:`prodigy.examples.catalog` reads the sidecars and reports every key or value outside these lists.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Tuple

SCHEMA_VERSION = 1
"""The value of ``schema`` in every sidecar."""

TASKS: FrozenSet[str] = frozenset({
    "inference",            # the distribution after the program (``prodigy main``)
    "equivalence",          # the program against a second one (``prodigy check_equality``)
    "parameter_synthesis",  # equivalence where one side has parameters (``check_equality`` too)
    "invariant_synthesis",  # an occupation invariant for the loop (``prodigy invariant_synthesis``)
    "bounds",               # lower and upper bounds of a loop (``linear_program_search``)
    "independence",         # independence of variables
})

COMMANDS: Dict[str, str] = {
    "inference": "main",
    "equivalence": "check_equality",
    "parameter_synthesis": "check_equality",
    "invariant_synthesis": "invariant_synthesis",
    "bounds": "linear_program_search",
    "independence": "main",
}
"""The CLI command of a task (the GUI shows it as the example's ``command``)."""

TASK_CATEGORY: Dict[str, str] = {
    "inference": "inference",
    "equivalence": "equivalence",
    "parameter_synthesis": "template_parameter_synthesis",
    "invariant_synthesis": "invariant_synthesis",
    "bounds": "lower_bounds",
    "independence": "independence",
}
"""The first part of the GUI category of a use; ``inference`` and ``equivalence`` add ``loop_free`` or ``loopy``
from the program's tags. A use's ``gui.category`` overrides the derived category."""

ENGINES: FrozenSet[str] = frozenset({"sympy", "ginac"})

SUITES: FrozenSet[str] = frozenset({
    "gui",        # listed in the GUI's example library
    "golden",     # run as it is by ``make golden`` (the program's loop set is the program key ``golden``)
    "bench",      # a case of the golden set ``bench`` (``BENCH`` in ``benchmarks/golden_cases.py``)
})

OUTCOMES: Tuple[str, ...] = ("exact", "lower", "upper", "unknown", "equivalent", "not_equivalent", "error",
                             "timeout", "needs_decision", "not_implemented")
"""Values of a use's ``expect``: the bound kind of a finished analysis, the verdict of an equivalence, or how the
run ended. ``expect`` is the result *recorded* on ``main`` with each engine, not a proven target: a different
result is a hint to look at, not a refutation. A result may get stronger (``unknown`` to ``exact``), not weaker."""

STRENGTH: Dict[str, int] = {"exact": 3, "equivalent": 3, "not_equivalent": 3, "lower": 2, "upper": 2,
                            "unknown": 1, "needs_decision": 0, "not_implemented": 0, "error": 0, "timeout": 0}
"""How much an outcome says, to tell a stronger result from a weaker one."""

COMPUTED_TAGS: FrozenSet[str] = frozenset({"loop_free", "loopy", "conditioning", "parameters"})
"""Tags that follow from the program text; the catalog test checks them against the program."""

TAGS: FrozenSet[str] = COMPUTED_TAGS | frozenset({
    "nested",              # nested inference (``dist``, ``infer``, ``sample``)
    "hard_distribution",   # heavy tails, non-rational generating functions
    "algebraic", "d_finite", "non_d_finite",
    "functions",           # ``def``
    "independence",
    "lower_bound",
})

PROVENANCE_SOURCES: FrozenSet[str] = frozenset({"prodigy", "epsum", "diabolo", "polar", "psi", "literature"})
PROVENANCE_RELATIONS: FrozenSet[str] = frozenset({"original", "identical", "renamed", "variant"})

PROGRAM_KEYS: FrozenSet[str] = frozenset({"schema", "id", "title", "summary", "tags", "licence", "provenance",
                                          "variant_of", "golden", "simulator", "uses"})
USE_KEYS: FrozenSet[str] = frozenset({"task", "decisions", "input", "other", "invariants", "template", "engines",
                                      "expect", "expect_values", "tags", "slow", "time_limit", "known_issue",
                                      "suites", "gui"})
SIMULATOR_KEYS: FrozenSet[str] = frozenset({"skip", "slow", "unroll"})
GUI_KEYS: FrozenSet[str] = frozenset({"category", "title"})

DEFAULT_TIME_LIMIT = 60.0
"""Seconds per process for a use in ``make golden`` (the setting of the comparisons of #556–#558)."""

LICENCE = "Apache-2.0"
"""The licence of a program without a ``licence`` key: the repository's."""
