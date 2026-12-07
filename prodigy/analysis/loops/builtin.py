"""
-----------------------------
The built-in loop strategies
-----------------------------

Importing this module registers Prodigy's own loop strategies and the exploration mode: the modules below register
theirs at import time; the registry lists them by group in the order of registration below. The registry
(:mod:`prodigy.analysis.loops.registry`) and the vocabulary (:mod:`prodigy.analysis.loops.api`) import no strategy,
so they stay below the handlers; the session and the front-end module :mod:`prodigy.analysis.loop_strategies` import
this module, so every entry point sees the same strategies in the same order.
"""
# pylint: disable=unused-import
import prodigy.analysis.loops.invariants.program_equivalence  # noqa: F401  check_program_equivalence
import prodigy.analysis.loops.iteration  # noqa: F401  iterate
import prodigy.analysis.loops.exploration  # noqa: F401  explore_occupation_times
import prodigy.analysis.loops.invariants.exact.strategies  # noqa: F401  check_occupation_invariant, rational_function_enumeration
import prodigy.analysis.loops.invariants.bounds.strategies  # noqa: F401  check_finite_occupation_subinvariant, linear_program_search
import prodigy.analysis.loops.ai  # noqa: F401  ask_language_model_for_superinvariant, ask_language_model_for_subinvariant
import prodigy.analysis.loops.auto  # noqa: F401  auto
