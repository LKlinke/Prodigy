"""
The proof rules for loops (``docs/source/loop-rules.md``, #552): the operators
(:mod:`~prodigy.analysis.loops.rules.operators`: the occupation-time step and the step where the guard holds), the
rules :mod:`~prodigy.analysis.loops.rules.lower_bound_by_iteration`,
:mod:`~prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant` and
:mod:`~prodigy.analysis.loops.rules.upper_bound_by_superinvariant` (with its second-order variant), and what they
share (:mod:`~prodigy.analysis.loops.rules.common`): the outcome type, the premises a superinvariant and a finite
subinvariant share, the series identity and the two conditions on ``observe``. Rules are named
``<result>_by_<property of the candidate>`` and only check a given candidate. The strategies are combinations of a
candidate source, one or two of these rules, a stopping policy and a presentation; a result is exact or a bound only
if a rule proves it.

The modules ``kleene``, ``park``, ``lower_induction`` and ``exact_fixed_point`` are the deprecated names of v0.6
(removed in v0.8.0).
"""
