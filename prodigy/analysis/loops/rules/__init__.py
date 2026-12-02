"""
The proof rules for loops (``docs/source/loop-rules.md``, #552): the operators Ψ and Φ
(:mod:`~prodigy.analysis.loops.rules.operators`), the four rules :mod:`~prodigy.analysis.loops.rules.kleene`,
:mod:`~prodigy.analysis.loops.rules.park`, :mod:`~prodigy.analysis.loops.rules.lower_induction` and
:mod:`~prodigy.analysis.loops.rules.exact_fixed_point`, and what they share
(:mod:`~prodigy.analysis.loops.rules.common`): the result type, the approximated body, the series identity and the
two conditions on ``observe``. The strategies are combinations of a candidate source, one of these rules, a stopping
policy and a presentation; a result is exact or a bound only if a rule proves it.
"""
