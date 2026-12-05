"""
The rules ``upper_bound_by_superinvariant`` and ``upper_bound_by_second_order_superinvariant``
(``docs/source/loop-rules.md`` §4): an upper bound from a superinvariant (Park's lemma).

**Theorem.** If T is the operator whose least fixed point gives the loop's semantics and T(I) ⪯ I, then
lfp T ⪯ I. The rule has two variants, because the candidates live in different languages:

* :func:`upper_bound_by_superinvariant` on the occupation-time step Ψ
  (:func:`~prodigy.analysis.loops.rules.operators.occupation_time_step`), with a generating function I as the
  candidate: Ψ(I) ⪯ I and I ⪰ 0 give ⟦while⟧(g) ⪯ ⟨I⟩_¬G. The premises are ``non_negative(I)``,
  ``less_or_equal(occupation_time_step(I), I)`` and the series identity (#276): the inequality is decided on closed
  forms, the lemma needs it for power series. With a formal loop body as the reason for the series identity, the
  lemma bounds the coefficients of ⟨I⟩_¬G but not its value at 1, where queries and the rest of the program evaluate
  it; then the exit part must also converge at 1 (#393, :data:`EXIT_PART_CONVERGES`);
* :func:`upper_bound_by_second_order_superinvariant` on the second-order step Φ
  (:func:`~prodigy.language.operations.second_order_step`), with a second-order superinvariant I written as a
  loop-free program: Φ(I) ≡ I gives ⟦while⟧ ⪯ ⟦I⟧ on every input. The premise is the equivalence of the two
  programs, which the second-order check decides (:mod:`prodigy.analysis.loops.invariants.second_order`); a
  difference refutes I only with a witness (:mod:`prodigy.analysis.loops.witness`).

**Premise on the body.** An exactly analysed or over-approximated body: Ψ' ⪰ Ψ with Ψ'(I) ⪯ I gives Ψ(I) ⪯ I, so the
lemma still applies; with an under-approximated body Ψ'(I) ⪯ I says nothing about Ψ, and the premise is undecided.

**Why two entry points, not one that dispatches on the candidate's type.** The variants share the theorem and the
guarantee, but nothing of their checks: their premises, their witnesses and what a caller does with the outcome
(parameter synthesis and the refutation of a program; the pair with ``lower_bound_by_finite_subinvariant`` for a
fixed point) differ. :func:`upper_bound_of_fixed_point` is the first variant for a candidate whose fixed-point
equation is proven, with the premises it shares with the lower rule decided once.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

from prodigy.language import Program, WhileInstr
from prodigy.language.operations import second_order_step

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import Frame
from prodigy.analysis.loops import witness as witnesses
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.loops.invariants.second_order import Different, Equal, check_equivalence
from prodigy.analysis.loops.rules.common import (BODY, FIXED_POINT, FORMAL_LOOP_BODY, NON_NEGATIVE, SERIES_IDENTITY,
                                                 Premises, RuleOutcome, SharedPremises, Values, body_premise,
                                                 exit_part_converges, three_valued)
from prodigy.analysis.loops.rules.operators import exit_part, loop_program, occupation_time_step
from prodigy.distribution import Distribution
from prodigy.distribution.gf.rules.obligations import leq
from prodigy.distribution.values import Proven, Refuted, Undecided, Verdict
from prodigy.util.deprecation import module_getattr

ORDER = "less_or_equal(occupation_time_step(I), I)"
EXIT_PART_CONVERGES = "exit part converges at 1"
SECOND_ORDER_FIXED_POINT = "equal(second_order_step(I), I)"

SOUND_BODIES = (Bound.EXACT, Bound.UPPER)
"""The guarantees of the body with which the rules stay sound (module docstring)."""


def _upper_bound(order: Tuple[str, Verdict[object]], premises: SharedPremises, result: Distribution,
                 variables: Sequence[str]) -> RuleOutcome:
    """The first variant from its decided premises: ``order`` is the order premise with its name (Ψ(I) ⪯ I, or the
    proven equation of a fixed point), ``result`` the exit part ⟨I⟩_¬G. ``values`` holds ``result``,
    ``nonnegative``, ``finite_mass`` (three-valued), ``mass`` and ``series_identity``."""
    verdicts: Premises = {NON_NEGATIVE: premises.non_negative, order[0]: order[1],
                          SERIES_IDENTITY: premises.series_verdict}
    if premises.series_identity == FORMAL_LOOP_BODY:
        verdicts[EXIT_PART_CONVERGES] = (
            Proven("the exit part has finite mass or converges on the open unit polydisc")
            if exit_part_converges(result, variables) else
            Undecided(f"the series of the terminating part {result} is not proven to converge at 1, where queries "
                      "and the rest of the program evaluate it; its closed form need not be the sum of the series "
                      "there"))
    verdicts[BODY] = body_premise(premises.scope_kind, SOUND_BODIES)
    values = {"result": result, "nonnegative": three_valued(premises.non_negative),
              "finite_mass": three_valued(premises.finite_mass), "mass": premises.mass,
              "series_identity": premises.series_identity}
    return RuleOutcome.if_proven(verdicts, Guarantee(Bound.UPPER), values)


def upper_bound_by_superinvariant(frame: Frame, loop: WhileInstr, distribution: Distribution, invariant: Distribution,
                                  config: Optional[ForwardAnalysisConfig] = None) -> RuleOutcome:
    """The rule on Ψ for the generating function ``invariant``: an upper bound for ⟨I⟩_¬G (``values["result"]``) if
    I ⪰ 0, Ψ(I) ⪯ I, the series identity and the body premise hold. ``config`` selects the positivity rule of the
    synthesis strategy for ``non_negative(I)`` (the frame's configuration if omitted)."""
    variables = [str(v) for v in frame.program.program.variables.keys()]
    with frame.context.sub_analysis("superinvariant check") as scope:
        image = occupation_time_step(frame, loop, distribution, invariant)
    premises = SharedPremises.decide(config or frame.config, variables, loop, invariant, scope.kind)
    order = leq(image, invariant, variables, names=("occupation_time_step(I)", "I"))
    return _upper_bound((ORDER, order), premises, exit_part(invariant, loop.cond), variables)


def upper_bound_of_fixed_point(equation: Verdict[object], premises: SharedPremises, result: Distribution,
                               variables: Sequence[str]) -> RuleOutcome:
    """The rule on Ψ for a candidate I whose fixed-point equation I = Ψ(I) is ``equation`` (it gives Ψ(I) ⪯ I), with
    the premises it shares with ``lower_bound_by_finite_subinvariant`` decided once and its exit part ``result``."""
    return _upper_bound((FIXED_POINT, equation), premises, result, variables)


def upper_bound_by_second_order_superinvariant(frame: Frame, loop: WhileInstr, invariant: Program) -> RuleOutcome:
    """The rule on Φ for the loop-free program ``invariant``: an upper bound for ⟦I⟧ if Φ(I) ≡ I and the body
    premise holds.

    ``values`` holds ``answer`` (the raw answer of the second-order check), ``unrolled`` (the program Φ(I)),
    ``scope_kind`` and, for a difference, ``counterexample`` and ``witness`` (``None`` if no output state with
    provably different probabilities was found; then the premise is undecided, not refuted)."""
    unrolled = second_order_step(loop_program(frame.program, loop), invariant)
    with frame.context.sub_analysis("invariant check") as scope:
        answer = check_equivalence(invariant, unrolled, frame.config, frame.as_analyzer())
    values: Values = {"answer": answer, "unrolled": unrolled, "scope_kind": scope.kind}
    equation: Verdict[object]
    if isinstance(answer, Equal):
        equation = Proven("the second-order check found the programs equal"
                          + (f" under {answer.shown()}" if answer.constraints else ""))
    elif isinstance(answer, Different):
        state = answer.shown()
        witness = witnesses.search_witness(invariant, unrolled, frame.context, state, frame.as_analyzer())
        values.update(counterexample=state, witness=witness)
        equation = Refuted("an output state has provably different probabilities", witness) \
            if witness is not None else \
            Undecided("the check found a candidate counterexample, but no witness was confirmed")
    else:
        equation = Undecided(f"second_order_step(I) - I = {answer.difference} is neither proven zero nor refuted")
    verdicts: Premises = {SECOND_ORDER_FIXED_POINT: equation, BODY: body_premise(scope.kind, SOUND_BODIES)}
    return RuleOutcome.if_proven(verdicts, Guarantee(Bound.UPPER), values)


__getattr__ = module_getattr(__name__, {
    "park": "upper_bound_by_superinvariant",
    "park_program": "upper_bound_by_second_order_superinvariant",
}, since="v0.7.0", until="v0.8.0", removed={
    "upper_bound": "upper_bound was removed in v0.7.0 (#572): use RuleOutcome.if_proven with the body premise",
})
