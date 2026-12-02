"""
The rule ``park`` (``docs/source/loop-rules.md`` §4): Park's lemma, an upper bound from a pre-fixed point.

**Theorem.** If T is the operator whose least fixed point gives the loop's semantics and T(I) ⪯ I, then
lfp T ⪯ I. The rule has two variants, because the candidates live in different languages:

* :func:`park` on the EVT operator Ψ (:func:`~prodigy.analysis.loops.rules.operators.evt_operator`), with a
  generating function I as the candidate: Ψ(I) ⪯ I and I ⪰ 0 give ⟦while⟧(g) ⪯ ⟨I⟩_¬G. The obligations are
  ``nonneg(I)``, ``leq(Ψ(I), I)`` and the series identity (#276): the inequality is decided on closed forms, the
  lemma needs it for power series;
* :func:`park_program` on the characteristic functional Φ (:func:`~prodigy.analysis.loops.rules.operators.transformer`),
  with a loop-free program I as the candidate: Φ(I) ≡ I gives ⟦while⟧ ⪯ ⟦I⟧ on every input. The obligation is the
  equivalence of the two programs, which the second-order check decides
  (:mod:`prodigy.analysis.loops.invariants.second_order`); a difference refutes I only with a witness
  (:mod:`prodigy.analysis.loops.witness`).

**Why two entry points over one core, not one entry point that dispatches on the candidate's type.** The variants
share the theorem and the guarantee, but nothing of their checks: their obligations, their witnesses and what a caller
does with the evidence (parameter synthesis and the refutation of a program; the side conditions of the exact fixed
point for a generating function) differ. One entry point would branch on the type at once and return evidence of two
shapes behind one signature. :func:`upper_bound` is the shared core: the guarantee from the obligations and the
approximated body, the same for both.
"""
from __future__ import annotations

from typing import Optional

from prodigy.language import Program, WhileInstr

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import Frame
from prodigy.analysis.loops import witness as witnesses
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.loops.invariants.second_order import Different, Equal, check_equivalence
from prodigy.analysis.loops.rules.common import (PARK, Evidence, RuleResult, body_allows, closed_form, finite_mass,
                                                 nonneg, series_identity)
from prodigy.analysis.loops.rules.operators import evt_operator, exit_part, transformer
from prodigy.distribution import Distribution
from prodigy.distribution.pgf.rules.obligations import leq

_BODY_MESSAGES = {
    Bound.EXACT: "Upper bound by Park's lemma; exact if the loop terminates almost surely.",
    Bound.UPPER: "Upper bound by Park's lemma; loops inside the body were over-approximated during the check, which "
                 "keeps the argument sound.",
}
_UNDER_APPROXIMATED = "Loops inside the body were under-approximated during the check; no guarantee."


def upper_bound(scope_kind: str, evidence: Evidence) -> RuleResult:
    """The guarantee of Park's lemma: an upper bound if every obligation in ``evidence`` is proven and the body was
    analysed exactly or over-approximated (:func:`~prodigy.analysis.loops.rules.common.body_allows`), else none."""
    allowed = body_allows(PARK, scope_kind)
    evidence.add("body", allowed, f"the body was analysed with the guarantee {scope_kind}")
    if evidence.failed is not None:
        return RuleResult(Guarantee(Bound.UNKNOWN), evidence)
    return RuleResult(Guarantee(Bound.UPPER), evidence)


def park(frame: Frame, loop: WhileInstr, distribution: Distribution, invariant: Distribution,
         config: Optional[ForwardAnalysisConfig] = None) -> RuleResult:
    """Park's lemma on Ψ for the generating function ``invariant``: an upper bound for ⟨I⟩_¬G
    (``evidence.data["result"]``) if I ⪰ 0, Ψ(I) ⪯ I and the series identity hold. ``config`` selects the positivity
    rule of the synthesis strategy for ``nonneg(I)`` (the frame's configuration if omitted)."""
    variables = [str(v) for v in frame.program.program.variables.keys()]
    evidence = Evidence(data={"result": exit_part(invariant, loop.cond)})
    with frame.context.sub_analysis("Park check") as scope:
        image = evt_operator(frame, loop, distribution, invariant)
    positive = evidence.add("nonneg(I)", nonneg(config or frame.config, variables, invariant))
    order = leq(closed_form(image), closed_form(invariant), variables, names=("Ψ(I)", "I"),
                difference=closed_form(invariant - image))
    evidence.add("leq(Ψ(I), I)", order.value, order.reason)
    finite, mass = finite_mass(invariant, variables) if positive else (None, None)
    series = series_identity(invariant, variables, loop, finite) if positive else None
    evidence.add("series identity", series is not None, series or "no criterion applies")
    evidence.data.update(finite_mass=finite, mass=mass, series_identity=series)
    return upper_bound(scope.kind, evidence)


def park_program(frame: Frame, loop: WhileInstr, invariant: Program) -> RuleResult:
    """Park's lemma on Φ for the loop-free program ``invariant``: an upper bound for ⟦I⟧ if Φ(I) ≡ I.

    ``evidence.data`` holds ``answer`` (the raw answer of the second-order check), ``phi`` (the program Φ(I)),
    ``scope_kind`` and, for a difference, ``counterexample`` and ``witness`` (``None`` if no output state with
    provably different probabilities was found; then the verdict is undecided, not refuted)."""
    phi = transformer(frame.program, loop, invariant)
    with frame.context.sub_analysis("invariant check") as scope:
        answer = check_equivalence(invariant, phi, frame.config, frame.as_analyzer())
    evidence = Evidence(data={"answer": answer, "phi": phi, "scope_kind": scope.kind})
    if isinstance(answer, Equal):
        evidence.add("Φ(I) ≡ I", True, "the second-order check found the programs equal"
                     + (f" under {answer.shown()}" if answer.constraints else ""))
        evidence.messages.append(_BODY_MESSAGES.get(scope.kind, _UNDER_APPROXIMATED))
    elif isinstance(answer, Different):
        state = answer.shown()
        witness = witnesses.search_witness(invariant, phi, frame.context, state, frame.as_analyzer())
        evidence.data.update(counterexample=state, witness=witness)
        evidence.add("Φ(I) ≡ I", False if witness is not None else None,
                     "an output state has provably different probabilities" if witness is not None
                     else "the check found a candidate counterexample, but no witness was confirmed")
    else:
        evidence.add("Φ(I) ≡ I", None, f"Φ(I) - I = {answer.difference} is neither proven zero nor refuted")
    return upper_bound(scope.kind, evidence)
