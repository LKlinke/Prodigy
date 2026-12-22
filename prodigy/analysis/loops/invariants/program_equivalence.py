"""
The strategy ``check-program-equivalence``: a loop-free program I with second_order_step(I) ≡ I, which checks the
equivalence of I with one unrolling of the loop followed by I, is a second-order superinvariant, so it is an upper
bound on the loop (the rule
:func:`~prodigy.analysis.loops.rules.upper_bound_by_superinvariant.upper_bound_by_second_order_superinvariant`; exact if
the loop terminates almost surely); a refutation needs a witness (:mod:`prodigy.analysis.loops.witness`). The
generator is the user's program (:class:`UserProgram`).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List

from lark.exceptions import LarkError

from prodigy.language import parse_program, Program

from prodigy.analysis.loops.invariants.second_order import Different, Equal
from prodigy.analysis.exceptions import ParameterSynthesisRequired
from prodigy.analysis.loops.rules.common import UPPER_BOUND_BY_SECOND_ORDER_SUPERINVARIANT, RuleOutcome
from prodigy.analysis.loops.rules.upper_bound_by_superinvariant import upper_bound_by_second_order_superinvariant
from prodigy.analysis.loops.witness import show_valuation
from prodigy.analysis.context import ProgramState
from prodigy.analysis.loops.api import (Bound, Candidate, CandidateKind, Delivers, LoopOutcome, LoopStrategy, LoopTask,
                                        ParamSpec, StrategyTexts, only)
from prodigy.analysis.loops.registry import register_loop_strategy
from prodigy.util.color import Style
from prodigy.analysis.loops.common import InvariantRefutedError


def _parse_invariant(source: str) -> Program:
    try:
        return parse_program(source)
    except (SyntaxError, LarkError) as exc:
        raise ValueError(f"The invariant is not a valid .ppy program: {exc}") from exc


_BODY_MESSAGES = {
    Bound.EXACT: f"Upper bound ({UPPER_BOUND_BY_SECOND_ORDER_SUPERINVARIANT}); exact if the loop terminates almost "
                 "surely.",
    Bound.UPPER: f"Upper bound ({UPPER_BOUND_BY_SECOND_ORDER_SUPERINVARIANT}); loops inside the body were "
                 "over-approximated during the check, which keeps the argument sound.",
}
_UNDER_APPROXIMATED = "Loops inside the body were under-approximated during the check; no guarantee."


class UserProgram:
    """The candidate generator ``UserProgram``: the loop-free program the user gives as the strategy's parameter
    ``param``, a candidate for a second-order superinvariant; ``ValueError`` if it is no ``.ppy`` program. Built per
    loop from the task; iterating it reads the parameter."""

    def __init__(self, task: LoopTask, stop: object, *, param: str):
        del stop  # one candidate
        self.task, self.param = task, param

    def __iter__(self) -> Iterator[Candidate[Program]]:
        text = self.task.param(self.param)
        yield Candidate(CandidateKind.SECOND_ORDER_SUPERINVARIANT, _parse_invariant(text), text, type(self).__name__)


def _second_order_superinvariant(task: LoopTask, candidates: Iterable[Candidate[Program]], _: None,
                                  __: None) -> _Verified:
    """The rule ``upper_bound_by_second_order_superinvariant`` on the second-order step for the invariant program
    the user gives: the loop's result I applied to the input, or a refutation with a witness, or an undecided check
    (both raise)."""
    candidate = only(candidates)
    inv_src, inv_prog = candidate.text, candidate.value
    # template parameters: parameters of the invariant that the program does not have
    template = sorted(str(p) for p in set(inv_prog.parameters) - set(task.prog_info.parameters))
    if template and task.session.parameter_synthesis == "refuse":
        raise _synthesis_required(task, inv_src, template, [])
    task.session.report(f"{Style.YELLOW}Verifying invariant...{Style.RESET}")
    result = upper_bound_by_second_order_superinvariant(task.frame, task.instruction, inv_prog)
    certificate: Dict[str, Any] = {
        "type": "check-program-equivalence",
        "rule": UPPER_BOUND_BY_SECOND_ORDER_SUPERINVARIANT,
        "claim": "second_order_step(I) ≡ I for all inputs, hence ⟦while⟧ ⪯ ⟦I⟧",
        "invariant": inv_src,
    }
    answer = result.values["answer"]
    if isinstance(answer, Equal):
        return _verified(task, _Check(inv_src, inv_prog, template, result, certificate), answer)
    if isinstance(answer, Different):
        raise _refutation(task, inv_prog, result, certificate)
    task.session.report(
        f'{Style.OKRED}Could not determine whether invariant is valid.{Style.RESET} second_order_step(I) - I: '
        f'{answer.difference}'
    )
    certificate["verdict"] = "unknown"
    certificate["difference"] = str(answer.difference)
    raise InvariantRefutedError("Could not determine whether invariant is valid.", details=certificate)


@dataclass
class _Verified:
    """What the rule gives the presentation for second_order_step(I) ≡ I: the result of I on the input, the rule's
    result, the certificate and the messages."""
    state: ProgramState
    result: RuleOutcome
    certificate: Dict[str, Any]
    messages: List[str]


@dataclass
class _Check:
    """The check of an invariant program: its text and program, the parameters to be found (``template``), the
    result of the rule and the certificate so far."""
    source: str
    program: Program
    template: List[str]
    result: RuleOutcome
    certificate: Dict[str, Any]


def _verified(task: LoopTask, check: _Check, answer: Equal) -> _Verified:
    """The outcome for second_order_step(I) ≡ I: the loop continues with I, an upper bound unless the body was
    under-approximated (the guarantee of the rule)."""
    constraints = answer.shown()
    check.certificate["verdict"] = "verified"
    check.certificate["constraints"] = constraints
    messages = []
    if len(answer.constraints) == 0:
        task.session.report(Style.OKGREEN + "Invariant successfully validated!" + Style.RESET)
    else:
        task.session.report(
            f"{Style.OKGREEN}Invariant validated under the following constraints:{Style.RESET} {answer.constraints}"
        )
        messages.append(f"The invariant holds under the constraints {constraints}; "
                        "the result still contains the parameters.")
    if check.template or any(constraints):
        # parameter synthesis: a comparison of the loop with the invariant program (#154)
        if task.session.parameter_synthesis == "refuse":
            raise _synthesis_required(task, check.source, check.template, constraints)
        if task.session.parameter_synthesis == "hint":
            hint = ("This is parameter synthesis, a comparison of the loop with the invariant program: "
                    "`prodigy compare PROGRAM INVARIANT` reports the parameter values with a verdict.")
            task.session.report(f"{Style.YELLOW}Hint:{Style.RESET} {hint}")
            messages.append(hint)
    if task.config.show_intermediate_steps:
        task.session.report(Style.YELLOW + "Compute the result using the invariant" + Style.RESET)
    dist, error_prob = task.analyzer(check.program.instructions, task.prog_info, task.distribution, task.error_prob,
                                     task.config)
    messages.append(_BODY_MESSAGES.get(check.result.values["scope_kind"], _UNDER_APPROXIMATED))
    return _Verified(ProgramState(dist, error_prob), check.result, check.certificate, messages)


def _invariant_outcome(task: LoopTask, verified: _Verified) -> LoopOutcome:
    del task
    return LoopOutcome(verified.state, verified.result.guarantee, certificate=verified.certificate,
                       messages=verified.messages)


def _refutation(task: LoopTask, inv_prog: Program, result: RuleOutcome,
                certificate: Dict[str, Any]) -> InvariantRefutedError:
    """The error for a raw "different" of the check second_order_step(I) ≡ I. The raw answer is no proof: the solver may
    fail to find parameter values, and loops inside the body may have been approximated during the check
    (#403). So the invariant counts as ``refuted`` only with a witness, an output state whose probabilities
    under I and second_order_step(I) provably differ on the input of the counterexample (the rule searched for one,
    :mod:`prodigy.analysis.loops.witness`, as in :mod:`prodigy.analysis.equivalence.verdict`); otherwise the
    verdict is ``unknown``."""
    data = result.values
    state, witness, kind = data["counterexample"], data["witness"], data["scope_kind"]
    shown = show_valuation(state)
    certificate["counterexample"] = state
    if witness is not None:
        output = show_valuation(witness["state"], "the empty state")
        task.session.report(f"{Style.OKRED}Invariant refuted.{Style.RESET} On the input {shown}, I and "
                            f"second_order_step(I) give provably different probabilities to the output state "
                            f"{output}.")
        certificate["verdict"] = "refuted"
        certificate["witness"] = witness
        return InvariantRefutedError(
            f"The invariant is refuted: on the input {shown}, the invariant program I and one unrolling of the "
            f"loop followed by I, second_order_step(I), give provably different probabilities to the output state "
            f"{output} (I: {witness['first']['lower']} to {witness['first']['upper']}, second_order_step(I): "
            f"{witness['second']['lower']} to {witness['second']['upper']}).", details=certificate)
    reasons = []
    if kind != Bound.EXACT:
        reasons.append(f"loops inside the body were approximated during the check ({kind})")
    if task.prog_info.parameters or inv_prog.parameters:
        reasons.append("the programs have parameters, and the solver found no parameter values that make them "
                       "equal, which is no proof that there are none")
    why = "; ".join(reasons) or "no output state on that input has provably different probabilities"
    task.session.report(f"{Style.OKRED}Invariant not proven.{Style.RESET} The check found I and "
                        f"second_order_step(I) to differ (candidate counterexample: the input {shown}), but no "
                        f"witness was confirmed: {why}.")
    certificate["verdict"] = "unknown"
    return InvariantRefutedError(
        f"The invariant is not proven (and not refuted): the check found I and second_order_step(I) to differ, "
        f"with the input {shown} as candidate counterexample, but no witness was confirmed: {why}.",
        details=certificate)


def _synthesis_required(task: LoopTask, inv_src: str, template: List[str],
                        constraints: List[Dict[str, str]]) -> ParameterSynthesisRequired:
    """The error of the strategy ``check-program-equivalence`` for parameter synthesis in an analysis (#154), with
    what a front end needs to open the loop and the invariant as two programs to compare."""
    names = template or sorted({name for constraint in constraints for name in constraint})
    what = (f"The invariant has the parameter{'s' if len(names) > 1 else ''} {', '.join(names)}"
            if template else f"The check of the invariant fixes {', '.join(names)}")
    where = task.loop.describe() if task.loop is not None else "the loop"
    return ParameterSynthesisRequired(
        f"{what}: finding parameter values is parameter synthesis, a comparison of {where} with the invariant "
        "program, not an analysis step. Open the pair in Compare, or use an invariant without parameters.",
        details={"type": "parameter_synthesis", "loop": task.loop.id if task.loop is not None else None,
                 "parameters": names, "constraints": constraints, "invariant": inv_src,
                 **_loop_program(task)})


def _loop_program(task: LoopTask) -> Dict[str, Any]:
    """The program to compare with the invariant: the program itself if the loop is all it does, else its
    declarations and the loop (``program``, ``.ppy``), and the id of the loop in it."""
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.loops.api import isolate_loop
    session = task.session
    if session.program is None:
        return {"program": None, "program_loop": None}
    isolated = isolate_loop(session.program, task.instruction, session.source)
    if isolated is None:
        return {"program": None, "program_loop": None}
    return {"program": isolated.program, "program_loop": isolated.loop}


_INVARIANT_PARAMS = (
    ParamSpec("invariant", "program", "Invariant (loop-free .ppy program)",
              prompt="Invariant file:\t",
              help="A loop-free program I with the loop's variables and no parameters to find; checked "
                   "for equivalence with one unrolling of the loop followed by I. Finding parameter values is a "
                   "comparison: Compare mode, or prodigy compare."),
    ParamSpec("invariant-file", "file", "Invariant file", prompt="Invariant file:\t",
              alias_of="invariant", help="Path of a file containing the invariant (CLI only)."),
)

register_loop_strategy(LoopStrategy(
    name="check-program-equivalence",
    texts=StrategyTexts(
        title="Check program equivalence",
        description="Checks that a loop-free program I is equivalent to if (guard) { body; I } on all "
                    "inputs and continues with I. Then the result is an upper bound on the loop; it is exact if "
                    "the loop terminates almost surely. I is concrete: an invariant with parameters to be found "
                    "(parameter synthesis) is a comparison of the loop with I, done in the GUI's Compare mode or "
                    "with `prodigy compare`.",
        summary="An upper bound, equal to the loop if it terminates almost surely; you provide a loop-free "
                "program that behaves like the loop; one check, usually fast.",
        outcome="upper bound"),
    group="upper_bound",
    soundness=Bound.UPPER,
    delivers=(Delivers(Bound.UPPER, "second_order_step(I) ≡ I is proven for the given loop-free I"),),
    params=_INVARIANT_PARAMS,
    generator=functools.partial(UserProgram, param="invariant"),
    rule=_second_order_superinvariant,
    outcome=_invariant_outcome,
))
