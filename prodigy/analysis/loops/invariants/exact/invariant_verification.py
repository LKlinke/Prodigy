"""
The generator ``UserInput``: the candidate the user gives as the strategy's parameter. A candidate occupation
superinvariant is a fixed point of the occupation-time step whose parameters are solved for first
(:func:`_solve_parameters`, with the engine's proposals,
:meth:`~prodigy.distribution.Distribution.parameter_proposals`); the strategy ``check-occupation-invariant`` applies
the pair of rules to it.
"""
import logging
from typing import Dict, Iterator, List, Tuple

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame, Reporter
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.api import Bound, Candidate, CandidateKind, LoopTask
from prodigy.analysis.loops.invariants.exact.candidate import is_occupation_time_fixed_point, step_of_candidate
from prodigy.analysis.loops.rules.operators import exit_part
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import Measure
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import Result
from prodigy.distribution.values import Verdict
from prodigy.util.color import Style
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)

Proposal = Dict[str, Result]
"""Values of the parameters of a candidate, as the engine proposes them."""

class FixedPointCheckFailed(VerificationError):
    """
    The occupation invariant was not certified. ``verdict`` is ``"refuted"`` if I ≠ Ψ(I) is proven (Ψ the
    occupation-time step, the body analysed exactly, and no parameter values are left to try), otherwise ``"unknown"``:
    equality was neither proven nor refuted, so the invariant may still be correct. ``difference`` is Ψ(I) − I.
    """

    def __init__(self, message: str, verdict: str, difference: str):
        super().__init__(message)
        self.verdict = verdict
        self.difference = difference


def _parameter_solutions(invariant: GeneratingFunction, phi: GeneratingFunction, report: Reporter
                         ) -> Tuple[List[Proposal], str]:
    """The engine's proposals for the parameters of ``invariant`` that solve ``invariant = phi``
    (:meth:`~prodigy.distribution.Distribution.parameter_proposals`), and why there are none if the engine cannot
    solve the equations (empty otherwise)."""
    try:
        proposals = invariant.parameter_proposals(phi)
    except NotImplementedError as exc:
        report(f"No parameter proposals: not implemented ({exc}).")
        return [], str(exc)
    report(f"Solution candidates: {[_printed(proposal) for proposal in proposals]}")
    return proposals, ""


def _printed(proposal: Proposal) -> Dict[str, str]:
    return {name: print_result(value).text or str(value) for name, value in proposal.items()}


def _verified_solutions(frame: Frame, loop: WhileInstr, distribution: Measure, invariant: GeneratingFunction,
                        phi: GeneratingFunction
                        ) -> Tuple[List[Tuple[Proposal, GeneratingFunction, Verdict[object]]], str]:
    """The parameter proposals for the fixed-point equation that make ``invariant`` a proven fixed point, with the
    invariant they give and the proof of its equation; and why the engine proposed none, if it cannot solve."""
    verified = []
    proposals, missing = _parameter_solutions(invariant, phi, frame.context.report)
    for proposal in proposals:
        full_dist = invariant.substitute_parameters(proposal)
        equation = is_occupation_time_fixed_point(frame, loop, distribution, full_dist)
        if equation.proven:
            verified.append((proposal, full_dist, equation))
        else:
            logger.info("Discarding the solution %s: the fixed-point equation is not proven.", _printed(proposal))
    return verified, missing


FixedPoint = Tuple[GeneratingFunction, Dict[str, str], Verdict[object]]
"""An instance of a candidate that is a proven fixed point: the invariant, the parameter values it was solved for (as
text; empty if the candidate is one as given) and the proof of its equation."""


def _solve_parameters(frame: Frame, loop: WhileInstr, distribution: Measure, invariant: GeneratingFunction
                      ) -> List[FixedPoint]:
    """
    Checks whether ``invariant`` is a fixed point of the occupation-time step
    Ψ(I) = distribution + ⟦body⟧(⟨I⟩_guard) (:func:`is_occupation_time_fixed_point`), solving for the invariant's
    parameters if needed.

    :returns: the invariant I with each solution found substituted (at least one), or I as given if it is a fixed
        point itself.
    :raises FixedPointCheckFailed: if the invariant cannot be validated, with the verdict ``refuted`` or
        ``unknown``.
    """
    logger.debug("Invariant Verification for loop %s with initial distribution %s.", loop, distribution)
    frame.context.report(f"{Style.YELLOW}Invariant verification initiated...{Style.RESET}")

    # Compute one iteration step.
    phi = step_of_candidate(frame, loop, distribution, invariant)

    # Validate the invariant.
    logger.debug("Trying to validate invariant: %s", invariant)
    logger.debug("occupation_time_step(inv) = %s", phi)
    verdict = is_occupation_time_fixed_point(frame, loop, distribution, invariant, image=phi)
    if verdict.proven:
        frame.context.report(f"{Style.OKGREEN}Invariant validated!{Style.RESET}")
        frame.context.report(f"{Style.GREEN}Invariant: {invariant}{Style.RESET}{Style.CLEARTOEND}")
        return [(invariant, {}, verdict)]

    # If the invariant does not match, we need to find a solution. The solver's solutions are only proposals:
    # keep those that make the invariant a proven fixed point.
    verified, missing = _verified_solutions(frame, loop, distribution, invariant, phi)
    if len(verified) > 0:
        frame.context.report(f"All solutions: {[_printed(candidate) for candidate, _, _ in verified]}")
        return [(full_dist, _printed(proposal), equation) for proposal, full_dist, equation in verified]

    # No solution found. A proven difference refutes the invariant only if it has no parameters, since the
    # solver's search for parameter values is incomplete, and if it is a difference to the exact step, not to one
    # whose body has approximated loops (the scope is the sub-analysis of the strategy, in which the body ran).
    difference, body = str(phi - invariant), frame.context.scope.kind
    if verdict.refuted and not invariant.parameters and body == Bound.EXACT:
        frame.context.report(f"{Style.OKRED}Invariant refuted: occupation_time_step(I) - I = {difference} is not "
                             f"zero.{Style.RESET}")
        raise FixedPointCheckFailed(f"Invariant {invariant} is refuted for loop {loop}: it is not a fixed point, "
                                    f"occupation_time_step(I) - I = {difference}.", "refuted", difference)
    reason = "the fixed-point equation I = occupation_time_step(I) could be neither proven nor refuted"
    if invariant.parameters:
        reason = f"no parameter values were found that make it a fixed point (not implemented: {missing})" \
            if missing else "no parameter values were found that make it a fixed point"
    elif verdict.refuted:
        reason = f"it is no fixed point of the occupation-time step with approximated loops in the body ({body})"
    frame.context.report(f"{Style.OKRED}Invariant not proven: {reason}.{Style.RESET}")
    raise FixedPointCheckFailed(f"Invariant {invariant} could not be verified for loop {loop}: {reason}; "
                                "it may still be correct.", "unknown", difference)


class UserInput:
    """The candidate generator ``UserInput``: the generating function the user gives as the strategy's parameter
    ``param``, of the kind ``kind`` (a loop-free program is ``UserProgram``,
    :mod:`~prodigy.analysis.loops.invariants.program_equivalence`). Built per loop from the task (the stopping policy
    is that of one candidate); iterating it reads the parameter, so the session asks for it only when the rule asks
    for the candidate.

    An occupation superinvariant is proposed as a fixed point of the occupation-time step Ψ: its parameters are
    solved for and the equation I = Ψ(I) is decided (:func:`_solve_parameters`); the candidates are the invariant with
    each solution substituted, in the order in which they were found, with the proof of its equation (the strategy
    takes the first whose sign is not refuted; ``solutions`` in the certificate lists them, its own first), or the
    check raises
    :class:`FixedPointCheckFailed` (or another :class:`VerificationError`) with the candidate in ``details``. A
    finite subinvariant is proposed as given."""

    def __init__(self, task: LoopTask, stop: object, *, param: str, kind: CandidateKind):
        del stop  # one candidate
        self.task, self.param, self.kind = task, param, kind

    def __iter__(self) -> Iterator[Candidate[GeneratingFunction]]:
        task = self.task
        text = task.param(self.param)
        given = task.config.factory.parse(text, *task.prog_info.program.variables)
        if self.kind is not CandidateKind.SUPERINVARIANT:
            yield Candidate(self.kind, given, text, type(self).__name__)
            return
        try:
            found = _solve_parameters(task.frame, task.instruction, task.distribution, given)
        except VerificationError as exc:
            exc.details.setdefault("candidate", str(given))  # for the strategy's message
            raise
        for invariant, solution, equation in found:
            if solution:
                result = exit_part(invariant, task.instruction.cond)
                task.session.report(f"{Style.GREEN}Invariant: {result}{Style.RESET}{Style.CLEARTOEND}")
            others = [other for _, other, _ in found if other is not solution]
            yield Candidate(self.kind, invariant, text, type(self).__name__, equation=equation,
                            certificate={"candidate": str(given), "solutions": [solution, *others] if solution else []})
