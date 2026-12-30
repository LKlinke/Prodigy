"""
The generator ``UserInput``: the candidate the user gives as the strategy's parameter. A candidate occupation
superinvariant is a fixed point of the occupation-time step. Its parameters are solved for on its formula, with the
engine's proposals (:meth:`~prodigy.distribution.Distribution.parameter_proposals`), and each instance is checked with
the pair of rules (:func:`_fixed_points`).
"""
import logging
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame, Reporter
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.api import Bound, Candidate, CandidateKind, LoopTask
from prodigy.analysis.loops.invariants.exact.candidate import CandidateStep, step_of_candidate
from prodigy.analysis.loops.invariants.exact.fixed_point import FixedPointBounds, bounds_of_fixed_point
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import Measure
from prodigy.distribution.printing import print_result
from prodigy.distribution.result import Result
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


@dataclass(frozen=True)
class FixedPoint:
    """An instance of a candidate that is a fixed point: the invariant, the parameter values it was solved for (as text;
    empty if the candidate is one as given) and what the rules say about it."""
    invariant: GeneratingFunction
    solution: Dict[str, str]
    bounds: FixedPointBounds


def _verified_solutions(frame: Frame, loop: WhileInstr, distribution: Measure, step: CandidateStep
                        ) -> Tuple[List[FixedPoint], str]:
    """The instances of the candidate of ``step`` that are fixed points, for the parameter values that the engine
    proposes for the equation I = Ψ(I) of its formula; and why the engine proposed none, if it cannot solve."""
    verified = []
    proposals, missing = _parameter_solutions(step.candidate, step.image, frame.context.report)
    for proposal in proposals:
        instance, solution = step.candidate.substitute_parameters(proposal), _printed(proposal)
        bounds = bounds_of_fixed_point(frame, loop, distribution, instance)
        if bounds.equation.proven:
            verified.append(FixedPoint(instance, solution, bounds))
        else:
            logger.info("Discarding the solution %s: the fixed-point equation is not proven.", solution)
    return verified, missing


def _fixed_points(frame: Frame, loop: WhileInstr, distribution: Measure, invariant: GeneratingFunction
                  ) -> List[FixedPoint]:
    """
    The fixed points of the occupation-time step Ψ(I) = distribution + ⟦body⟧(⟨I⟩_guard) among the instances of
    ``invariant``. If its only parameters are those of the program, it is checked as given
    (:func:`~prodigy.analysis.loops.invariants.exact.fixed_point.bounds_of_fixed_point`: on the measure it is, if it is
    proven to be one). Otherwise its formula goes through the loop body to solve for the parameters, and each instance
    is checked.

    :returns: the invariant I with each solution found substituted (at least one), or I as given if it is a fixed
        point itself.
    :raises FixedPointCheckFailed: if the invariant cannot be validated, with the verdict ``refuted`` or
        ``unknown``.
    """
    logger.debug("Invariant Verification for loop %s with initial distribution %s.", loop, distribution)
    frame.context.report(f"{Style.YELLOW}Invariant verification initiated...{Style.RESET}")

    bounds: Optional[FixedPointBounds] = None
    if invariant.parameters <= {str(parameter) for parameter in frame.program.program.parameters}:
        bounds = bounds_of_fixed_point(frame, loop, distribution, invariant)
        step, verdict = bounds.step, bounds.equation
    else:
        step = step_of_candidate(frame, loop, distribution, invariant)
        verdict = step.equation()
    logger.debug("occupation_time_step(%s) = %s", invariant, step.image)
    if verdict.proven:
        frame.context.report(f"{Style.OKGREEN}Invariant validated!{Style.RESET}")
        frame.context.report(f"{Style.GREEN}Invariant: {invariant}{Style.RESET}{Style.CLEARTOEND}")
        return [FixedPoint(invariant, {}, bounds or bounds_of_fixed_point(frame, loop, distribution, invariant))]

    # If the invariant does not match, we need to find a solution. The solver's solutions are only proposals:
    # keep those that make the invariant a fixed point.
    verified, missing = _verified_solutions(frame, loop, distribution, step)
    if len(verified) > 0:
        frame.context.report(f"All solutions: {[found.solution for found in verified]}")
        return verified

    # No solution found. A proven difference refutes the invariant only if it has no parameters, since the
    # solver's search for parameter values is incomplete (a difference to an approximated step refutes nothing,
    # refuted_for_the_step).
    difference = step.difference()
    if verdict.refuted and not invariant.parameters:
        frame.context.report(f"{Style.OKRED}Invariant refuted: occupation_time_step(I) - I = {difference} is not "
                             f"zero.{Style.RESET}")
        raise FixedPointCheckFailed(f"Invariant {invariant} is refuted for loop {loop}: it is not a fixed point, "
                                    f"occupation_time_step(I) - I = {difference}.", "refuted", difference)
    reason = "the fixed-point equation I = occupation_time_step(I) could be neither proven nor refuted"
    if invariant.parameters:
        reason = f"no parameter values were found that make it a fixed point (not implemented: {missing})" \
            if missing else "no parameter values were found that make it a fixed point"
    elif step.body != Bound.EXACT and invariant.is_equal(step.image).refuted:
        reason = f"it is no fixed point of the occupation-time step with approximated loops in the body ({step.body})"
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
    solved for and the equation I = Ψ(I) is decided (:func:`_fixed_points`); the candidates are the invariant with each
    solution substituted, in the order in which they were found, with the outcome of the rules (the strategy takes the
    first whose sign is not refuted; ``solutions`` in the certificate lists them, its own first), or the check raises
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
            found = _fixed_points(task.frame, task.instruction, task.distribution, given)
        except VerificationError as exc:
            exc.details.setdefault("candidate", str(given))  # for the strategy's message
            raise
        for fixed in found:
            solution = fixed.solution
            if solution:
                result = fixed.invariant.outside(task.instruction.cond)
                task.session.report(f"{Style.GREEN}Invariant: {result}{Style.RESET}{Style.CLEARTOEND}")
            others = [other.solution for other in found if other is not fixed]
            yield Candidate(self.kind, fixed.invariant, text, type(self).__name__, bounds=fixed.bounds,
                            certificate={"candidate": str(given), "solutions": [solution, *others] if solution else []})
