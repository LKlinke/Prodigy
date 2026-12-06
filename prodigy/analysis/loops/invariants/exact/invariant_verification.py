"""
The generator ``UserInput``: the candidate the user gives as the strategy's parameter. A candidate occupation
superinvariant is a fixed point of the occupation-time step whose parameters are solved for first
(:func:`_solve_parameters`); the strategy ``check_occupation_invariant`` applies the pair of rules to it.
"""
import logging
import warnings
from typing import Dict, Iterator, List, Tuple

import sympy


from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame, Reporter
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.api import Candidate, CandidateKind, LoopTask
from prodigy.analysis.loops.rules.operators import is_occupation_time_fixed_point, occupation_time_step
from prodigy.distribution.distribution import Distribution
from prodigy.distribution.equality import sympify_distribution
from prodigy.distribution.values import Verdict
from prodigy.util.deprecation import module_getattr
from prodigy.util.color import Style
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)

class FixedPointCheckFailed(VerificationError):
    """
    The occupation invariant was not certified. ``verdict`` is ``"refuted"`` if I ≠ Ψ(I) is proven (Ψ the
    occupation-time step, and no parameter values are left to try), otherwise ``"unknown"``: equality was neither
    proven nor refuted, so the invariant may still be correct. ``difference`` is Ψ(I) − I.
    """

    def __init__(self, message: str, verdict: str, difference: str):
        super().__init__(message)
        self.verdict = verdict
        self.difference = difference


def _parameter_solutions(invariant: Distribution, phi: Distribution,
                         report: Reporter) -> List[Dict[sympy.Symbol, sympy.Expr]]:
    """The solver's proposals for the parameters of ``invariant`` that solve ``invariant = phi``: solutions in the
    parameters only, not all zero."""
    # Without parameters there is nothing to solve for (and sympy.solve rejects an empty set of symbols).
    candidates = sympy.solve(sympify_distribution(invariant - phi), invariant.get_parameters(), dict=True) \
        if invariant.get_parameters() else []
    report(f"Solution candidates: {candidates}")
    return [candidate for candidate in candidates
            if all({str(s) for s in val.free_symbols} <= invariant.get_parameters() for val in candidate.values())
            and not all(val == 0 for val in candidate.values())]


def _verified_solutions(frame: Frame, loop: WhileInstr, distribution: Distribution, invariant: Distribution,
                        phi: Distribution
                        ) -> List[Tuple[Dict[sympy.Symbol, sympy.Expr], Distribution, Verdict[object]]]:
    """The parameter solutions of the fixed-point equation that make ``invariant`` a proven fixed point, with the
    invariant they give and the proof of its equation."""
    variables = frame.program.program.variables.keys()
    verified = []
    for candidate in _parameter_solutions(invariant, phi, frame.context.report):
        full = str(sympify_distribution(invariant).subs(candidate)).replace("**", "^")
        full_dist = frame.config.factory.from_expr(full, *variables)
        equation = is_occupation_time_fixed_point(frame, loop, distribution, full_dist)
        if equation.proven:
            verified.append((candidate, full_dist, equation))
        else:
            logger.info("Discarding the solution %s: the fixed-point equation is not proven.", candidate)
    return verified


def _solve_parameters(frame: Frame, loop: WhileInstr, distribution: Distribution, invariant: Distribution
                      ) -> Tuple[Distribution, Distribution, List[Dict[str, str]], Verdict[object]]:
    """
    Checks whether ``invariant`` is a fixed point of the occupation-time step
    Ψ(I) = distribution + ⟦body⟧(⟨I⟩_guard) (:func:`is_occupation_time_fixed_point`), solving for the invariant's
    parameters if needed.

    :returns: the terminating part ⟨I⟩_¬guard, the invariant I itself (with the first solution
        substituted), all solutions found, and the proof of I = Ψ(I).
    :raises FixedPointCheckFailed: if the invariant cannot be validated, with the verdict ``refuted`` or
        ``unknown``.
    """
    logger.debug("Invariant Verification for loop %s with initial distribution %s.", loop, distribution)
    frame.context.report(f"{Style.YELLOW}Invariant verification initiated...{Style.RESET}")

    # Compute one iteration step.
    phi = occupation_time_step(frame, loop, distribution, invariant)

    # Validate the invariant.
    logger.debug("Trying to validate invariant: %s", invariant)
    logger.debug("occupation_time_step(inv) = %s", phi)
    verdict = is_occupation_time_fixed_point(frame, loop, distribution, invariant, image=phi)
    if verdict.proven:
        frame.context.report(f"{Style.OKGREEN}Invariant validated!{Style.RESET}")
        frame.context.report(f"{Style.GREEN}Invariant: {invariant}{Style.RESET}{Style.CLEARTOEND}")
        return invariant - invariant.filter(loop.cond), invariant, [], verdict

    # If the invariant does not match, we need to find a solution. The solver's solutions are only proposals:
    # keep those that make the invariant a proven fixed point.
    verified = _verified_solutions(frame, loop, distribution, invariant, phi)
    if len(verified) > 0:
        frame.context.report(f"All solutions: {[candidate for candidate, _, _ in verified]}")
        logger.info("Using the first solution to continue.")
        # Use the first solution to continue.
        # This is a heuristic, as there might be multiple solutions.
        full_dist, equation = verified[0][1], verified[0][2]
        sol_dist = full_dist - full_dist.filter(loop.cond)
        frame.context.report(f"{Style.GREEN}Invariant: {sol_dist}{Style.RESET}{Style.CLEARTOEND}")
        return sol_dist, full_dist, [{str(k): str(v) for k, v in candidate.items()} for candidate, _, _ in verified], \
            equation

    # No solution found. A proven difference refutes the invariant only if it has no parameters, since the
    # solver's search for parameter values is incomplete.
    difference = str(phi - invariant)
    if verdict.refuted and not invariant.get_parameters():
        frame.context.report(f"{Style.OKRED}Invariant refuted: occupation_time_step(I) - I = {difference} is not "
                             f"zero.{Style.RESET}")
        raise FixedPointCheckFailed(f"Invariant {invariant} is refuted for loop {loop}: it is not a fixed point, "
                                    f"occupation_time_step(I) - I = {difference}.", "refuted", difference)
    reason = "no parameter values were found that make it a fixed point" if invariant.get_parameters() \
        else "the fixed-point equation I = occupation_time_step(I) could be neither proven nor refuted"
    frame.context.report(f"{Style.OKRED}Invariant not proven: {reason}.{Style.RESET}")
    raise FixedPointCheckFailed(f"Invariant {invariant} could not be verified for loop {loop}: {reason}; "
                                "it may still be correct.", "unknown", difference)


class UserInput:
    """The candidate generator ``UserInput``: the candidate the user gives as the strategy's parameter ``param``, of
    the kind ``kind``. Built per loop from the task (the stopping policy is that of one candidate); iterating it reads
    the parameter, so the session asks for it only when the rule asks for the candidate.

    An occupation superinvariant is proposed as a fixed point of the occupation-time step Ψ: its parameters are
    solved for and the equation I = Ψ(I) is decided (:func:`_solve_parameters`); the candidate is the invariant with
    the first solution substituted, with the proof of its equation, or the check raises
    :class:`FixedPointCheckFailed` (or another :class:`VerificationError`) with the candidate in ``details``. The
    other kinds are proposed as given."""

    def __init__(self, task: LoopTask, stop: object, *, param: str, kind: CandidateKind):
        del stop  # one candidate
        self.task, self.param, self.kind = task, param, kind

    def __iter__(self) -> Iterator[Candidate]:
        task = self.task
        value = task.param(self.param)
        if self.kind is not CandidateKind.SUPERINVARIANT:
            yield Candidate(self.kind, value, type(self).__name__)
            return
        variables = list(task.prog_info.program.variables.keys())
        given = task.config.factory.from_expr(value, *variables)
        try:
            _, invariant, solutions, equation = _solve_parameters(task.frame, task.instruction, task.distribution,
                                                                  given)
        except VerificationError as exc:
            exc.details.setdefault("candidate", str(given))  # for the strategy's message
            raise
        yield Candidate(self.kind, invariant, type(self).__name__, equation=equation,
                        certificate={"candidate": str(given), "solutions": solutions})


def evt_invariant_check(frame: Frame, loop: WhileInstr, distribution: Distribution, invariant: Distribution
                        ) -> Tuple[Distribution, Distribution, List[Dict[str, str]], Verdict[object]]:
    """Deprecated (v0.7.0, removed in v0.8.0): the check of a candidate occupation invariant became the generator
    :class:`UserInput` of the strategy ``check_occupation_invariant``."""
    warnings.warn("evt_invariant_check is deprecated since v0.7.0 and removed in v0.8.0: the candidate the user gives "
                  "is the generator UserInput of the strategy check_occupation_invariant", DeprecationWarning,
                  stacklevel=2)
    return _solve_parameters(frame, loop, distribution, invariant)


__getattr__ = module_getattr(__name__, {}, since="v0.7.0", until="v0.8.0", removed={
    "is_evt_fixed_point": "is_evt_fixed_point was removed in v0.7.0 (#572): use "
                          "prodigy.analysis.loops.rules.operators.is_occupation_time_fixed_point(...), a Verdict",
})
