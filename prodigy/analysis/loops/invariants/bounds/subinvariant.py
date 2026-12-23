# pylint: disable=invalid-name
# Names follow the mathematics (nu).
r"""
Verification of user-provided finite occupation subinvariants: the rule ``lower_bound_by_finite_subinvariant``
(:mod:`prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant`, which states the theorem) with its report,
for the strategy ``check-finite-occupation-subinvariant``. A subinvariant that is not proven
raises :class:`~prodigy.analysis.exceptions.VerificationError`, with the premise that failed in its details.
"""
from __future__ import annotations

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.api import Bound
from prodigy.analysis.loops.rules.common import BODY, RuleOutcome, negative_coefficient
from prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant import (NON_NEGATIVE, SUBINVARIANCE,
                                                                             lower_bound_by_finite_subinvariant,
                                                                             require_covered_body)
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import GFMeasure, Measure, function_of
from prodigy.distribution.printing import print_result
from prodigy.distribution.values import NegativeCoefficient, Verdict
from prodigy.util.color import Style


def _no_measure(sign: Verdict[NegativeCoefficient], invariant: GeneratingFunction) -> VerificationError:
    """The error for a candidate that is not proven to be a measure, for the reason ``sign``: no rule applies."""
    return VerificationError(f"Could not establish nu >= 0 ({sign.reason}).",
                             details={"type": "check-finite-occupation-subinvariant", "condition": "nonnegative",
                                      "verdict": "refuted" if sign.refuted else "unknown",
                                      "subinvariant": str(invariant), "method": sign.reason,
                                      **negative_coefficient(sign)})


def _refusal(result: RuleOutcome, invariant: GeneratingFunction) -> VerificationError:
    """The error for the first premise of ``lower_bound_by_finite_subinvariant`` that is not proven (nu is a measure, so
    it is one of the three below)."""
    name = result.failed
    assert name is not None
    failed, data = result.verdicts[name], result.values
    verdict = "refuted" if failed.refuted else "unknown"
    if name == SUBINVARIANCE:
        difference = function_of(data["image"], "the difference of a candidate and its step") - invariant
        return VerificationError(f"Could not establish nu <= occupation_time_step(nu) ({failed.reason}).",
                                 details={"type": "check-finite-occupation-subinvariant", "condition": "subinvariance",
                                          "verdict": verdict,
                                          "subinvariant": str(invariant), "difference": str(difference),
                                          "method": failed.reason, **data["negative"]})
    if name == BODY:
        return VerificationError(f"No lower bound: {failed.reason}, so "
                                 "nu <= occupation_time_step(nu) is not shown for the exact step.",
                                 details={"type": "check-finite-occupation-subinvariant", "condition": "body",
                                          "verdict": verdict, "subinvariant": str(invariant)})
    if failed.undecided:
        return VerificationError(f"Could not determine the mass of nu: {failed.reason}.")
    return VerificationError("nu has infinite mass; lower_bound_by_finite_subinvariant needs |nu| < inf.",
                             details={"type": "check-finite-occupation-subinvariant", "condition": "finite_mass",
                                      "verdict": "refuted",
                                      "subinvariant": str(invariant)})


def check_finite_occupation_subinvariant(frame: Frame, loop: WhileInstr, state: ProgramState[Measure],
                                         invariant: GeneratingFunction) -> RuleOutcome:
    """Verify a finite occupation subinvariant ``nu`` for the loop on ``state`` (raises :class:`VerificationError`
    if the premises cannot be established). The lower bound ``<nu>_{not G}`` on the output distribution of the loop
    is ``values["exit_part"]`` of the result; ``mass`` (``|nu|``), ``gap`` (``|occupation_time_step(nu)| - |nu|``,
    which bounds the mass that the lower bound misses) and ``exit_mass`` (results of the language, or None if not
    proven finite) are there as well, and the verdicts say how
    non-negativity was established."""
    report = frame.context.report
    report(f"{Style.YELLOW}Subinvariant verification (lower_bound_by_finite_subinvariant) initiated...{Style.RESET}")
    require_covered_body(frame.program.program, loop)  # said first, whatever the candidate is
    nu = GFMeasure.from_function(invariant)
    if not isinstance(nu, Measure):
        raise _no_measure(nu, invariant)
    result = lower_bound_by_finite_subinvariant(frame, loop, state.dist, nu)
    if result.failed is not None:
        raise _refusal(result, invariant)
    data = result.values
    how1, how2 = result.verdicts[NON_NEGATIVE].reason, result.verdicts[SUBINVARIANCE].reason
    report(f"{Style.OKGREEN}Subinvariant verified:{Style.RESET} nu >= 0 [{how1}], nu <= occupation_time_step(nu) "
           f"[{how2}], |nu| = {data['mass']} < inf.")
    report(f"{Style.GREEN}Lower bound on the output distribution:{Style.RESET} {data['exit_part']}")
    exit_mass = data["exit_mass"]
    if exit_mass is not None:
        report(f"{Style.GREEN}Termination probability at least{Style.RESET} {print_result(exit_mass).text}")
    if result.guarantee.kind == Bound.EXACT:
        report(f"{Style.GREEN}The lower bound is exact{Style.RESET} (|occupation_time_step(nu)| = |nu|)")
    else:
        report(f"{Style.GREEN}The lower bound misses at most{Style.RESET} "
               f"{print_result(result.guarantee.residual).text}")
    return result
