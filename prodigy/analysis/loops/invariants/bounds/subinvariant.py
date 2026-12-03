# pylint: disable=invalid-name
# Names follow the mathematics (nu, Phi).
r"""
Verification of user-provided EVT sub-invariants: the rule ``lower_induction``
(:mod:`prodigy.analysis.loops.rules.lower_induction`, which states the theorem) with its report, for the strategy
``evt_subinvariant`` and the CLI command ``evt_lower_bound``. A sub-invariant that is not proven raises
:class:`~prodigy.analysis.exceptions.VerificationError`, with the obligation that failed in its details.
"""
from __future__ import annotations

from fractions import Fraction

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.invariants.bounds.egcalc import directed_decimal
from prodigy.analysis.loops.rules.common import RuleResult
from prodigy.analysis.loops.rules.lower_induction import FINITE_MASS, NONNEG, SUBINVARIANCE, lower_induction
from prodigy.distribution.distribution import Distribution
from prodigy.util.color import Style


def _refusal(result: RuleResult, invariant: Distribution) -> VerificationError:
    """The error for the first obligation of ``lower_induction`` that is not proven."""
    failed = result.evidence.failed
    assert failed is not None
    data = result.evidence.data
    verdict = "refuted" if failed.verdict is False else "unknown"
    if failed.name == NONNEG:
        return VerificationError(f"Could not establish nu >= 0 ({failed.reason}).",
                                 details={"type": "evt_subinvariant", "condition": "nonnegative", "verdict": verdict,
                                          "subinvariant": str(invariant), "method": failed.reason,
                                          **data["negative"]})
    if failed.name == SUBINVARIANCE:
        return VerificationError(f"Could not establish nu <= Phi(nu) ({failed.reason}).",
                                 details={"type": "evt_subinvariant", "condition": "subinvariance", "verdict": verdict,
                                          "subinvariant": str(invariant), "difference": data["difference"],
                                          "method": failed.reason, **data["negative"]})
    assert failed.name == FINITE_MASS
    if failed.verdict is None:
        return VerificationError(f"Could not determine the mass of nu: {failed.reason}.")
    return VerificationError("nu has infinite mass; lower induction needs |nu| < inf.",
                             details={"type": "evt_subinvariant", "condition": "finite_mass", "verdict": "refuted",
                                      "subinvariant": str(invariant)})


def evt_subinvariant_verification(frame: Frame, loop: WhileInstr, state: ProgramState,
                                  invariant: Distribution) -> RuleResult:
    """Verify an EVT sub-invariant ``nu`` of finite mass for the loop on ``state`` (raises :class:`VerificationError`
    if the conditions cannot be established). The lower bound ``<nu>_{not G}`` on the output distribution of the loop
    is ``evidence.data["exit_part"]`` of the result; ``mass`` (``|nu|``), ``gap`` (``|Phi(nu)| - |nu|``, which bounds
    the mass that the lower bound misses) and ``exit_mass`` are there as well, and the obligations say how
    non-negativity was established."""
    report = frame.context.report
    report(f"{Style.YELLOW}Sub-invariant verification (lower induction) initiated...{Style.RESET}")
    result = lower_induction(frame, loop, state.dist, invariant)
    if result.evidence.failed is not None:
        raise _refusal(result, invariant)
    data = result.evidence.data
    how1, how2 = (o.reason for o in result.evidence.obligations[:2])
    report(f"{Style.OKGREEN}Sub-invariant verified:{Style.RESET} nu >= 0 [{how1}], nu <= Phi(nu) [{how2}], "
           f"|nu| = {data['mass']} < inf.")
    gap, exit_mass = data["gap"], data["exit_mass"]
    if gap is not None and exit_mass is not None:
        report(f"{Style.GREEN}Lower bound on the output distribution:{Style.RESET} {data['exit_part']}")
        report(f"{Style.GREEN}Termination probability in{Style.RESET} [{directed_decimal(exit_mass, False)}, "
               f"{directed_decimal(min(exit_mass + gap, Fraction(1)), True)}]   "
               f"(gap <= |Phi(nu)| - |nu| = {directed_decimal(gap, True)})")
    return result
