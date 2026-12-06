# pylint: disable=invalid-name
# Names follow the mathematics (nu).
r"""
Verification of user-provided finite occupation subinvariants: the rule ``lower_bound_by_finite_subinvariant``
(:mod:`prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant`, which states the theorem) with its report,
for the strategy and the CLI command ``check_finite_occupation_subinvariant``. A subinvariant that is not proven
raises :class:`~prodigy.analysis.exceptions.VerificationError`, with the premise that failed in its details.
"""
from __future__ import annotations

import warnings
from fractions import Fraction

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.loops.invariants.bounds.egcalc import directed_decimal
from prodigy.analysis.loops.rules.common import RuleOutcome
from prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant import (NON_NEGATIVE, SUBINVARIANCE,
                                                                             lower_bound_by_finite_subinvariant)
from prodigy.distribution.distribution import Distribution
from prodigy.util.color import Style


def _refusal(result: RuleOutcome, invariant: Distribution) -> VerificationError:
    """The error for the first premise of ``lower_bound_by_finite_subinvariant`` that is not proven (the body of a
    loop-free loop is analysed exactly, so it is one of the three below)."""
    name = result.failed
    assert name is not None
    failed, data = result.verdicts[name], result.values
    verdict = "refuted" if failed.refuted else "unknown"
    if name == NON_NEGATIVE:
        return VerificationError(f"Could not establish nu >= 0 ({failed.reason}).",
                                 details={"type": "check_finite_occupation_subinvariant", "condition": "nonnegative",
                                          "verdict": verdict,
                                          "subinvariant": str(invariant), "method": failed.reason,
                                          **data["negative"]})
    if name == SUBINVARIANCE:
        return VerificationError(f"Could not establish nu <= occupation_time_step(nu) ({failed.reason}).",
                                 details={"type": "check_finite_occupation_subinvariant", "condition": "subinvariance",
                                          "verdict": verdict,
                                          "subinvariant": str(invariant), "difference": data["difference"],
                                          "method": failed.reason, **data["negative"]})
    if failed.undecided:
        return VerificationError(f"Could not determine the mass of nu: {failed.reason}.")
    return VerificationError("nu has infinite mass; lower_bound_by_finite_subinvariant needs |nu| < inf.",
                             details={"type": "check_finite_occupation_subinvariant", "condition": "finite_mass",
                                      "verdict": "refuted",
                                      "subinvariant": str(invariant)})


def check_finite_occupation_subinvariant(frame: Frame, loop: WhileInstr, state: ProgramState,
                                         invariant: Distribution) -> RuleOutcome:
    """Verify a finite occupation subinvariant ``nu`` for the loop on ``state`` (raises :class:`VerificationError`
    if the premises cannot be established). The lower bound ``<nu>_{not G}`` on the output distribution of the loop
    is ``values["exit_part"]`` of the result; ``mass`` (``|nu|``), ``gap`` (``|occupation_time_step(nu)| - |nu|``,
    which bounds the mass that the lower bound misses) and ``exit_mass`` are there as well, and the verdicts say how
    non-negativity was established."""
    report = frame.context.report
    report(f"{Style.YELLOW}Subinvariant verification (lower_bound_by_finite_subinvariant) initiated...{Style.RESET}")
    result = lower_bound_by_finite_subinvariant(frame, loop, state.dist, invariant)
    if result.failed is not None:
        raise _refusal(result, invariant)
    data = result.values
    how1, how2 = result.verdicts[NON_NEGATIVE].reason, result.verdicts[SUBINVARIANCE].reason
    report(f"{Style.OKGREEN}Subinvariant verified:{Style.RESET} nu >= 0 [{how1}], nu <= occupation_time_step(nu) "
           f"[{how2}], |nu| = {data['mass']} < inf.")
    gap, exit_mass = data["gap"], data["exit_mass"]
    if gap is not None and exit_mass is not None:
        report(f"{Style.GREEN}Lower bound on the output distribution:{Style.RESET} {data['exit_part']}")
        report(f"{Style.GREEN}Termination probability in{Style.RESET} [{directed_decimal(exit_mass, False)}, "
               f"{directed_decimal(min(exit_mass + gap, Fraction(1)), True)}]   "
               f"(gap <= |occupation_time_step(nu)| - |nu| = {directed_decimal(gap, True)})")
    return result


def evt_subinvariant_verification(frame: Frame, loop: WhileInstr, state: ProgramState,
                                  invariant: Distribution) -> RuleOutcome:
    """Deprecated (v0.7.0, removed in v0.8.0): renamed to :func:`check_finite_occupation_subinvariant`."""
    warnings.warn("evt_subinvariant_verification was renamed to check_finite_occupation_subinvariant in v0.7.0; the "
                  "old name is removed in v0.8.0", DeprecationWarning, stacklevel=2)
    return check_finite_occupation_subinvariant(frame, loop, state, invariant)
