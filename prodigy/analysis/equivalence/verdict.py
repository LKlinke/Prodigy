"""
Sound verdicts for the comparison of two programs (``prodigy check_equality`` and the GUI's Compare mode).

:func:`~prodigy.analysis.loops.invariants.second_order.check_equivalence` compares the second-order generating functions
of two programs: it runs both on a test distribution that stands for every input at once. Its answer is only as good as
the two analyses behind it. If a loop was handled by an invariant (``upper_bound_by_second_order_superinvariant``), the
computed output is an upper bound that is exact only if the loop terminates almost surely; if it was unrolled, the
output is a lower bound. This module turns the raw answer into a verdict that never claims more than was proven:

* ``equivalent``: the check proved equality, and both analyses were exact.
* ``not_equivalent``: only with a *witness*, a concrete output state on a concrete input where the
  probabilities of the two programs provably differ (their sound intervals are disjoint, see
  :func:`find_witness`). A raw "not equal" of the check is not enough: it may come from an
  approximation, or from programs that declare different variables.
* ``unknown``: everything else, with the reason. A "not implemented" of the analysis stays a
  "not implemented"; it never becomes "not equivalent".

If equality was proven while one side is only a bound, the verdict is ``unknown`` and ``relation``
says what was proven, e.g. ``first_below_second``: for every input, the output distribution of the
first program lies coefficient-wise below that of the second (equal if its loops terminate almost
surely).

:func:`compare` runs the whole comparison (check, witness search, verdict); the command line uses
it, the GUI combines :func:`run_check`, :func:`analyse_on_input`, :func:`find_witness` and :func:`decide`
with a time limit for the witness search (:func:`prodigy.web.compare.run_equivalence`).

The case analysis lives here and uses only the :class:`~prodigy.distribution.Distribution`
interface and exact SymPy arithmetic on the coefficients the engines print, so it is the same for
every engine.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Mapping, Optional, Tuple, Union, assert_never


# re-exported: the web reads both from the verdict (`as` makes the re-export explicit, #379)
from prodigy.analysis.loops.invariants.second_order import (  # pylint: disable=unused-import,useless-import-alias
    DifferentVariablesError as DifferentVariablesError, different_variables as different_variables)
from prodigy.analysis.loops import witness as witnesses
from prodigy.analysis.loops.api import Bound
from prodigy.analysis.loops.invariants.second_order import Different, Equal, Undecided
from prodigy.distribution.values import Proven, Refuted, Undecided as UndecidedVerdict, Verdict
# re-exported: the front ends read them from the verdict (`as` makes the re-export explicit, #379)
from prodigy.analysis.loops.witness import (  # pylint: disable=unused-import,useless-import-alias
    WITNESS_TERMS as WITNESS_TERMS, Side as Side, find_witness as find_witness, show_valuation as show_valuation)

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.analysis.context import Analyzer
    from prodigy.analysis.session import AnalysisSession
    from prodigy.language import Program

EQUIVALENT = "equivalent"
NOT_EQUIVALENT = "not_equivalent"
UNKNOWN = "unknown"
VERDICTS = (EQUIVALENT, NOT_EQUIVALENT, UNKNOWN)

FIRST_BELOW_SECOND = "first_below_second"
SECOND_BELOW_FIRST = "second_below_first"


@dataclass(frozen=True)
class Failed:
    """The second-order check raised; ``error`` says why (``type``, ``message``, maybe ``details``)."""
    error: Dict[str, Any]
    name: ClassVar[str] = "failed"


CheckAnswer = Union[Equal, Different, Undecided, Failed]
"""What the second-order check found: its raw answer (:data:`~prodigy.analysis.loops.invariants.second_order.
EquivalenceAnswer`), or :class:`Failed`."""


@dataclass
class CheckOutcome:
    """What the second-order check (:func:`check_equivalence`) found, before any verdict.

    ``answer`` is :class:`Equal` (equality proven for the computed distributions), :class:`Different` (the solver
    found no way to make them equal), :class:`Undecided` (neither), or :class:`Failed` (the check raised).
    ``kinds`` are the bound kinds (:class:`Bound`) of the analyses of the first and the second program inside the
    check. ``constraints`` are the parameter values the answer holds under: those of :class:`Equal`, else those
    under which the invariants of the loops were verified (empty for a difference)."""

    answer: CheckAnswer
    kinds: Tuple[str, str] = (Bound.EXACT, Bound.EXACT)
    constraints: List[Dict[str, str]] = field(default_factory=list)
    time: float = 0.0

    @property
    def counterexample(self) -> Optional[Dict[str, int]]:
        """The input of a :class:`Different` answer (variable values), or None."""
        if isinstance(self.answer, Different) and self.answer.counterexample.valuations:
            return self.answer.shown()
        return None

    @property
    def difference(self) -> Optional[str]:
        """The difference of the two outputs of an :class:`Undecided` answer, or None."""
        return str(self.answer.difference) if isinstance(self.answer, Undecided) else None

    @property
    def error(self) -> Optional[Dict[str, Any]]:
        """Why the check failed (:class:`Failed`), or None."""
        return self.answer.error if isinstance(self.answer, Failed) else None

    def to_json(self) -> Dict[str, Any]:
        return {
            "answer": self.answer.name,
            "first": self.kinds[0],
            "second": self.kinds[1],
            "constraints": self.constraints,
            "counterexample": self.counterexample,
            "difference": self.difference,
            "error": self.error,
            "time": round(self.time, 6),
        }


def _failure(exc: BaseException) -> Dict[str, Any]:
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.values import error_type
    from prodigy.analysis.loops.api import DecisionRequired
    # a NonFiniteMarginalError of the check arrives as CheckNotImplemented, a NotImplementedError
    error: Dict[str, Any] = {"type": error_type(exc), "message": str(exc) or type(exc).__name__}
    if isinstance(exc, DifferentVariablesError):
        error["type"] = "variables"
    if isinstance(exc, DecisionRequired):
        error.update(type="decision", **exc.to_json())
    details = getattr(exc, "details", None)
    if isinstance(details, dict) and details:
        error["details"] = {key: value for key, value in details.items() if key != "invariant"}
        if details.get("verdict") in ("refuted", "unknown"):
            error["verdict"] = details["verdict"]
    return error


def _loop_constraints(session: "AnalysisSession") -> List[Dict[str, str]]:
    """Parameter values under which the invariants of the loops were verified (#84: the check of a
    parametrised invariant finds them, the comparison afterwards does not see them)."""
    found: List[Dict[str, str]] = []
    for record in session.loop_records.values():
        for certificate in record.certificates:
            for constraint in certificate.get("constraints") or []:
                if constraint and constraint not in found:
                    found.append(dict(constraint))
    return found


def run_check(program: "Program", other: "Program", session: "AnalysisSession",
              other_decisions: Optional[Mapping[str, Any]] = None) -> CheckOutcome:
    """Runs the second-order check of ``program`` against ``other`` in ``session`` (which must be
    active, with its configuration) and records the bound kind of each analysis. Never raises for
    analysis errors: they end up in a :class:`Failed` answer. With ``other_decisions`` the loops of
    ``other`` are decided by their own ids (:meth:`AnalysisSession.other_program`); without, they are
    looked up among the loops of ``program``."""
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.loops.invariants.second_order import check_equivalence

    kinds: List[str] = []
    analyzer = _recording_analyzer(session, other, other_decisions, kinds)
    start = time.perf_counter()
    try:
        answer = check_equivalence(program, other, session.config, analyzer)
    except Exception as exc:  # pylint: disable=broad-except
        return CheckOutcome(Failed(_failure(exc)), time=time.perf_counter() - start,
                            constraints=_loop_constraints(session))
    # check_equivalence analyses the second program first
    second, first = (kinds + [Bound.EXACT, Bound.EXACT])[:2]
    elapsed = time.perf_counter() - start
    constraints = (answer.shown() or _loop_constraints(session)) if isinstance(answer, Equal) else []
    return CheckOutcome(answer, (first, second), constraints, elapsed)


def _recording_analyzer(session: "AnalysisSession", other: "Program", other_decisions: Optional[Mapping[str, Any]],
                        kinds: List[str]) -> "Analyzer":
    """The forward analysis for the check, each call in a sub-analysis whose bound kind is appended to ``kinds``;
    the loops of ``other`` are decided by ``other_decisions`` if given (see :func:`run_check`)."""
    from prodigy.analysis.analyzer import analyzer_in  # pylint: disable=import-outside-toplevel
    semantics = analyzer_in(session)

    def analyzer(*args: Any) -> Any:
        own = other_decisions is not None and getattr(args[1], "program", None) is other
        decided = session.other_program(other, other_decisions) if own else contextlib.nullcontext()
        with decided, session.sub_analysis("equivalence check") as scope:
            outcome = semantics(*args)
        kinds.append(scope.kind)
        return outcome

    return analyzer


# ---------------------------------------------------------------------------------------
# Witnesses
# ---------------------------------------------------------------------------------------


def analyse_on_input(program: "Program", state: Dict[str, int], session: "AnalysisSession") -> Side:
    """:func:`~prodigy.analysis.loops.witness.analyse_on_input` with the forward analysis."""
    from prodigy.analysis.analyzer import analyzer_in  # pylint: disable=import-outside-toplevel
    return witnesses.analyse_on_input(program, state, session, analyzer_in(session))


def search_witness(program: "Program", other: "Program", session: "AnalysisSession",
                   state: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """:func:`~prodigy.analysis.loops.witness.search_witness` with the forward analysis."""
    from prodigy.analysis.analyzer import analyzer_in  # pylint: disable=import-outside-toplevel
    return witnesses.search_witness(program, other, session, state, analyzer_in(session))


# ---------------------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------------------

_KIND_WORDS = {Bound.LOWER: "a lower bound (unrolling)", Bound.UPPER: "an upper bound (by a superinvariant)",
               Bound.UNKNOWN: "an approximation without guarantee"}


def _relation(check: CheckOutcome) -> Optional[str]:
    """What proven equality of the computed distributions means if one of them is a bound."""
    kinds = check.kinds
    if kinds in ((Bound.UPPER, Bound.EXACT), (Bound.EXACT, Bound.LOWER)):
        return FIRST_BELOW_SECOND
    if kinds in ((Bound.EXACT, Bound.UPPER), (Bound.LOWER, Bound.EXACT)):
        return SECOND_BELOW_FIRST
    return None


def _failure_reason(error: Dict[str, Any]) -> str:
    message = error.get("message", "")
    kind = error.get("type")
    if kind == "NotImplementedError" or "not implemented" in message.lower():
        return f"Not implemented: {message}"
    if kind == "decision":
        return f"The check needs a strategy for a loop: {message}"
    if error.get("verdict") == "refuted":
        return f"The invariant chosen for a loop was refuted while checking it: {message}"
    if error.get("verdict") == "unknown":
        return f"The invariant chosen for a loop could not be proven: {message}"
    return f"The check failed: {message}"


def _proven_relation_reason(check: CheckOutcome, relation: str) -> str:
    lower, upper = ("A", "B") if relation == FIRST_BELOW_SECOND else ("B", "A")
    first, second = check.kinds
    bounded = "A" if first != Bound.EXACT else "B"
    kind = first if bounded == "A" else second
    tail = (f"They are equal if the loops of program {bounded} terminate almost surely, which Prodigy does not "
            "check." if kind == Bound.UPPER else
            "Equality is not proven: the unrolled loops may still contribute more mass.")
    return (f"Proven for every input: the output distribution of program {lower} is coefficient-wise at most "
            f"that of program {upper}, because the analysis of program {bounded} is "
            f"{_KIND_WORDS[kind]}. {tail}")


@dataclass(frozen=True)
class EquivalenceVerdict:
    """The verdict of a comparison (:func:`decide`): ``verdict`` is proven (equivalent), refuted (not equivalent,
    with the witness) or undecided, each with its reason. ``relation`` is what was proven if only one direction
    was (e.g. :data:`FIRST_BELOW_SECOND`), and ``constraints`` the parameter values it holds under."""

    verdict: Verdict[Dict[str, Any]]
    relation: Optional[str] = None
    constraints: List[Dict[str, str]] = field(default_factory=list)

    @property
    def name(self) -> str:
        """:data:`EQUIVALENT`, :data:`NOT_EQUIVALENT` or :data:`UNKNOWN`."""
        match self.verdict:
            case Proven():
                return EQUIVALENT
            case Refuted():
                return NOT_EQUIVALENT
            case UndecidedVerdict():
                return UNKNOWN
            case _:
                assert_never(self.verdict)

    @property
    def reason(self) -> str:
        return self.verdict.reason

    def because(self, more: str) -> "EquivalenceVerdict":
        """The same verdict with ``more`` added to its reason."""
        return replace(self, verdict=self.verdict.because(more))

    def to_json(self) -> Dict[str, Any]:
        """``verdict``, ``reason``, ``relation`` and ``constraints``; the witness is reported next to it."""
        return {"verdict": self.name, "reason": self.reason, "relation": self.relation,
                "constraints": self.constraints}


def decide(check: CheckOutcome, witness: Optional[Dict[str, Any]], *,
           variables_differ: Optional[str] = None, input_tips: bool = True) -> EquivalenceVerdict:
    """The verdict from the check and an optional witness; see the module documentation for the rules.
    ``input_tips`` adds what to try if no witness was found (for a caller whose input can be chosen and is
    conditioned on observations)."""
    if witness is not None:
        # the witness itself (input, output state, probabilities) is shown next to the verdict, not repeated here
        reason = "The programs give provably different probabilities to an output state (witness below)."
        if isinstance(check.answer, Failed):
            reason += f" The check for all inputs did not finish: {_failure_reason(check.answer.error)}"
        return EquivalenceVerdict(Refuted(reason, witness))
    if variables_differ:
        return _unknown(check, variables_differ)
    match check.answer:
        case Failed(error=error):
            return _unknown(check, _failure_reason(error))
        case Equal():
            return _decide_equal(check)
        case Different():
            return _unknown(check, _different_reason(check, input_tips))
    return _unknown(check, "The check could neither prove nor refute that the generating functions are equal "
                           "(their difference is shown below).")


def _unknown(check: CheckOutcome, reason: str, relation: Optional[str] = None) -> EquivalenceVerdict:
    return EquivalenceVerdict(UndecidedVerdict(reason), relation, check.constraints)


def _decide_equal(check: CheckOutcome) -> EquivalenceVerdict:
    """The verdict on a check that proved the computed distributions equal: equivalent if both analyses were
    exact, else what one direction proves (:func:`_relation`), or nothing."""
    if check.kinds == (Bound.EXACT, Bound.EXACT):
        reason = ("Proven: both programs have the same output distribution for every input"
                  + (" for the parameter values below." if check.constraints else "."))
        return EquivalenceVerdict(Proven(reason), None, check.constraints)
    relation = _relation(check)
    if relation is not None:
        return _unknown(check, _proven_relation_reason(check, relation), relation)
    return _unknown(check, "The computed distributions are equal, but both analyses are approximations "
                           f"({check.kinds[0]} and {check.kinds[1]}), so this proves nothing.")


def _different_reason(check: CheckOutcome, input_tips: bool) -> str:
    """Why a raw "different" of the check without a witness proves nothing."""
    first, second = check.kinds
    if first == Bound.EXACT and second == Bound.EXACT:
        reason = ("The check found the generating functions to differ, but no witness was confirmed: no output "
                  "state on the input shown has provably different probabilities.")
        if input_tips:
            reason += (" Try the input of the counterexample, or turn off conditioning on observations (the "
                       "check compares the outputs before conditioning).")
        return reason
    return ("The computed distributions differ, but one of them is "
            f"{_KIND_WORDS.get(first if first != Bound.EXACT else second, 'a bound')}, "
            "and no output state on the input shown has provably different probabilities.")


# ---------------------------------------------------------------------------------------
# The whole comparison (the command line)
# ---------------------------------------------------------------------------------------

@dataclass
class Comparison:
    """The outcome of :func:`compare`: the check, the witness (if any), the verdict (:func:`decide`)
    and the input on which the witness was searched (variable values; absent variables are 0)."""

    check: CheckOutcome
    witness: Optional[Dict[str, Any]]
    verdict: EquivalenceVerdict
    input: Dict[str, int] = field(default_factory=dict)


def compare(program: "Program", other: "Program", session: "AnalysisSession") -> Comparison:
    """Compares two programs soundly: the second-order check for every input (:func:`run_check`), then,
    unless it proved the computed distributions equal (no witness can exist then), a witness search on
    the input of its counterexample (or on the input where every variable is 0), and the verdict
    (:func:`decide`). ``session`` must be active, with its configuration; its decision provider decides
    the loops. Never raises for analysis errors."""
    differ = different_variables(program, other)
    if differ is not None:
        check = CheckOutcome(Failed({"type": "variables", "message": differ}))
        return Comparison(check, None, decide(check, None, variables_differ=differ))
    unproven = len(session.unproven_conditions)
    check = run_check(program, other, session)
    state = dict(check.counterexample or {})
    witness = None if isinstance(check.answer, Equal) else search_witness(program, other, session, state)
    # the witness search takes the counterexample's input and compares before conditioning already
    verdict = decide(check, witness, input_tips=False)
    if verdict.name == UNKNOWN and session.unproven_conditions[unproven:]:
        # e.g. a generating function of sample_pgf that is not proven to be one (#424)
        verdict = verdict.because(" ".join(session.unproven_conditions[unproven:]))
    return Comparison(check, witness, verdict, state)
