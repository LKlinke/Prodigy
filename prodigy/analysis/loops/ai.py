"""
The strategies ``ask-language-model-for-superinvariant`` and ``ask-language-model-for-subinvariant``: candidates from
a language model (:mod:`prodigy.analysis.ai_candidates`), each checked like one typed in by hand. The generator is
the language model (:class:`LanguageModelQuery`), the rule runs the strategy that checks a candidate of the form
(``check-occupation-invariant`` or ``check-finite-occupation-subinvariant``) on each one, and the stopping policy is
the number of attempts.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from prodigy.analysis.loops.api import (Bound, Candidate, CandidateKind, Delivers, LoopDecision, LoopOutcome,
                                        LoopStrategy, LoopTask, ParamSpec, StrategyTexts)
from prodigy.analysis.loops.registry import get_loop_strategy, register_loop_strategy
from prodigy.analysis.loops.common import InvariantRefutedError
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import Measure, function_of
from prodigy.distribution.printing import print_result


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _larger(lower: Measure, best: Measure) -> bool:
    """``|lower| > |best|``, if this is proven: ``|lower| <= |best|`` is refuted
    (:meth:`~prodigy.distribution.measure.Measure.has_mass_at_most`; masses with parameters may be incomparable, and an
    undecided comparison keeps the old candidate)."""
    return lower.has_mass_at_most(best).refuted


@dataclasses.dataclass
class _BestCandidate:
    """The proven candidate with the largest lower bound so far."""
    outcome: LoopOutcome
    entry: Dict[str, Any]
    """Its attempt in the log."""
    mass: str
    """Mass of its lower bound, printed."""


@dataclasses.dataclass(frozen=True)
class _Attempts:
    """The stopping policy of the language-model strategies: at most ``count`` answers of the model; the first proven
    candidate is final unless it is a subinvariant that misses mass, then the largest one is kept. ``form`` is the
    strategy that checks a candidate (one of :data:`~prodigy.analysis.ai_candidates.FORMS`)."""
    form: str
    count: int

    @property
    def kind(self) -> CandidateKind:
        return CandidateKind.FINITE_SUBINVARIANT if self.form == _SUBINVARIANT_CHECK else CandidateKind.SUPERINVARIANT

    def final(self, outcome: LoopOutcome) -> bool:
        return self.kind is not CandidateKind.FINITE_SUBINVARIANT or outcome.guarantee.kind == Bound.EXACT


_SUPERINVARIANT_CHECK = "check-occupation-invariant"
_SUBINVARIANT_CHECK = "check-finite-occupation-subinvariant"


class LanguageModelQuery:
    """The candidate generator ``LanguageModelQuery``: asks a language model attempt by attempt, with the candidates
    that did not help and Prodigy's verdict on them (:meth:`rejected`) and the best proven subinvariant so far
    (``best``), and tells it why a candidate was rejected. An answer without a candidate, or with one that the engine
    cannot read, costs an attempt; ``log``
    keeps every attempt, :attr:`entry` the current one. Iterating it again asks again."""

    def __init__(self, task: LoopTask, attempts: _Attempts):
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis import ai_candidates
        self.task, self.attempts = task, attempts
        self.provider = ai_candidates.get_provider()
        self.earlier: List[Tuple[str, str]] = []  # candidates that did not help, with Prodigy's verdict
        self.log: List[Dict[str, Any]] = []  # every attempt, for the certificate and the GUI
        self.best: Optional[_BestCandidate] = None

    @property
    def entry(self) -> Dict[str, Any]:
        """The log entry of the attempt that proposed the current candidate."""
        return self.log[-1]

    def rejected(self, candidate: str, verdict: str) -> None:
        """Tells the model in the next request that ``candidate`` did not help, and why."""
        self.earlier.append((candidate, verdict))

    def _request(self, attempt: int, variables: List[str], parameters: List[str]) -> str:
        """Asks the model once, for a larger sub-invariant if one is proven."""
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis import ai_candidates
        task, best = self.task, self.best
        proven = None
        if best is not None:
            proven = ai_candidates.Proven(best.entry["candidate"], best.mass,
                                          print_result(best.outcome.guarantee.residual).text or "")
        task.progress(attempt - 1, self.attempts.count, f"Asking {self.provider.model}"
                      + (" for a larger sub-invariant" if proven else ""))
        request = ai_candidates.prompt(self.attempts.form, str(task.prog_info.program),
                                       task.session.spell(task.instruction), variables, parameters,
                                       str(function_of(task.distribution, "a request for a candidate")),
                                       self.earlier, proven)
        return self.provider.ask(ai_candidates.SYSTEM_PROMPT, request)

    def _no_candidate(self, answer: str, reason: str) -> None:
        """An answer without an admissible candidate: rejected, and the model hears why."""
        entry, diagnostics = self.entry, self.provider.diagnostics
        entry["verdict"], entry["reason"] = "no_candidate", reason
        if not answer.strip() and diagnostics:
            entry["reason"] += (f" The model stopped with {diagnostics.get('stop_reason')} "
                                f"(content: {diagnostics.get('content', '?')}).")
        lines = answer.strip().splitlines()
        self.rejected(lines[-1][:200] if lines else "(empty answer)", entry["reason"])
        self.task.session.report(f"Rejected: {entry['reason']}")

    def refused(self, candidate: str, exc: Exception) -> None:
        """A candidate that does not parse or whose check failed: rejected, and the model gets the full details."""
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis import ai_candidates
        entry = self.entry
        message = str(exc) or type(exc).__name__
        details = _json_safe(getattr(exc, "details", None) or {})
        entry["verdict"] = details.get("verdict") if details.get("verdict") in ("refuted", "unknown") else "rejected"
        entry["reason"] = ai_candidates.describe_rejection(message, details)
        if details:
            entry["details"] = details
        self.rejected(candidate, f"{entry['reason']} {message}"
                      + (f" Details: {json.dumps(details)[:1000]}" if details else ""))
        self.task.session.report(f"Rejected {candidate}: {entry['reason']}")

    def __iter__(self) -> Iterator[Candidate[GeneratingFunction]]:
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis import ai_candidates
        program, report = self.task.prog_info.program, self.task.session.report
        variables = [str(v) for v in program.variables.keys()]
        parameters = [str(p) for p in program.parameters.keys()]
        for attempt in range(1, self.attempts.count + 1):
            try:
                answer = self._request(attempt, variables, parameters)
            except ai_candidates.AIRequestError as exc:
                if self.best is None:
                    raise
                # a proven subinvariant is in hand; a failed request for a larger one does not discard it
                self.log.append({"attempt": attempt, "answer": "", "candidate": None, "verdict": "error",
                                 "reason": str(exc)})
                report(f"Request {attempt} failed, keeping the sub-invariant of attempt "
                       f"{self.best.entry['attempt']}: {exc}")
                return
            self.log.append({"attempt": attempt, "answer": answer.strip()[-2000:], "candidate": None,
                             **self.provider.diagnostics})
            report(f"Answer {attempt} of {self.provider.model}:\n{answer.strip()[-2000:] or '(no text)'}")
            try:
                candidate = ai_candidates.candidate_from_answer(answer, variables + parameters)
            except ai_candidates.CandidateError as exc:
                self._no_candidate(answer, str(exc))
                continue
            self.entry["candidate"] = candidate
            try:
                value = self.task.config.factory.parse(candidate, *variables)
            except Exception as exc:  # pylint: disable=broad-except  # the engine cannot read it: a failed attempt
                self.refused(candidate, exc)
                continue
            yield Candidate(self.attempts.kind, value, candidate, type(self).__name__)


def _each_checked(task: LoopTask, candidates: Iterable[Candidate[GeneratingFunction]], attempts: _Attempts, _: None
                  ) -> LanguageModelQuery:
    """The strategy of the form on each candidate of the model, like a candidate typed in by hand; a candidate that
    does not pass its check is rejected, with the reason for the model."""
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis import ai_candidates
    assert isinstance(candidates, LanguageModelQuery)
    model, form, report = candidates, attempts.form, task.session.report
    target = get_loop_strategy(form)
    for proposed in model:
        candidate, entry = proposed.text, model.entry
        # The candidate goes through the same check as one typed in by hand.
        attempt_task = dataclasses.replace(task, strategy=target,
                                           decision=LoopDecision(form, {ai_candidates.TARGET_PARAMS[form]: candidate}))
        try:
            outcome = target.run(attempt_task)
        except Exception as exc:  # pylint: disable=broad-except  # any failed check rejects the candidate
            model.refused(candidate, exc)
            continue
        entry["verdict"] = "proven"
        if attempts.final(outcome):
            model.best = _BestCandidate(outcome, entry, "0")
            break  # nothing to improve: exact, or an invariant
        mass = print_result(outcome.state.dist.mass()).text or ""
        entry["mass"], entry["missing_mass"] = mass, print_result(outcome.guarantee.residual).text
        if model.best is not None and not _larger(outcome.state.dist, model.best.outcome.state.dist):
            entry["verdict"] = "not_larger"
            entry["reason"] = (f"Proven, but its lower bound has mass {mass}, not more than {model.best.mass} "
                               f"(attempt {model.best.entry['attempt']}).")
            model.rejected(candidate, entry["reason"])
            report(f"Not larger: {candidate}")
            continue
        model.best = _BestCandidate(outcome, entry, mass)
        report(f"Proven sub-invariant {candidate}: lower bound with mass {mass}, "
               f"missing mass {entry['missing_mass']}")
    if model.best is None:
        log = model.log
        raise InvariantRefutedError(
            f"None of {attempts.count} answers of {model.provider.model} gave a candidate that passed Prodigy's "
            f"check. Last reason: {log[-1].get('reason', 'none')[:300] if log else 'none'}",
            details={"type": "ai_attempts", "provider": model.provider.name, "model": model.provider.model,
                     "attempts": log})
    return model


def _ai_outcome(task: LoopTask, model: LanguageModelQuery) -> LoopOutcome:
    """The outcome of the chosen candidate, with the history of all attempts."""
    del task
    assert model.best is not None
    outcome, chosen, log, provider = model.best.outcome, model.best.entry, model.log, model.provider
    proofs = sum(1 for entry in log if entry.get("verdict") in ("proven", "not_larger"))
    outcome.certificate["ai"] = {"provider": provider.name, "model": provider.model, "attempts": chosen["attempt"],
                                 "asked": len(log), "candidate": chosen["candidate"], "answer": chosen["answer"],
                                 "history": [entry for entry in log if entry is not chosen]}
    outcome.messages.append(f"Candidate proposed by {provider.model} (attempt {chosen['attempt']} of {len(log)}), "
                            "checked by Prodigy"
                            + (f"; the largest of {proofs} proven sub-invariants." if proofs > 1 else "."))
    return outcome


_ATTEMPTS = ParamSpec("attempts", "int", "Attempts", prompt="Number of attempts: ", default=3, minimum=1,
                      help="How often the model is asked in total: again after a rejected candidate, and "
                           "after a proven subinvariant for a larger one.")

register_loop_strategy(LoopStrategy(
    name="ask-language-model-for-superinvariant",
    texts=StrategyTexts(
        title="Ask a language model for an occupation invariant",
        description="A language model proposes an occupation invariant, a fixed point of the occupation-time step. "
                    "Prodigy checks every candidate exactly, like one typed in by hand (Check occupation "
                    "invariant), and tells the model why a candidate was rejected. Needs an API key in the "
                    "environment of prodigy (see docs/gui.md).",
        summary="Like Check occupation invariant, with candidates from a language model that Prodigy checks: an "
                "upper bound, exact with finite mass; you provide an API key; one model request per attempt.",
        outcome="exact or upper bound"),
    group="upper_bound",
    soundness=Bound.UPPER,
    delivers=(Delivers(Bound.EXACT, "a candidate has non-negative coefficients and finite mass"),
              Delivers(Bound.UPPER, "a candidate has non-negative coefficients")),
    params=(_ATTEMPTS,),
    generator=LanguageModelQuery,
    rule=_each_checked,
    stop=lambda task: _Attempts(_SUPERINVARIANT_CHECK, task.param("attempts")),
    outcome=_ai_outcome,
))

register_loop_strategy(LoopStrategy(
    name="ask-language-model-for-subinvariant",
    texts=StrategyTexts(
        title="Ask a language model for a finite occupation subinvariant",
        description="A language model proposes a finite occupation subinvariant. Prodigy checks every candidate "
                    "exactly, like one typed in by hand (Check finite occupation subinvariant), and tells the model "
                    "why a candidate was rejected. After a proven subinvariant, it asks for a larger one while "
                    "attempts are left and keeps the one with the largest lower bound. Needs an API key in the "
                    "environment of prodigy (see docs/gui.md).",
        summary="Like Check finite occupation subinvariant, with candidates from a language model that Prodigy "
                "checks: a lower bound without termination assumption; you provide an API key; one model request "
                "per attempt.",
        outcome="lower bound"),
    group="lower_bound",
    soundness=Bound.LOWER,
    delivers=(Delivers(Bound.LOWER, "a candidate subinvariant is proven"),
              Delivers(Bound.EXACT, "a candidate subinvariant misses no mass")),
    params=(_ATTEMPTS,),
    generator=LanguageModelQuery,
    rule=_each_checked,
    stop=lambda task: _Attempts(_SUBINVARIANT_CHECK, task.param("attempts")),
    outcome=_ai_outcome,
))
