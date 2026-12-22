"""
One case of the golden comparison: reads the case (JSON) on stdin, runs it with the ``prodigy`` on ``PYTHONPATH`` and
prints the result as JSON on stdout (``benchmarks/golden.py``, ``docs/source/examples.md``).

This file is copied from the working tree and run on both sides, so it uses only interfaces that exist on both:
``parse_program``, ``ForwardAnalysisConfig``, ``AnalysisSession(…).run().to_json()`` and, per kind, ``compare``,
``is_less_or_equal`` (``decide_le_verdict`` before v0.7.0), ``upper_bound_by_superinvariant`` (``park`` before) and the
provider hook of ``ai_candidates``. A side without the hyphenated loop-strategy names of v0.7.0 (#572) gets the decisions
under its names (:func:`_decisions`): with underscores from v0.7.0 development, the names of v0.6 before, so that a
case runs on a reference from before the renames too. An
exception is part of the output (``{"exc": …}``); a kind whose interface is missing on one side shows as
``{"missing": …}``, which the report counts as not comparable instead of as a difference. Nothing is masked here: the
raw output is kept, and ``golden.py`` masks it when it compares.
"""
# pylint: disable=import-outside-toplevel
import builtins
import json
import os
import sys
import tempfile
from typing import Any, Dict, List


def _config(case: Dict[str, Any], simplify: bool = True) -> Any:
    """The configuration of ``case``; ``simplify`` sets ``use_simplification`` where the checkout still has it (it
    was removed in v0.7.0, #572 PR 7b: printing always writes the canonical form)."""
    import attr
    from prodigy.analysis.config import ForwardAnalysisConfig
    engine = getattr(ForwardAnalysisConfig.Engine, case["engine"])
    if simplify and "use_simplification" in attr.fields_dict(ForwardAnalysisConfig):
        return ForwardAnalysisConfig(engine=engine, use_simplification=True)
    return ForwardAnalysisConfig(engine=engine)


_OLD_NAMES = {
    "check_program_equivalence": "invariant", "check_occupation_invariant": "evt_invariant",
    "rational_function_enumeration": "evt_synthesis", "check_finite_occupation_subinvariant": "evt_subinvariant",
    "linear_program_search": "evt_sandwich", "explore_occupation_times": "evt_iterate",
}
"""The loop strategies of v0.7.0 whose decision keeps its parameters under the old name (#572); ``iterate`` and the
language-model strategies are translated by :func:`_old_decision`."""


def _new_names() -> bool:
    """Whether this side knows the loop-strategy names of v0.7.0 (#572)."""
    import importlib.util
    return importlib.util.find_spec("prodigy.analysis.loops.iteration") is not None


def _hyphenated_names() -> bool:
    """Whether this side knows the hyphenated loop-strategy and parameter names of v0.7.0 (#572, decision 34)."""
    try:
        from prodigy.analysis.loops.registry import get_loop_strategy
        import prodigy.analysis.loops.builtin  # noqa: F401  pylint: disable=unused-import
        get_loop_strategy("linear-program-search")
    except (ImportError, KeyError):
        return False
    return True


def _underscored(decision: Any) -> Any:
    """``decision`` (``"name:k=v,…"`` or ``{"strategy": …, "params": {…}}``) with ``_`` for ``-`` in the strategy
    and parameter names, as in v0.7.0 development before decision 34 (``ai-sup`` and the like are short forms, which
    such a side does not know, so a case names the long names)."""
    if isinstance(decision, str):
        name, sep, rest = decision.partition(":")
        params = ",".join(f"{key.replace('-', '_')}={value}" for key, _, value
                          in (item.partition("=") for item in rest.split(",") if item))
        return name.replace("-", "_") + (sep + params if params else "")
    params = {str(key).replace("-", "_"): value for key, value in (decision.get("params") or {}).items()}
    return {**decision, "strategy": str(decision.get("strategy")).replace("-", "_"), "params": params}


def _old_decision(decision: Any) -> Any:
    """``decision`` (``"name:k=v,…"`` or ``{"strategy": …, "params": {…}}``) under the strategy names before v0.7.0
    (v0.7.0 removed them without aliases; the table of old and new names is in its release notes)."""
    decision = _underscored(decision)
    if isinstance(decision, str):
        name, _, rest = decision.partition(":")
        params = dict(item.split("=", 1) for item in rest.split(",") if item)
        old = _old_decision({"strategy": name, "params": params})
        spec = ",".join(f"{key}={value}" for key, value in old["params"].items())
        return f"{old['strategy']}:{spec}" if spec else old["strategy"]
    name, params = decision.get("strategy"), dict(decision.get("params") or {})
    if name == "iterate" and str(params.get("threshold", "")).strip():
        iterations = params.pop("iterations", None)
        if iterations is not None and str(iterations) != "unlimited":
            params["max_iterations"] = iterations
        return {**decision, "strategy": "mass_threshold", "params": params}
    if name == "iterate":
        return {**decision, "strategy": "unroll", "params": params}
    if name in ("ask_language_model_for_superinvariant", "ask_language_model_for_subinvariant"):
        form = "evt_subinvariant" if name.endswith("subinvariant") else "evt_invariant"
        return {**decision, "strategy": "ai_invariant", "params": {"form": form, **params}}
    return {**decision, "strategy": _OLD_NAMES.get(str(name), name), "params": params}


def _decisions(decisions: Dict[str, Any]) -> Dict[str, Any]:
    """The decisions of a case for this side: as they are on a side with the hyphenated names, with underscores on
    one from v0.7.0 development (:func:`_underscored`), :func:`_old_decision` on one from before v0.7.0."""
    if _hyphenated_names():
        return decisions
    translate = _underscored if _new_names() else _old_decision
    return {key: translate(value) for key, value in decisions.items()}


def analyse(case: Dict[str, Any]) -> Any:
    from prodigy.analysis.session import AnalysisSession
    from prodigy.language import parse_program
    source = case["source"]
    session = AnalysisSession(parse_program(source), source=source, config=_config(case),
                              decisions=_decisions(case["decisions"]), input_distribution=case.get("input"),
                              capture_output=True, record_steps=case.get("steps", True),
                              watches=case.get("watches", ["Pr[true]"]),
                              # only where a case sets it (the bench set): the other cases run as before
                              **({"coefficient_limit": case["coefficients"]} if "coefficients" in case else {}))
    return session.run().to_json()


def _menu_key(strategy: str) -> str:
    """The key of ``strategy`` in the interactive menu of this side: numbered by group since v0.7.0 (#572), the
    historic key 1 of the program-equivalence check (``invariant``) before."""
    try:
        from prodigy.analysis.loops.registry import menu_entries
        import prodigy.analysis.loops.builtin  # noqa: F401  pylint: disable=unused-import
    except ImportError:
        return "1"
    keys = [key for key, _, decision, _ in menu_entries()
            if decision.strategy.replace("_", "-") == strategy and not decision.params]
    return keys[0] if keys else "1"


def compare(case: Dict[str, Any]) -> Any:
    from prodigy.analysis.equivalence import verdict as eq
    from prodigy.analysis.session import AnalysisSession, InteractiveDecisions
    from prodigy.language import parse_program
    key = _menu_key("check-program-equivalence")
    replies = iter([reply for invariant in case["invariants"] for reply in (key, invariant)])
    builtins.input = lambda _=None: next(replies)
    config = _config(case, simplify=False)
    session = AnalysisSession(None, config=config, provider=InteractiveDecisions(remember=True),
                              parameter_synthesis="allow")
    first, second = (parse_program(case[key], "ppy") for key in ("first", "second"))
    with config.activate():
        result = eq.compare(first, second, session)
    return {"verdict": result.verdict.name, "relation": str(result.verdict.relation), "reason": result.verdict.reason,
            "answer": type(result.check.answer).__name__, "check": str(result.check.answer)[:2000],
            "error": str(result.check.error)}


def _witness(witness: Any) -> Any:
    if witness is None:
        return None
    state = witness.state if hasattr(witness, "state") else witness
    if state is None:
        return {"argument": getattr(witness, "argument", None)}
    # sorted: the state is the same whichever variable the decider looked at first
    return str(dict(sorted(dict(getattr(state, "valuations", state)).items())))


def _parse(config: Any) -> Any:
    """The factory's ``parse`` (since v0.7.0, #572) or ``from_expr`` (before)."""
    return getattr(config.factory, "parse", None) or getattr(config.factory, "from_expr")


def leq(case: Dict[str, Any]) -> Any:
    config = _config(case, simplify=False)
    functions = [_parse(config)(text, *case["variables"]) for text in (case["lhs"], case["rhs"])]
    # with_parameters since v0.7.0 (#572), set_parameters before
    lhs, rhs = ((getattr(function, "with_parameters", None) or getattr(function, "set_parameters"))(*case["parameters"])
                for function in functions)
    # is_less_or_equal since v0.7.0 (#572), decide_le_verdict before
    decide = getattr(lhs, "is_less_or_equal", None) or getattr(lhs, "decide_le_verdict", None)
    if decide is None:
        return {"missing": "Distribution.is_less_or_equal"}
    with config.activate():
        verdict = decide(rhs)
    return {"value": _three_valued(verdict), "reason": getattr(verdict, "reason", None),
            "witness": _witness(getattr(verdict, "witness", None))}


def _three_valued(verdict: Any) -> Any:
    """True, False or None: from the classes Proven, Refuted and Undecided (their ``proven`` and ``refuted`` are
    booleans, since v0.7.0), or from ``value`` before (where ``proven`` was a class method)."""
    if isinstance(getattr(verdict, "proven", None), bool):
        return True if verdict.proven else False if verdict.refuted else None
    return getattr(verdict, "value", getattr(verdict, "holds", "?"))


def superinvariant(case: Dict[str, Any]) -> Any:
    """``upper_bound_by_superinvariant`` on the loop ``{x = 0} [p] {c = c + k}`` with ``factor`` times its
    invariant (the kind ``park`` of the cases before v0.7.0 too)."""
    from prodigy.analysis.analyzer import frame_in
    from prodigy.analysis.instructionhandler.program_info import ProgramInfo
    from prodigy.analysis.session import AnalysisSession
    from prodigy.language import parse_program
    try:  # upper_bound_by_superinvariant since v0.7.0 (#572), park before
        from prodigy.analysis.loops.rules.upper_bound_by_superinvariant import (
            upper_bound_by_superinvariant as rule)
    except ImportError:
        try:
            from prodigy.analysis.loops.rules.park import park as rule
        except ImportError:
            return {"missing": "prodigy.analysis.loops.rules.upper_bound_by_superinvariant"}
    config = _config(case, simplify=False)
    p, k, factor = case["p"], case["k"], case["factor"]
    program = parse_program(f"x: nat;\nc: nat;\nwhile (x == 1) {{\n  {{ x = 0; }} [{p}] {{ c = c + {k}; }}\n}}\n")
    frame = frame_in(AnalysisSession.detached(config), ProgramInfo(program))
    start = _parse(config)("x", "x", "c")
    invariant = _parse(config)(f"({factor})*(x + {p})/(1 - (1 - {p})*c^{k})", "x", "c")
    with config.activate():
        try:  # the rule takes measures since v0.7.0 (#572), functions before
            from prodigy.distribution.measure import GFMeasure
            start, invariant = GFMeasure.from_function(start), GFMeasure.from_function(invariant)
        except ImportError:
            pass
        result = rule(frame, program.instructions[0], start, invariant)
    if hasattr(result, "verdicts"):  # RuleOutcome since v0.7.0 (#572), RuleResult with its evidence before
        obligations = [[name, _three_valued(verdict), verdict.reason] for name, verdict in result.verdicts.items()]
    else:
        obligations = [[o.name, o.verdict, o.reason] for o in result.evidence.obligations]
    return {"kind": str(result.guarantee.kind), "obligations": obligations}


def ai(case: Dict[str, Any]) -> Any:
    from prodigy.analysis import ai_candidates
    from prodigy.analysis.ai_candidates import AIRequestError, Provider
    from prodigy.analysis.session import AnalysisSession
    from prodigy.language import parse_program
    prompts: List[str] = []
    answers = case["answers"]

    def ask(_system: str, user: str) -> str:
        prompts.append(user)
        answer = answers[min(len(prompts) - 1, len(answers) - 1)]
        if isinstance(answer, dict):
            raise AIRequestError(answer["error"])
        return answer

    ai_candidates.get_provider = lambda env=None: Provider("fake", "fake-model", ask)
    progress: List[Any] = []
    source = case["source"]
    # the form is the strategy that checks the candidate: an occupation invariant or a finite subinvariant
    target = "subinvariant" if str(case["form"]).replace("_", "-") in (
        "check-finite-occupation-subinvariant", "evt-subinvariant") else "superinvariant"
    decision = {"strategy": f"ask-language-model-for-{target}", "params": {"attempts": str(case["attempts"])}}
    session = AnalysisSession(parse_program(source), source=source, config=_config(case),
                              decisions=_decisions({"0": decision}),
                              capture_output=True, progress_callback=progress.append)
    return {"result": session.run().to_json(), "prompts": prompts, "progress": progress}


KINDS = {"analyse": analyse, "compare": compare, "leq": leq, "superinvariant": superinvariant, "park": superinvariant,
         "ai": ai}


def main() -> None:
    case = json.loads(sys.stdin.read())
    # what the case prints (also natively, on file descriptor 1) goes into the output as "printed", so that stdout
    # stays one JSON document
    real = os.dup(1)
    with tempfile.TemporaryFile(mode="w+b") as printed:
        os.dup2(printed.fileno(), 1)
        try:
            out = KINDS[case["kind"]](case)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            out = {"exc": f"{type(exc).__name__}: {exc}"}
        finally:
            sys.stdout.flush()
            os.dup2(real, 1)
        printed.seek(0)
        text = printed.read().decode("utf-8", errors="replace")
    if text:
        out = {**out, "printed": text} if isinstance(out, dict) else {"output": out, "printed": text}
    sys.stdout.write(json.dumps(out, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
