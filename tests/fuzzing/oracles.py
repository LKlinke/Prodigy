"""
The checks of the fuzzing tests: one program, analysed on every engine, compared with each other and with the simulator (:mod:`prodigy.simulator`).

:func:`check_program` returns the list of disagreements; an empty list means the program passed.
"""
from __future__ import annotations

import contextlib
import copy
import math
import multiprocessing
import random
import re
import signal
import threading
import time
import traceback
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence
from unittest.mock import patch

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loops.api import Bound
from prodigy.analysis.session import AnalysisSession, compute_discrete_distribution
import sympy

from prodigy.distribution.measure import GFMeasure, MassKnowledge, Measure, function_of
from prodigy.distribution.gf.rules.equality import decide_equal, decide_equal_strings, sympify_engine_string
from prodigy.language.parser import parse_program
from prodigy.simulator import SimulationError, UnsupportedConstruct, compare, simulate
from tests.distribution.engines import TEST_ENGINES

Engine = ForwardAnalysisConfig.Engine


class ProgramTimeout(BaseException):
    """A program used up its time budget (:func:`time_budget`). A BaseException, so that the
    analysis's ``except Exception`` (errors end up in the result) does not swallow it."""


@contextlib.contextmanager
def time_budget(seconds: float) -> Iterator[None]:
    """
    Raises :class:`ProgramTimeout` in the block after ``seconds`` (wall clock, SIGALRM).

    pytest-timeout uses the same timer: its handler and remaining time are saved and restored, and
    the budget never outlasts it. Native code (the GiNaC bindings) is interrupted only when it
    returns to Python. Without SIGALRM (Windows) or outside the main thread there is no budget.
    """
    if not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_remaining, _ = signal.getitimer(signal.ITIMER_REAL)
    started = time.monotonic()

    def expire(_signum, _frame):
        raise ProgramTimeout(f"the program needs more than {seconds} s")

    signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, min(seconds, previous_remaining) if previous_remaining else seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_remaining:
            signal.setitimer(signal.ITIMER_REAL, max(previous_remaining - (time.monotonic() - started), 0.001))


MEMORY_LIMIT = 3 * 2**30
"""Bytes of heap a program run in :func:`isolated` may allocate (four xdist workers fit on a CI runner)."""


class ProgramCrash(Exception):
    """A program run in :func:`isolated` ended its process: out of memory, or killed by a signal."""


class ProgramError(Exception):
    """A program run in :func:`isolated` raised an exception; the message holds its traceback."""


def _limit_memory(limit: int) -> None:
    try:
        import resource  # pylint: disable=import-outside-toplevel
        resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    except (ImportError, ValueError, OSError):  # Windows, or a platform that does not enforce it
        pass


def _run_child(connection, function: Callable[..., Any], args: tuple, memory: int, seed: Any) -> None:
    _limit_memory(memory)
    random.seed(seed)
    try:
        value = function(*args)
    except MemoryError:
        message = ("crash", f"out of memory (more than {memory // 2**20} MiB)")
    except BaseException:  # pylint: disable=broad-exception-caught
        message = ("error", traceback.format_exc())
    else:
        message = ("ok", value)
    try:
        connection.send(message)
    except MemoryError:
        connection.send(("crash", f"out of memory (more than {memory // 2**20} MiB)"))
    connection.close()


def isolated(function: Callable[..., Any], *args: Any, seconds: float, memory: int = MEMORY_LIMIT,
             seed: Any = 0) -> Any:
    """
    ``function(*args)`` in a child process with a hard limit of ``seconds`` (wall clock) and
    ``memory`` bytes of heap (``RLIMIT_DATA``, enforced on Linux).

    Unlike :func:`time_budget`, this stops native code too (a SymPy or GiNaC computation on huge
    numbers that never returns to the interpreter) and an analysis that eats all memory, so one
    program cannot hang or kill the whole test run. Raises :class:`ProgramTimeout` when over time,
    :class:`ProgramCrash` when the child runs out of memory or dies, and :class:`ProgramError` with
    the child's traceback when ``function`` raises. ``function`` and ``args`` must be picklable;
    the child seeds :mod:`random` with ``seed``. Without the start method ``forkserver``
    (Windows) the call runs in this process under :func:`time_budget`.
    """
    if "forkserver" not in multiprocessing.get_all_start_methods():
        with time_budget(seconds):
            return function(*args)
    context = multiprocessing.get_context("forkserver")
    # the server imports Prodigy and runs a tiny program once; every child is a cheap fork of it, already warm
    context.set_forkserver_preload([__name__, f"{__package__}.forkserver_warm_up"])
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_run_child, args=(sender, function, args, memory, seed), daemon=True)
    process.start()
    sender.close()
    try:
        if not receiver.poll(seconds):
            raise ProgramTimeout(f"the program needs more than {seconds} s")
        try:
            kind, value = receiver.recv()
        except EOFError:
            process.join(5)
            raise ProgramCrash(f"the process ended with exit code {process.exitcode} "
                               f"(killed or out of memory)") from None
    finally:
        receiver.close()
        if process.is_alive():
            process.kill()
        process.join(5)
    if kind == "crash":
        raise ProgramCrash(value)
    if kind == "error":
        raise ProgramError(value)
    return value


@dataclass(frozen=True)
class Setup:
    """One analysis configuration."""
    name: str
    engine: Any


# every engine of the test suite (tests/distribution/engines.py)
SETUPS = tuple(Setup(e.name, e.engine) for e in TEST_ENGINES)
_NON_FINITE = ("nan", "zoo", "oo", "inf")


def analyse(source: str, syntax: str, setup: Setup, decisions: Mapping[str, Any]) -> Dict[str, Any]:
    """The JSON result of analysing ``source`` with ``setup``."""
    program = parse_program(source, syntax)
    config = ForwardAnalysisConfig(engine=setup.engine)
    session = AnalysisSession(program, source=source, config=config, decisions=dict(decisions),
                              capture_output=True, coefficient_limit=12)
    return session.run().to_json()


def _non_finite(text: Optional[str]) -> bool:
    if not text:
        return False
    tokens = set(text.replace("(", " ").replace(")", " ").replace("*", " ").replace("-", " ").split())
    return any(word in tokens for word in _NON_FINITE)


def _numbers(result: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    """The exact numbers of a result, keyed by what they are."""
    numbers: Dict[str, Optional[str]] = {}
    distribution = result.get("distribution") or {}
    numbers["distribution"] = distribution.get("closed_form")
    numbers["mass"] = distribution.get("mass")
    for query in result.get("queries", []):
        if query.get("kind") in ("probability", "expectation"):
            numbers[f"query {query.get('index')} {query.get('expr')}"] = query.get("value")
    return numbers


def check_measures(source: str, syntax: str = "ppy", decisions: Optional[Mapping[str, Any]] = None, *,
                   setups=SETUPS) -> List[str]:
    """
    Runs ``source`` with every setup and returns what is wrong with the measures of the run (#572): a measure that a
    statement computed from measures and that has a refuted sign, or a refuted finite mass although it is known to be
    finite; and a result with a guarantee whose measure is unproven. Such a measure is computed from a proven input, so
    it must be one. A run that ends with an error is checked up to there.
    """
    problems: List[str] = []
    image = GFMeasure._image  # pylint: disable=protected-access  # every statement on measures goes through it
    for setup in setups:
        made: Dict[str, GFMeasure] = {}

        def recorded(self, function, *others, into=made):
            result = image(self, function, *others)
            into.setdefault(f"{result} {result.mass_knowledge} {result.unproven_reason is None}", result)
            return result

        config = ForwardAnalysisConfig(engine=setup.engine)
        program = parse_program(source, syntax)
        session = AnalysisSession(program, source=source, config=config, decisions=dict(decisions or {}),
                                  capture_output=True, coefficient_limit=12)
        output: Sequence[Measure] = ()
        # pylint: disable-next=protected-access  # the output goes to the log, as in a run of the session
        with session._output(), patch.object(GFMeasure, "_image", recorded), contextlib.suppress(Exception):
            output = compute_discrete_distribution(program, GFMeasure.one(config.factory, *program.variables), config,
                                                   session=session)
        for measure in made.values():
            if measure.unproven_reason is not None:
                continue
            sign = function_of(measure, "a test").is_non_negative()
            if sign.refuted:
                problems.append(f"{setup.name}: the measure {measure} has a negative weight: {sign.reason}")
            if measure.mass_knowledge is MassKnowledge.FINITE and measure.has_finite_mass().refuted:
                problems.append(f"{setup.name}: the mass of {measure} is known to be finite, but it is infinite")
        for measure in output:
            if session.bound_kind != Bound.UNKNOWN and measure.unproven_reason is not None:
                problems.append(f"{setup.name}: guarantee {session.bound_kind}, but {measure.unproven_reason}")
    return problems


def check_program(source: str, syntax: str = "ppy", decisions: Optional[Mapping[str, Any]] = None, *,
                  setups=SETUPS, runs: int = 2000, seed: Any = 0,
                  report: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Analyses ``source`` with every setup and returns the disagreements:

    * a result with status ``ok`` that contains ``nan``, ``zoo`` or ``oo`` (#165);
    * two ``ok`` results whose distribution, mass or query values are provably different
      (:func:`~prodigy.distribution.gf.rules.equality.decide_equal_strings`), or that differ in the kind of
      guarantee (exact, lower, upper);
    * an ``ok`` result outside the confidence intervals of the simulation.

    Results with another status (e.g. a "not implemented" error on one engine) are incomplete, not
    wrong, and are not compared. ``report`` (if given) receives the results by setup.
    """
    decisions = decisions or {}
    problems: List[str] = []
    results = {setup.name: analyse(source, syntax, setup, decisions) for setup in setups}
    if report is not None:
        report.update(results)
    ok = {name: result for name, result in results.items() if result["status"] == "ok"}
    for name, result in ok.items():
        for what, value in _numbers(result).items():
            if _non_finite(value) and not (what.startswith("query") and value in ("oo", "inf", "\\infty")):
                problems.append(f"{name}: status ok, but {what} is {value}")
    names = _names(ok.values())
    reference_name = next(iter(ok), None)
    if reference_name is not None:
        reference = ok[reference_name]
        expected = _numbers(reference)
        for name, result in ok.items():
            if name == reference_name:
                continue
            if result["bounds"]["kind"] != reference["bounds"]["kind"]:
                problems.append(f"{name}: guarantee {result['bounds']['kind']}, "
                                f"{reference_name}: {reference['bounds']['kind']}")
            for what, value in _numbers(result).items():
                other = expected.get(what)
                if value is None or other is None:
                    continue
                if decide_equal_strings(value, other, names, prove_equality=False) is False:
                    problems.append(f"{what}: {name} gives {value}, {reference_name} gives {other}")
        try:
            simulation = simulate(parse_program(source, syntax), runs, seed=seed)
        except UnsupportedConstruct:
            simulation = None
        except SimulationError as error:
            problems.append(f"the analysis accepts the program, but a run fails: {error}")
            simulation = None
        if simulation is not None:
            for name, result in ok.items():
                problems.extend(f"{name} vs. simulation: {m}"
                                for m in compare(parse_program(source, syntax), result, simulation))
    return problems


def _names(results) -> List[str]:
    """The variables and parameters of the results (and the variables every generated program has)."""
    found = {name for result in results for key in ("variables", "parameters")
             for name in (result.get("distribution") or {}).get(key) or []}
    return sorted(found | {"x", "y", "z", "c"})


def _substituted(text: str, names: List[str], values: Mapping[str, Fraction]) -> Optional[sympy.Expr]:
    """The number ``text`` of a parametric result with the parameters replaced by ``values``, exactly."""
    try:
        expression = sympify_engine_string(text, names)
    except (SyntaxError, TypeError, ValueError, sympy.SympifyError):
        return None
    symbols = {symbol: sympy.Rational(value.numerator, value.denominator) for symbol in expression.free_symbols
               for name, value in values.items() if symbol.name == name}
    return expression.xreplace(symbols)


def _as_float(expression: Optional[sympy.Expr]) -> Optional[float]:
    """A real constant as a float; None for anything else (a symbol left, a complex or undefined value)."""
    if expression is None or expression.free_symbols:
        return None
    try:
        value = complex(sympy.N(expression, 30))
    except (TypeError, ValueError, ArithmeticError):
        return None
    if not math.isfinite(value.real) or abs(value.imag) > 1e-12 * max(1.0, abs(value.real)):
        return None
    return value.real


def instantiate_result(result: Mapping[str, Any], values: Mapping[str, Fraction]) -> Dict[str, Any]:
    """
    The JSON result of a parametric program with the parameters replaced by ``values``: every float field the
    simulator comparison reads (query values and bounds, marginal rows, the mass, the residual mass) is
    computed from its exact counterpart, so that :func:`~prodigy.simulator.compare` can check the result
    against a simulation of the instantiated program.
    """
    names = _names([result])
    instantiated: Dict[str, Any] = copy.deepcopy(dict(result))

    def fill(entry: Dict[str, Any], exact: str, number: str) -> None:
        text = entry.get(exact)
        if isinstance(text, str):
            entry[number] = _as_float(_substituted(text, names, values))

    for query in instantiated.get("queries", []):
        for key in ("value", "lower", "upper"):
            fill(query, key, f"{key}_float")
    distribution = instantiated.get("distribution") or {}
    fill(distribution, "mass", "mass_float")
    for marginal in (distribution.get("marginals") or {}).values():
        for row in marginal.get("rows", []):
            fill(row, "prob", "p")
    fill(instantiated.get("bounds") or {}, "residual_mass", "residual_mass_float")
    return instantiated


def check_parametric(source: str, instantiated: str, values: Mapping[str, Fraction], syntax: str = "ppy",
                     decisions: Optional[Mapping[str, Any]] = None, *, setups=SETUPS, runs: int = 2000,
                     seed: Any = 0) -> List[str]:
    """
    The checks of a parametric program ``source`` and the program ``instantiated``, the same program with the
    parameters replaced by ``values`` (#453):

    * engine-differential: :func:`check_program` of ``source`` (the simulator does not run parameters) and of
      ``instantiated`` (with the simulator);
    * instantiation commutes with the analysis: on each setup, every number of the parametric result with the
      parameters replaced by ``values`` must not be provably different from the number of the instantiated
      program (when both have status ``ok`` and the same kind of guarantee);
    * simulator: every ``ok`` parametric result, instantiated (:func:`instantiate_result`), must meet the
      confidence intervals of a simulation of ``instantiated``.
    """
    parametric: Dict[str, Any] = {}
    constant: Dict[str, Any] = {}
    problems = [f"parametric: {problem}"
                for problem in check_program(source, syntax, decisions, setups=setups, runs=runs, seed=seed,
                                             report=parametric)]
    problems += [f"instantiated: {problem}"
                 for problem in check_program(instantiated, syntax, decisions, setups=setups, runs=runs, seed=seed,
                                              report=constant)]
    ok = {name: result for name, result in parametric.items() if result["status"] == "ok"}
    names = _names(list(ok.values()) + list(constant.values()))
    for name, result in ok.items():
        other = constant.get(name) or {}
        if other.get("status") != "ok" or other["bounds"]["kind"] != result["bounds"]["kind"]:
            continue
        expected = _numbers(other)
        for what, text in _numbers(result).items():
            target = expected.get(what)
            if text is None or target is None:
                continue
            value = _substituted(text, names, values)
            try:
                constant_value = sympify_engine_string(target, names)
            except (SyntaxError, TypeError, ValueError, sympy.SympifyError):
                continue
            if value is not None and decide_equal(value, constant_value, use_simplify=False) is False:
                problems.append(f"{name}: {what} with {dict(values)} is {value}, the instantiated program gives "
                                f"{target}")
    if not ok:
        return problems
    program = parse_program(instantiated, syntax)
    try:
        simulation = simulate(program, runs, seed=seed)
    except (UnsupportedConstruct, SimulationError):
        return problems  # check_program of the instantiated program reports a failing run
    for name, result in ok.items():
        problems.extend(f"{name} (parametric, instantiated) vs. simulation: {m}"
                        for m in compare(program, instantiate_result(result, values), simulation))
    return problems


def check_constants(source: str, with_constants: str, constants: Sequence[str], syntax: str = "ppy",
                    decisions: Optional[Mapping[str, Any]] = None, *, setups=SETUPS) -> List[str]:
    """
    The checks of a program ``source`` and the program ``with_constants``, the same program with its literals
    declared as the ``constants`` and used by their names (#593): on each setup both end with the same status
    and the same kind of guarantee, no number of the results is provably different, and no result names a
    constant (results are printed with the values).
    """
    decisions = decisions or {}
    problems: List[str] = []
    for setup in setups:
        literal = analyse(source, syntax, setup, decisions)
        named = analyse(with_constants, syntax, setup, decisions)
        if named["status"] != literal["status"]:
            problems.append(f"{setup.name}: status {named['status']} with constants, {literal['status']} with "
                            f"literals ({(named.get('error') or {}).get('message')})")
            continue
        if named["status"] != "ok":
            continue
        if named["bounds"]["kind"] != literal["bounds"]["kind"]:
            problems.append(f"{setup.name}: guarantee {named['bounds']['kind']} with constants, "
                            f"{literal['bounds']['kind']} with literals")
        expected = _numbers(literal)
        names = _names([literal, named])
        for what, text in _numbers(named).items():
            words = set(re.findall(r"[A-Za-z_]\w*", f"{what} {text or ''}"))
            if words & set(constants):
                problems.append(f"{setup.name}: {what} = {text} names a constant")
            target = expected.get(what)
            if what not in expected:
                problems.append(f"{setup.name}: {what} with constants has no counterpart with literals")
            elif text is not None and target is not None \
                    and decide_equal_strings(text, target, names, prove_equality=False) is False:
                problems.append(f"{setup.name}: {what} is {text} with constants, {target} with literals")
    return problems


def statuses(source: str, syntax: str = "ppy", decisions: Optional[Mapping[str, Any]] = None,
             setups=SETUPS) -> Dict[str, str]:
    """The status of every setup (for reports)."""
    return {setup.name: analyse(source, syntax, setup, decisions or {})["status"] for setup in setups}


def finite(value: Optional[float]) -> bool:
    """Whether ``value`` is a finite float."""
    return value is not None and math.isfinite(value)
