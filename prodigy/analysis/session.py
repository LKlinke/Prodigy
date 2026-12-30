"""
-----------------
Analysis sessions
-----------------

An :class:`AnalysisSession` bundles everything a single analysis run needs to know up
front: the program, the input distribution, the configuration and one *decision* per
``while`` loop (which :mod:`loop strategy <prodigy.analysis.loops.api>` to use, with
which parameters). Instruction handlers no longer call :func:`input` themselves; they ask
the session's :class:`DecisionProvider`:

* :class:`InteractiveDecisions` asks on the terminal with the historic prompts. The CLI
  uses it, so ``prodigy main`` behaves as before.
* :class:`FixedDecisions` answers from a dictionary (e.g. parsed from JSON). The web GUI,
  a language server or ``prodigy analyze`` use it. A missing decision raises
  :class:`DecisionRequired` instead of blocking.

While a session runs, it also records what happened: query results with sound intervals
(see :mod:`prodigy.analysis.result`), what each loop strategy produced and certified,
warnings, progress and optionally the step trace (:mod:`prodigy.analysis.trace`).
:meth:`AnalysisSession.run` returns an :class:`~prodigy.analysis.result.AnalysisResult`
whose :meth:`~prodigy.analysis.result.AnalysisResult.to_json` is the exchange format for
front ends.

Code that calls :func:`compute_discrete_distribution` or :func:`compute_semantics` directly (the CLI's loop
commands, tests, scripts) does not need a session: it can pass one (``session=``); otherwise a new detached
interactive one with the given configuration is made for the call (#195). There is no "current" session: inside
the analysis, the context travels in the :class:`~prodigy.analysis.context.Frame`. The session runs the analysis and
collects what it recorded; :mod:`prodigy.analysis.result` only assembles the result from it.
"""
from __future__ import annotations

import contextlib
import io
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from prodigy.language import (CovarianceInstr, ExpectationInstr, Expr, Instr, NatLitExpr, OptimizationQuery, PlotInstr,
                              PrintInstr, ProbabilityQueryInstr, Program, QueryInstr, VarianceInstr, WhileInstr)
from prodigy.language.normal_form import is_zero
from prodigy.distribution.result import NotRepresentable

from prodigy.analysis.nested_inference import DistRegistry
from prodigy.analysis.analyzer import analyzer_in, compute_program
from prodigy.analysis.checks import type_error
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import AnalysisContext, LoopIterate, ProgramState, Scope, print_report
from prodigy.analysis.exceptions import ForwardAnalysisError
from prodigy.analysis.input_distribution import input_distribution_from_text, require_input_measure
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.decisions import (DEFAULT_KEY, DecisionProvider, FixedDecisions, InteractiveDecisions,
                                        parse_decisions, validate_decisions)
from prodigy.analysis.loop_records import LoopRecord, LoopRegistry
from prodigy.analysis.output_capture import captured_output
from prodigy.analysis.result import AnalysisResult, describe_output, finish_result, record_failure, result_input
from prodigy.analysis.values import QueryPosition
# registers the built-in strategies
import prodigy.analysis.loops.builtin  # pylint: disable=unused-import
from prodigy.analysis.loops.api import (Bound, DecisionRequired, Guarantee, LoopDecision, LoopOutcome, LoopTask,
                                        ParamSpec, QueryKey, query_key)
from prodigy.distribution import known_convergent_series
from prodigy.distribution.measure import GFMeasure
from prodigy.language.outline import LoopInfo, outline
from prodigy.language.ppy_printer import spell
from prodigy.util.integers import unlimited_int_digits
from prodigy.util.logger import log_setup, print_progress_bar

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.analysis.values import QueryResult
    from prodigy.analysis.trace import TraceLimits
    from prodigy.analysis.context import Frame
    from prodigy.analysis.upper_track import UpperTrack
    from prodigy.distribution.measure import Measure

# the front ends import the decisions and loop records from here
__all__ = ["DEFAULT_KEY", "AnalysisSession", "DecisionProvider", "FixedDecisions", "InteractiveDecisions",
           "LoopRecord", "LoopRegistry", "build_result", "compute_discrete_distribution", "compute_semantics",
           "parse_decisions", "validate_decisions"]

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


# ---------------------------------------------------------------------------------------
# Loops of the analysed program
# ---------------------------------------------------------------------------------------

_QUERY_INSTRS = (CovarianceInstr, VarianceInstr, ExpectationInstr, OptimizationQuery, PlotInstr, PrintInstr,
                 ProbabilityQueryInstr, QueryInstr)


ProgressCallback = Callable[[Dict[str, Any]], None]


# ---------------------------------------------------------------------------------------
# An analysis without a session of its own
# ---------------------------------------------------------------------------------------

def compute_discrete_distribution(
        program: Program | ProgramInfo, dist: Measure,
        config: ForwardAnalysisConfig,
        step_callback: Optional[Callable[[Instr, Measure, Measure], None]] = None,
        *, session: Optional["AnalysisSession"] = None
) -> tuple[Measure, Measure]:
    """
    Computes the output distribution of ``program`` for the input ``dist``.

    ``dist`` is a measure of finite mass: the start of a program (``GFMeasure.one(factory, *variables)``), the output
    of another program, or a generating function that
    :func:`~prodigy.analysis.input_distribution.proven_input` has proven to be one. This proves nothing again:
    :class:`~prodigy.analysis.input_distribution.InputDistributionError` is raised if the measure is unproven, its mass
    is not known to be finite, or it was proven for other types of the program's parameters.

    Returns the output distribution and the mass of the runs that violate an observation. An exact result and a lower
    bound are known to have finite mass, as the input has: their marginals, ``Pr`` and ``Ex`` are evaluated at 1
    without a convergence proof, as inside the analysis (#398). An upper bound may have infinite mass.

    :param step_callback: if given, called with (instruction, distribution, error_prob) after each
        top-level instruction.
    :param session: the session that records the analysis, whose configuration must be ``config``; without it, a
        new detached one with ``config`` (#195).

    With ``config.show_intermediate_steps`` (or ``config.step_wise``) every step of the trace
    (:mod:`prodigy.analysis.trace`) is printed when it is done, with its line (and the analysis
    waits for Enter after each step); a session that records steps itself is left alone.
    """
    # the input must be proven to be a distribution, else the guarantees of the result mean nothing (#296)
    dist = require_input_measure(dist, program)
    # the input is a finite measure, so are all distributions of the program's analysis; candidate checks
    # inside it clear this again (AnalysisSession.sub_analysis, #393)
    context = _session_for(config, session)
    with config.activate(), context.own_dist_registry(), _printed_steps(config, context), known_convergent_series(True):
        result, error_prob = compute_program(context, program, dist, step_callback)
    if context.scope.kind != Bound.UNKNOWN:
        # the escapes of prodigy.distribution.measure give no guarantee
        assert result.unproven_reason is None and error_prob.unproven_reason is None, result.unproven_reason
    if context.scope.kind in (Bound.EXACT, Bound.LOWER):
        # at most the output of the program, whose mass is at most that of the input
        return result.with_finite_mass(), error_prob.with_finite_mass()
    return result, error_prob


def compute_semantics(
        instruction: Union[Instr, Sequence[Instr]],
        prog_info: ProgramInfo,
        state: ProgramState,
        *, config: Optional[ForwardAnalysisConfig] = None,
        session: Optional["AnalysisSession"] = None
) -> ProgramState:
    """The semantics of ``instruction`` (or a list of instructions) applied to ``state``, for a direct call
    (the CLI's loop commands, tests): in ``session``, or in a new detached one with ``config`` that nothing
    outlives (#195). The analysis itself runs in a :class:`~prodigy.analysis.context.Frame`
    (:func:`~prodigy.analysis.analyzer.compute_semantics_in`)."""
    context = _session_for(config, session)
    return ProgramState(*analyzer_in(context)(instruction, prog_info, state.dist, state.error, context.config))


def _session_for(config: Optional[ForwardAnalysisConfig],
                 session: Optional["AnalysisSession"]) -> "AnalysisSession":
    """``session``, whose configuration must be ``config`` (if given), or a new detached session with ``config``."""
    if session is None:
        return AnalysisSession.detached(config)
    if config is not None and config is not session.config and config != session.config:
        raise ValueError("The configuration differs from the session's; a session has one configuration "
                         "(pass session.config, or no session).")
    return session


@contextlib.contextmanager
def _printed_steps(config: ForwardAnalysisConfig, session: AnalysisContext) -> Iterator[None]:
    """Prints the steps of the trace while the analysis runs (``--intermediate-results``, ``--stepwise``)."""
    if not (config.show_intermediate_steps or config.step_wise):
        yield
        return
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.trace import TraceLimits, Tracer, print_step
    if session.tracer is not None:
        yield
        return

    def on_step(step: Dict[str, Any]) -> None:
        print_step(step)
        if config.step_wise:
            session.provider.next_step()

    session.tracer = Tracer(session, TraceLimits(coefficients=0), on_step=on_step)
    try:
        yield
    finally:
        session.tracer = None


# ---------------------------------------------------------------------------------------
# The session
# ---------------------------------------------------------------------------------------

# The session is the context of a run: its options, records and services.
# pylint: disable-next=too-many-instance-attributes,too-many-public-methods
class AnalysisSession:
    """One analysis run with explicit decisions; see the module documentation."""

    def __init__(self,
                 program: Optional[Program],
                 *,
                 source: Optional[str] = None,
                 config: Optional[ForwardAnalysisConfig] = None,
                 provider: Optional[DecisionProvider] = None,
                 decisions: Optional[Mapping[Any, Any]] = None,
                 input_distribution: Any = None,
                 allow_files: bool = True,
                 capture_output: bool = False,
                 output_callback: Optional[Callable[[str], None]] = None,
                 progress_callback: Optional[ProgressCallback] = None,
                 record_steps: bool = False,
                 coefficient_limit: int = 30,
                 trace_limits: Optional["TraceLimits"] = None,
                 watches: Sequence[str] = (),
                 on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
                 parameter_synthesis: str = "hint",
                 stream_coefficients: bool = False):
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis.trace import Tracer, parse_watch
        self.program = program
        self.source = source
        self.config = config if config is not None else ForwardAnalysisConfig()
        if provider is None:
            provider = FixedDecisions(parse_decisions(decisions))
        elif decisions:
            provider.decisions.update(parse_decisions(decisions))
        self.provider = provider
        self.input_distribution = input_distribution
        self.allow_files = allow_files
        self.capture_output = capture_output
        self.output_callback = output_callback
        self.progress_callback = progress_callback
        self.record_steps = record_steps
        self.coefficient_limit = coefficient_limit
        self.stream_coefficients = stream_coefficients
        """Whether the coefficients of the output distribution also go to ``progress_callback`` while they
        are computed (the GUI's live plots, :mod:`prodigy.analysis.streaming`)."""
        self.parameter_synthesis = parameter_synthesis
        """What the strategy ``invariant`` does with an invariant that synthesises parameters (template
        parameters, or a check that fixes parameters to values, #154): ``allow`` (comparing two programs,
        ``prodigy compare``), ``refuse`` (the GUI's Analyze mode: it is a comparison) or ``hint``
        (the command line: go on as before, but point to ``compare``)."""

        self.loops = LoopRegistry(program)
        self.query_positions = outline(program).query_positions if program is not None else []
        self.loop_records: Dict[Any, LoopRecord] = {}
        # the values of the dist variables at the end (prodigy.analysis.nested_inference.DistValue)
        self.dist_values: List[Any] = []
        self.dist_registry = DistRegistry()
        """The sites of ``dist`` values met by the analysis (:mod:`prodigy.analysis.nested_inference`)."""
        self._own_registry = False
        self.queries: List[Any] = []
        self.tracer: Optional[Tracer] = None
        """Records the step trace (:mod:`prodigy.analysis.trace`) if ``record_steps`` is set."""
        names = None if program is None else list(program.variables) + list(program.parameters)
        # raises InvalidWatchError (a ValueError): the CLI and the GUI report it
        parsed_watches = [parse_watch(text, names) for text in watches]
        if record_steps:
            self.tracer = Tracer(self, trace_limits, parsed_watches, on_step=on_step)
        self.warnings: List[str] = []
        self.unproven_conditions: List[str] = []
        # bounds of a loop strategy for the queries right after its loop (LoopOutcome.query_bounds)
        self._loop_query_bounds: Dict[QueryKey, Tuple[Any, Any]] = {}
        # exact query values on the distribution the loop returned (LoopOutcome.query_values)
        self._loop_query_values: Tuple[Any, Dict[QueryKey, Any]] = (None, {})
        # the upper track that the loop booked last starts (its instruction and the track), see advance_upper
        self._loop_upper: Tuple[Optional[WhileInstr], Optional["UpperTrack"]] = (None, None)
        self._replaying_upper = False
        self.log = io.StringIO()
        self._scopes: List[Scope] = [Scope(silent=False)]
        self._query_index = 0
        self.detached_session = False

    @staticmethod
    def spell(node: Union[Expr, Instr]) -> str:
        """``node`` as ``.ppy`` text (see :func:`prodigy.language.ppy_printer.spell`)."""
        return spell(node)

    # -- construction helpers ------------------------------------------------------------

    @classmethod
    def detached(cls, config: Optional[ForwardAnalysisConfig] = None) -> "AnalysisSession":
        """Session for code that runs handlers without setting up a session (a direct call, #195), with ``config``
        (the default configuration if not given)."""
        session = cls(None, config=config, provider=InteractiveDecisions())
        session.detached_session = True
        return session

    @classmethod
    def interactive(cls, program: Program, *, source: Optional[str] = None,
                    config: Optional[ForwardAnalysisConfig] = None,
                    decisions: Optional[Mapping[Any, Any]] = None, **kwargs: Any) -> "AnalysisSession":
        return cls(program, source=source, config=config,
                   provider=InteractiveDecisions(parse_decisions(decisions)), **kwargs)

    @contextlib.contextmanager
    def own_dist_registry(self) -> Iterator[DistRegistry]:
        """Gives the analysis a new registry of ``dist`` sites, unless it runs inside one of this session (a
        function, a check), whose sites it shares; site ids so start at 1 for every outermost analysis."""
        if self._own_registry:
            yield self.dist_registry
            return
        self.dist_registry = DistRegistry()
        self._own_registry = True
        try:
            yield self.dist_registry
        finally:
            self._own_registry = False

    # -- questions -----------------------------------------------------------------------

    def decide_loop(self, loop: Optional[LoopInfo], instruction: WhileInstr) -> LoopDecision:
        return self.provider.loop_decision(self, loop, instruction)

    def ask_param(self, task: LoopTask, spec: ParamSpec) -> Any:
        return self.provider.ask_param(self, task, spec)

    def resolve_alias(self, task: LoopTask, alias: ParamSpec, raw: Any) -> Any:
        """Turns an alternative parameter (e.g. a file name) into the main parameter."""
        if alias.kind == "file":
            if not self.allow_files:
                raise DecisionRequired(
                    f"'{alias.label}' is not available here; provide '{alias.alias_of}' instead",
                    loop=task.loop, strategy=task.strategy.name, param=alias.alias_of)
            with open(str(raw), "r", encoding="utf-8") as handle:
                return handle.read()
        assert alias.alias_of is not None
        return task.strategy.param(alias.alias_of).parse(raw)

    # -- scopes and bounds ---------------------------------------------------------------

    @property
    def scope(self) -> Scope:
        return self._scopes[-1]

    @property
    def silent(self) -> bool:
        return any(scope.silent for scope in self._scopes)

    @contextlib.contextmanager
    def sub_analysis(self, reason: str) -> Iterator[Scope]:
        """Runs nested analyses whose distributions are not the program's (second-order
        test distributions, invariant candidates, ...). Their loops are still decided as
        usual, but neither their queries nor their residual mass count for the program.
        The yielded scope tells afterwards whether everything in it was exact."""
        scope = Scope(silent=True, reason=reason)
        self._scopes.append(scope)
        try:
            # their measures need not converge at 1: marginals are proven to be the sums of the series (#393)
            with known_convergent_series(False):
                yield scope
        finally:
            # The strategy that opened the sub-analysis decides what an inexact sub-analysis
            # means for its own outcome (see e.g. the invariant strategy).
            self._scopes.pop()

    @contextlib.contextmanager
    def nested_inference(self, reason: str) -> Iterator[Scope]:
        """Runs the analysis of a function for ``infer``. Its loops and residual mass are booked
        in a scope of its own, which tells afterwards whether the analysis was exact: only an
        exact output distribution can be normalised."""
        scope = Scope(silent=self.silent, reason=reason)
        self._scopes.append(scope)
        try:
            yield scope
        finally:
            self._scopes.pop()

    @contextlib.contextmanager
    def loop_alias(self, copy: WhileInstr, original: WhileInstr) -> Iterator[None]:
        """Lets ``copy`` (the loop with its ``Pr[…]``/``Ex[…]`` replaced by their values) have the
        id and decision of ``original`` while it runs."""
        self.loops.alias(copy, original)
        try:
            yield
        finally:
            self.loops.unalias(copy)

    @contextlib.contextmanager
    def other_program(self, program: Program, decisions: Optional[Mapping[Any, Any]] = None) -> Iterator[None]:
        """Decides the loops of ``program``, another program than the session's (the second program of a
        comparison), by their own ids and ``decisions`` while it runs, instead of looking them up among
        the loops of the session's program. Their records are kept apart (keyed ``("other", id)``)."""
        loops, presets, records = self.loops, self.provider.decisions, self.loop_records
        self.loops = LoopRegistry(program)
        self.provider.decisions = parse_decisions(decisions)
        self.loop_records = {}
        try:
            yield
        finally:
            other = self.loop_records
            self.loops, self.provider.decisions, self.loop_records = loops, presets, records
            for key, record in other.items():
                self.loop_records[("other", key)] = record

    def on_normalize(self, error_prob: Measure) -> None:
        """Called right before the distribution is conditioned on the observations."""
        if self.silent:
            return
        scope = self.scope
        if scope.kind != Bound.LOWER:
            return
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis.values import as_value, difference, quotient
        from prodigy.analysis.upper_track import normalized
        try:
            error_mass = error_prob.mass()
        except Exception:  # pylint: disable=broad-except
            error_mass = NotRepresentable("the violation mass could not be computed")
        if isinstance(error_mass, NotRepresentable):
            scope.upper = None
            return
        residual = as_value(scope.residual)
        if scope.upper is not None:
            # also when the lower track has no violation mass: the upper one may have some
            scope.upper = normalized(scope.upper, error_mass, residual)
        if is_zero(error_mass) or residual is None:
            return
        scope.residual = quotient(residual, difference(NatLitExpr(1), error_mass))

    @property
    def collect_details(self) -> bool:
        """Whether to compute extra data for front ends (coefficient tables etc.)."""
        return not self.provider.interactive and not self.detached_session

    @property
    def bound_kind(self) -> str:
        return self._scopes[0].kind

    @property
    def residual(self) -> Any:
        return self._scopes[0].residual

    @property
    def upper(self) -> Optional["UpperTrack"]:
        """The proven upper bound on the program's state (:mod:`prodigy.analysis.upper_track`), if one is
        carried; only for a lower bound (for an exact result it is not needed, otherwise it is not sound)."""
        scope = self._scopes[0]
        return scope.upper if scope.kind == Bound.LOWER else None

    @property
    def upper_distribution(self) -> Optional["Measure"]:
        """The distribution of :attr:`upper`, or ``None``."""
        track = self.upper
        return track.distribution if track is not None else None

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of the current scope so far, with the proven upper bound if one is carried."""
        return Guarantee(self.bound_kind, self.residual, self.upper_distribution)

    def start_upper(self) -> None:
        """Starts an analysis of the program: no upper track is carried yet."""
        if not self.silent:
            self.scope.upper = None
            self._loop_upper = (None, None)

    def advance_upper(self, instruction: Instr, frame: "Frame") -> None:
        """Moves the upper track past the top-level ``instruction``, which has just run
        (:mod:`prodigy.analysis.upper_track`): a loop whose strategy proved an upper bound starts it, a query
        leaves it as it is (normalisation is :meth:`on_normalize`), loop-free code is replayed on it, and
        everything else ends it. ``frame`` is the program's top level, in which the replay runs."""
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis.nested_inference import dist_variables
        from prodigy.analysis.upper_track import replay
        if self.silent:
            return
        scope = self.scope
        started_by, track = self._loop_upper
        self._loop_upper = (None, None)
        if dist_variables(frame.program):
            scope.upper = None  # nested inference is not followed
        elif started_by is not None and started_by is instruction:
            scope.upper = track
        elif scope.upper is None:
            return
        elif scope.kind != Bound.LOWER:
            scope.upper = None
        elif not isinstance(instruction, _QUERY_INSTRS) or isinstance(instruction, QueryInstr):
            scope.upper = replay(scope.upper, instruction, frame)

    def restrict_upper(self, variables: Sequence[str]) -> None:
        """Sums ``variables`` out of the upper track, as out of the program's distribution (a positive linear map,
        so the bound stays one); the track ends if that fails."""
        scope = self.scope
        if self.silent or scope.upper is None:
            return
        # pylint: disable=import-outside-toplevel
        from dataclasses import replace
        try:
            with known_convergent_series(True):  # a finite measure (prodigy.analysis.upper_track.start)
                marginal = scope.upper.distribution.eliminate(*variables)
        except Exception:  # pylint: disable=broad-except  # the track is only an addition
            scope.upper = None
            return
        scope.upper = replace(scope.upper, distribution=marginal)

    @contextlib.contextmanager
    def upper_replay(self) -> Iterator[Scope]:
        """The silent sub-analysis in which an instruction is replayed on the upper track; its state is an upper bound
        from the start, and a loop met there ends the track (:class:`~prodigy.analysis.upper_track.UpperTrackEnded`)."""
        replaying = self._replaying_upper
        # the replay passes on_instruction again; the bounds of the loop right before the next query stay
        kept = (self._loop_query_bounds, self._loop_query_values, self._loop_upper)
        conditions = len(self.unproven_conditions)
        self._replaying_upper = True
        try:
            with self.sub_analysis("upper bound") as scope:
                scope.kind = Bound.UPPER
                yield scope
        finally:
            del self.unproven_conditions[conditions:]  # they end the track, not the guarantee of the result
            self._replaying_upper = replaying
            self._loop_query_bounds, self._loop_query_values, self._loop_upper = kept

    # -- loops -------------------------------------------------------------------------

    def run_loop(self, task: LoopTask) -> LoopOutcome:
        """Runs ``task.strategy`` and books its outcome (used by the while handler)."""
        tracer = self.tracer
        if tracer is None:
            return self._run_loop(task)
        frame = tracer.loop_started(task)
        try:
            outcome = self._run_loop(task)
        except BaseException as exc:
            tracer.loop_finished(task, frame, None, exc)
            raise
        tracer.loop_finished(task, frame, outcome)
        return outcome

    def loop_iterate(self, task: LoopTask, iterate: LoopIterate) -> None:
        """An iterate of an unrolling strategy, for the step trace (see :meth:`LoopTask.iterate`)."""
        if self.tracer is not None:
            self.tracer.loop_iterate(task, iterate)

    def _run_loop(self, task: LoopTask) -> LoopOutcome:
        if self._replaying_upper:
            # pylint: disable=import-outside-toplevel
            from prodigy.analysis.upper_track import UpperTrackEnded
            raise UpperTrackEnded("a loop: its strategy does not bound the exact state from above")
        key = task.loop.id if task.loop is not None else f"while ({task.instruction.cond})"
        record = self.loop_records.get(key)
        if record is None:
            record = LoopRecord(loop=task.loop, cond=self.spell(task.instruction.cond),
                                strategy=task.strategy.name,
                                params=dict(task.decision.params))
            self.loop_records[key] = record
        if self.silent:
            # e.g. an inner loop met while checking the invariant of an outer loop
            record.inside_checks += 1
        task.record = record
        start = time.perf_counter()
        try:
            outcome = task.strategy.run(task)
        except Exception as exc:
            record.time += time.perf_counter() - start
            record.invocations += 1
            record.kind = Bound.UNKNOWN
            record.failed = str(exc) or type(exc).__name__
            details = getattr(exc, "details", None)
            if details:
                record.certificates.append(details)
            # e.g. the undecided candidates of a synthesis that found no certified invariant
            for message in getattr(exc, "messages", ()):
                record.add_message(message)
            raise
        record.time += time.perf_counter() - start
        record.invocations += 1
        record.kind = Bound.combine(record.kind, outcome.guarantee.kind)
        if outcome.certificate:
            record.certificates.append(outcome.certificate)
        record.add_outcome(outcome.guarantee.kind, outcome.messages)

        scope = self.scope
        if not self.silent:
            self._loop_query_bounds = self._sound_query_bounds(scope.kind, outcome.queries.bounds)
            self._loop_query_values = (outcome.state.dist, dict(outcome.queries.values))
            self._loop_upper = (task.instruction, self._upper_track(task, outcome, scope.kind))
        scope.kind = Bound.combine(scope.kind, outcome.guarantee.kind)
        if outcome.guarantee.kind == Bound.LOWER and not self.silent:
            from prodigy.analysis.values import as_value, total  # pylint: disable=import-outside-toplevel
            residual = as_value(outcome.guarantee.residual)
            if residual is None:
                residual = NotRepresentable("no residual mass")
            record.residual = total([as_value(record.residual) or NatLitExpr(0), residual])
            scope.residual = total([as_value(scope.residual) or NatLitExpr(0), residual])
        return outcome

    @staticmethod
    def _upper_track(task: LoopTask, outcome: LoopOutcome, kind_before: str) -> Optional["UpperTrack"]:
        """The upper track that the outcome of ``task`` starts, if any (:func:`~prodigy.analysis.upper_track.start`)."""
        if outcome.guarantee.upper is None:
            return None
        from prodigy.analysis.upper_track import start  # pylint: disable=import-outside-toplevel
        where = f"loop {task.loop.id}" if task.loop is not None else "a loop"
        return start(outcome.guarantee.upper, outcome.state.error, kind_before, f"{where} ({task.strategy.name})")

    @staticmethod
    def _sound_query_bounds(kind_before: str, bounds: Dict[Tuple[str, str], Tuple[Any, Any]]
                            ) -> Dict[Tuple[str, str], Tuple[Any, Any]]:
        """The part of a strategy's query bounds that stays sound for the program: they were
        computed from the loop's incoming distribution, so they hold as they are only if that
        distribution is exact; if it is a lower bound, only their lower sides hold."""
        if kind_before == Bound.EXACT:
            return dict(bounds)
        if kind_before == Bound.LOWER:
            return {key: (lower, None) for key, (lower, _) in bounds.items()}
        return {}

    def on_instruction(self, instruction: Any) -> None:
        """Called for every instruction before it is executed (see ``compute_semantics``)."""
        if not isinstance(instruction, _QUERY_INSTRS):
            self._loop_query_bounds = {}
            self._loop_query_values = (None, {})

    def loop_query_bounds(self, kind: str, expression: "Expr") -> Optional[Tuple[Any, Any]]:
        """Bounds that the strategy of the loop right before this query computed for it."""
        return self._loop_query_bounds.get(query_key(kind, expression))

    def same_measure(self, before: Any, after: Any) -> None:
        """Notes that ``after`` is the same measure as ``before`` (e.g. ``before`` divided by one), so
        that the query values of the loop that returned ``before`` hold for ``after`` as well."""
        returned, values = self._loop_query_values
        if returned is not None and before is returned:
            self._loop_query_values = (after, values)

    def loop_query_value(self, kind: str, expression: "Expr", distribution: Any) -> Optional[Any]:
        """The exact value of a query that the strategy of the loop right before it computed, if
        ``distribution`` is the very distribution that loop returned (``None`` otherwise)."""
        returned, values = self._loop_query_values
        if returned is None or distribution is not returned:
            return None
        return values.get(query_key(kind, expression))

    def note(self, task: LoopTask, message: str) -> None:
        record = task.record
        if record is not None:
            record.add_message(message)

    def report(self, text: str = "", *, end: str = "\n") -> None:
        """Shows what a part of the analysis does (:func:`~prodigy.analysis.context.print_report`)."""
        print_report(text, end=end)

    def warn(self, message: str) -> None:
        if not self.silent and message not in self.warnings:
            self.warnings.append(message)

    def unproven(self, message: str) -> None:
        """A side condition of the analysis step that is running could not be proven (e.g. that the argument of
        ``sample_pgf`` is a probability generating function, #424): its result, and with it the result of the
        current scope, has no guarantee. ``message`` says which condition and why; it is a warning of the program's
        analysis, and kept in :attr:`unproven_conditions` also inside sub-analyses (e.g. for the reason of a
        comparison's verdict)."""
        self.scope.kind = Bound.combine(self.scope.kind, Bound.UNKNOWN)
        if message not in self.unproven_conditions:
            self.unproven_conditions.append(message)
        self.warn(message)

    def progress(self, task: LoopTask, done: int, total: Optional[int], message: str = "") -> None:
        record = task.record
        if record is not None:
            record.progress = (done, total)
        if self.provider.interactive:
            if total:
                print_progress_bar(done, total, length=50)
            return
        if self.progress_callback is not None and not self.silent:
            self.progress_callback({
                "loop": task.loop.id if task.loop else None,
                "strategy": task.strategy.name,
                "done": done,
                "total": total,
                "message": message,
            })

    # -- queries -----------------------------------------------------------------------

    def next_query_position(self) -> Tuple[Optional[int], Optional[int]]:
        if self._query_index < len(self.query_positions):
            return self.query_positions[self._query_index]
        return None, None

    def record_query(self, query: QueryResult) -> None:
        """Books a :class:`~prodigy.analysis.result.QueryResult` (ignored in sub-analyses)."""
        if self.silent:
            return
        line, column = self.next_query_position()
        query.position = QueryPosition(self._query_index, line, column)
        self._query_index += 1
        self.queries.append(query)

    # -- steps -------------------------------------------------------------------------

    @property
    def steps(self) -> List[Dict[str, Any]]:
        """The recorded steps (empty unless ``record_steps``); see :mod:`prodigy.analysis.trace`."""
        return self.tracer.steps if self.tracer is not None else []

    # -- running -----------------------------------------------------------------------

    @contextlib.contextmanager
    def _output(self) -> Iterator[None]:
        if not self.capture_output:
            yield
            return
        # native code (the GiNaC bindings) writes to file descriptor 1 directly: captured as well
        with captured_output(self.log, self.output_callback):
            yield

    def run(self) -> AnalysisResult:
        """Runs the analysis; never raises for analysis errors (they end up in the result)."""
        return build_result(self)



def build_result(session: "AnalysisSession") -> AnalysisResult:
    """Runs ``session`` and collects the result; analysis errors end up in the result. The session runs the
    analysis, :mod:`prodigy.analysis.result` assembles the result from what it recorded."""
    # The checks after the analysis print the distribution again, exact coefficients can have
    # more digits than Python converts by default (#235).
    with unlimited_int_digits():
        config = session.config
        started = time.perf_counter()
        result = AnalysisResult()
        result.input = result_input(session)
        if session.program is not None:
            result.program = outline(session.program).to_json()
        analysis_time = 0.0
        final: Optional["Measure"] = None
        # the output of the program's analysis is a finite measure (validated input, #300), also when the summary
        # evaluates it at 1 after the analysis (#398)
        output = session._output()  # pylint: disable=protected-access
        with config.activate(), known_convergent_series(True), output:
            try:
                program = session.program
                assert program is not None
                _require_type_correct(program, session.source)
                dist = _input_distribution(session, program)
                analysis_start = time.perf_counter()
                final, error_prob = compute_discrete_distribution(program, dist, config, session=session)
                analysis_time = time.perf_counter() - analysis_start
                describe_output(result, session, final, error_prob)
            except Exception as exc:  # pylint: disable=broad-except  # every analysis error ends up in the result
                analysis_time = time.perf_counter() - started
                record_failure(result, exc)
        with known_convergent_series(True):
            finish_result(result, session, final)
        result.timing["analysis"] = round(analysis_time, 6)
        result.timing["total"] = round(time.perf_counter() - started, 6)
        return result


def _require_type_correct(program: Program, source: Optional[str]) -> None:
    """Rejects a program that the type checker rejects, with the GUI's message (#351)."""
    diagnostic = type_error(program, source or "")
    if diagnostic is not None:
        raise ForwardAnalysisError(f"Type error: {diagnostic['message']}")


def _input_distribution(session: "AnalysisSession", program: Program) -> "Measure":
    """The session's input distribution: the given one, parsed from its text, or the point mass at 0."""
    config = session.config
    if session.input_distribution is None:
        return GFMeasure.one(config.factory, *program.variables.keys())
    if isinstance(session.input_distribution, str):
        return input_distribution_from_text(config, session.input_distribution, program)
    return session.input_distribution
