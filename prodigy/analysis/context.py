"""
--------------------
The analysis context
--------------------

What the parts of a running analysis (instruction handlers, loop strategies, nested inference, the step trace,
the upper track, the witness search) need from the run they belong to: the configuration, the decisions for
loops, where they book guarantees, warnings and queries, and how they start sub-analyses. :class:`AnalysisContext`
names these services; the :class:`~prodigy.analysis.session.AnalysisSession` provides them.

The parts get the context explicitly (T11 of ``docs/source/architecture.md``). An instruction handler is a function
``handle(frame, instruction, state) -> state``: the :class:`ProgramState` is the pair (distribution, violation mass),
and the :class:`Frame` names the run (:attr:`Frame.context`), the program or function body being executed and how
nested instructions run; the configuration is the context's (:attr:`Frame.config`). A context lives as long as one
run (one :meth:`~prodigy.analysis.session.AnalysisSession.run` or one call of an entry point); sub-analyses and nested
inference are scopes of the same context. A frame is immutable and lives as long as the program or body it executes.

Nothing looks a context up: every entry point takes its session explicitly
(:func:`~prodigy.analysis.session.compute_discrete_distribution` and
:func:`~prodigy.analysis.session.compute_semantics` make a detached one when none is given). There is no "current"
context.

This module is part of the vocabulary layer of the analysis (``docs/source/architecture.md``): it imports nothing
of the analysis at run time, so the handlers reach the session without importing it (T1). The types of the
session's own records appear in annotations only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import (TYPE_CHECKING, Any, Callable, ContextManager, Dict, Generic, List, Mapping, NamedTuple, Optional,
                    Protocol, Sequence, Tuple, Union)

from prodigy.distribution.measure import Measure, as_unproven_measure, function_of
from prodigy.distribution.transformable import T

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.language import Expr, Instr, Program, WhileInstr
    from prodigy.language.outline import LoopInfo

    from prodigy.analysis.config import ForwardAnalysisConfig
    from prodigy.analysis.loops.api import Guarantee
    from prodigy.analysis.instructionhandler.program_info import ProgramInfo
    from prodigy.analysis.nested_inference import DistRegistry
    from prodigy.analysis.loops.api import LoopDecision, LoopOutcome, LoopTask, ParamSpec
    from prodigy.analysis.session import DecisionProvider, LoopRecord, LoopRegistry
    from prodigy.analysis.trace import Tracer
    from prodigy.analysis.upper_track import UpperTrack
    from prodigy.analysis.values import QueryResult
    from prodigy.distribution.result import Result

__all__ = ["Analyzer", "AnalysisContext", "Frame", "LoopIterate", "ProgramState", "Reporter", "Scope", "Semantics",
           "on_measures", "print_report"]

_EXACT = "exact"  # Bound.EXACT; the vocabulary of loops.api is not imported here at run time
_LOWER = "lower"  # Bound.LOWER


class Reporter(Protocol):
    """Where the parts of an analysis show what they do (**R** of the second P5b design note, #512): the progress and
    the intermediate results of a loop strategy, for the terminal, the session's log and the GUI's stream. ``end`` is
    as for :func:`print` (``"\\r"`` overwrites a progress line on the terminal)."""

    def __call__(self, text: str = "", *, end: str = "\n") -> None:
        ...


def print_report(text: str = "", *, end: str = "\n") -> None:
    """The reporter of a session: writes to the ``sys.stdout`` of the moment. On the terminal that is the terminal;
    while a session captures its output (:mod:`prodigy.analysis.output_capture`) it is the session's log and the
    callback that streams it to the GUI, in the order of everything else written there (also by native code)."""
    print(text, end=end)


@dataclass
class Scope:
    """A part of the run that books its guarantee apart (the whole run, a sub-analysis, a nested inference)."""

    silent: bool
    reason: str = ""
    kind: str = _EXACT
    residual: Any = 0
    upper: Optional["UpperTrack"] = None
    """The proven upper bound on the exact state (:mod:`prodigy.analysis.upper_track`), if one is carried."""


class AnalysisContext(Protocol):  # pylint: disable=too-many-public-methods
    """The services of a running analysis (see the module documentation)."""

    # -- what is analysed, and how --------------------------------------------------------
    program: Optional["Program"]
    source: Optional[str]
    config: "ForwardAnalysisConfig"
    coefficient_limit: int
    parameter_synthesis: str
    provider: "DecisionProvider"
    loops: "LoopRegistry"

    # -- what the run records -------------------------------------------------------------
    tracer: Optional["Tracer"]
    loop_records: Dict[Any, "LoopRecord"]
    queries: List[Any]
    warnings: List[str]
    unproven_conditions: List[str]
    dist_values: List[Any]
    dist_registry: "DistRegistry"
    """The ``dist`` sites of the run (:mod:`prodigy.analysis.nested_inference`)."""

    @staticmethod
    def spell(node: Union["Expr", "Instr"]) -> str:
        """``node`` in the syntax of the program."""

    @property
    def scope(self) -> Scope:
        """The innermost scope."""

    @property
    def silent(self) -> bool:
        """Whether the current scope records nothing (a sub-analysis)."""

    @property
    def collect_details(self) -> bool:
        """Whether certificates and messages are worth collecting."""

    @property
    def bound_kind(self) -> str:
        """The guarantee of the current scope so far (a :class:`~prodigy.analysis.loops.api.Bound`)."""

    @property
    def residual(self) -> Any:
        """The residual mass of the current scope (for a lower bound)."""

    @property
    def guarantee(self) -> "Guarantee":
        """:attr:`bound_kind`, :attr:`residual` and the distribution of :attr:`upper` together."""

    @property
    def upper(self) -> Optional["UpperTrack"]:
        """The proven upper bound carried through the run, if any."""

    @property
    def upper_distribution(self) -> Optional[Measure]:
        """The distribution of :attr:`upper`, if any."""

    @property
    def steps(self) -> List[Dict[str, Any]]:
        """The steps of the trace so far."""

    # -- scopes -----------------------------------------------------------------------------
    def sub_analysis(self, reason: str) -> ContextManager[Scope]:
        """A sub-analysis whose guarantee does not count for the run (checks of candidates, witnesses)."""

    def nested_inference(self, reason: str) -> ContextManager[Scope]:
        """The analysis of a function for ``infer`` or a call, whose guarantee counts for the run."""

    def loop_alias(self, copy: "WhileInstr", original: "WhileInstr") -> ContextManager[None]:
        """Looks up the loop ``copy`` as ``original`` while the block runs."""

    def other_program(self, program: "Program", decisions: Optional[Mapping[Any, Any]] = None) -> ContextManager[None]:
        """Decides the loops of ``program`` (not the run's own) by their own ids while the block runs."""

    def upper_replay(self) -> ContextManager[Scope]:
        """The scope in which the upper track replays an instruction."""

    # -- loops ------------------------------------------------------------------------------
    def decide_loop(self, loop: Optional["LoopInfo"], instruction: "WhileInstr") -> "LoopDecision":
        """The decision for ``loop`` (raises :class:`~prodigy.analysis.loops.api.DecisionRequired`)."""

    def ask_param(self, task: "LoopTask", spec: "ParamSpec") -> Any:
        """A parameter of a strategy that the decision does not give."""

    def resolve_alias(self, task: "LoopTask", alias: "ParamSpec", raw: Any) -> Any:
        """The value of a parameter given in its alternative spelling."""

    def run_loop(self, task: "LoopTask") -> "LoopOutcome":
        """Runs the strategy of ``task`` and books its outcome."""

    def loop_iterate(self, task: "LoopTask", iterate: "LoopIterate") -> None:
        """Reports an iterate of a loop for the step trace."""

    def loop_query_bounds(self, kind: str, expression: "Expr") -> Optional[Tuple[Any, Any]]:
        """Bounds of a query directly after a loop that its strategy computed."""

    def loop_query_value(self, kind: str, expression: "Expr", distribution: Any) -> Optional[Any]:
        """The exact value of a query directly after a loop, if its strategy knows it."""

    def note(self, task: "LoopTask", message: str) -> None:
        """A message of a strategy for the loop's record."""

    def progress(self, task: "LoopTask", done: int, total: Optional[int], message: str = "") -> None:
        """Progress of a strategy."""

    # -- what the run books -----------------------------------------------------------------
    def on_instruction(self, instruction: Any) -> None:
        """Called before every instruction."""

    def on_normalize(self, error_prob: Measure) -> None:
        """Called when the result is conditioned on the observations."""

    def same_measure(self, before: Any, after: Any) -> None:
        """Books that an instruction kept the measure (for the upper track)."""

    def record_query(self, query: "QueryResult") -> None:
        """Books the value of a query."""

    def next_query_position(self) -> Tuple[Optional[int], Optional[int]]:
        """The source position of the next query."""

    def warn(self, message: str) -> None:
        """A warning for the result."""

    def report(self, text: str = "", *, end: str = "\n") -> None:
        """Shows what a part of the analysis does (a :class:`Reporter`); the parts never print themselves."""

    def unproven(self, message: str) -> None:
        """A side condition that could not be proven: the result has no guarantee."""

    def start_upper(self) -> None:
        """Starts the upper track of the run, if it carries one."""

    def advance_upper(self, instruction: "Instr", frame: "Frame") -> None:
        """Moves the upper track over ``instruction``."""

    def restrict_upper(self, variables: Sequence[str]) -> None:
        """Removes ``variables`` from the upper track."""

    def own_dist_registry(self) -> ContextManager["DistRegistry"]:
        """A fresh registry of ``dist`` sites for an analysis, unless it runs inside one (e.g. a function)."""


@dataclass(frozen=True)
class LoopIterate:
    """An iterate of an unrolling strategy, for the step trace (:meth:`~prodigy.analysis.loops.api.LoopTask.iterate`):
    ``terminated`` has left the loop after ``iteration`` iterations and is a lower bound of kind ``kind`` on the
    loop's output; the mass not accounted for is the mass of ``inside`` (still in the loop) or ``residual``."""

    iteration: int
    terminated: Union[Measure, Callable[[], Measure]]
    """The terminated part, or a function computing it (called only if the iterate is kept)."""
    inside: Optional[Measure] = None
    residual: Union[None, int, "Result", Callable[[Measure], "Result"]] = None
    """The mass still inside the loop, or a function of the terminated part computing it."""
    kind: str = _LOWER


class ProgramState(NamedTuple, Generic[T]):
    """The state of the forward analysis: the distribution of the terminated, valid runs and the mass of the runs
    that violated an observation (a distribution over the second-order variables, or a constant). Both are measures in
    the analysis of a program, and generating functions of any sign while the body of a loop runs on a candidate for
    its invariant."""

    dist: T
    error: T


def on_measures(state: ProgramState[T], reason: str,
                run: Callable[[ProgramState[Measure]], ProgramState[Measure]]) -> ProgramState[T]:
    """``run`` on ``state``, for an instruction that is defined on measures only (a loop, a query, a draw from a
    ``dist`` value). A state of measures is passed on as it is. A state of generating functions, which is reached only
    while a candidate is checked, goes through the escape :func:`~prodigy.distribution.measure.as_unproven_measure`
    with ``reason``, and comes back as generating functions."""
    dist, error = state
    if isinstance(dist, Measure):
        return run(ProgramState(dist, error))
    result = run(ProgramState(as_unproven_measure(dist, reason), as_unproven_measure(error, reason)))
    return ProgramState(function_of(result.dist, "the check of a candidate"),
                        function_of(result.error, "the check of a candidate"))


class Semantics(Protocol):  # pylint: disable=too-few-public-methods
    """How a frame runs instructions: :func:`~prodigy.analysis.analyzer.compute_semantics_in` (traced, with nested
    inference) or the variant of nested inference for the shells of loops."""

    def __call__(self, frame: "Frame", instruction: Union["Instr", Sequence["Instr"]],
                 state: ProgramState[T]) -> ProgramState[T]:
        ...


Analyzer = Callable[
    [Union["Instr", Sequence["Instr"]], "ProgramInfo", Measure, Measure, "ForwardAnalysisConfig"],
    Tuple[Measure, Measure]
]
"""The forward semantics with positional arguments (instructions, program, distribution, violation mass,
configuration), for the code that is not converted to :class:`Frame` yet (:meth:`Frame.as_analyzer`)."""


@dataclass(frozen=True)
class Frame:
    """What one handler call needs besides the state (see the module documentation)."""

    context: AnalysisContext
    """The run."""
    program: "ProgramInfo"
    """The program or function body being executed."""
    semantics: Semantics
    """How nested instructions run."""

    @property
    def config(self) -> "ForwardAnalysisConfig":
        """The configuration of the run: the context's, the one source of it."""
        return self.context.config

    def run(self, instruction: Union["Instr", Sequence["Instr"]], state: ProgramState[T]) -> ProgramState[T]:
        """The semantics of ``instruction`` (or a list of instructions) on ``state`` in this frame."""
        return self.semantics(self, instruction, state)

    def for_program(self, program: "ProgramInfo") -> "Frame":
        """The frame for executing ``program`` (e.g. a function body) in the same run."""
        return Frame(self.context, program, self.semantics)

    def as_analyzer(self) -> Analyzer:
        """This frame's semantics with positional arguments; the program passed to it selects the frame
        (:attr:`program`) of the call, the configuration must be the run's (:func:`require_run_config`)."""
        def analyze(instruction: Union["Instr", Sequence["Instr"]], program: "ProgramInfo",
                    distribution: Measure, error_prob: Measure,
                    config: "ForwardAnalysisConfig") -> Tuple[Measure, Measure]:
            require_run_config(self.context, config)
            result = Frame(self.context, program, self.semantics).run(instruction, ProgramState(distribution,
                                                                                                 error_prob))
            return result.dist, result.error
        return analyze


def require_run_config(context: AnalysisContext, config: "ForwardAnalysisConfig") -> None:
    """Raises :class:`ValueError` unless ``config`` is the configuration of ``context``: the positional semantics
    (:data:`Analyzer`) still takes a configuration, but a run has exactly one, its context's."""
    if config is not context.config and config != context.config:
        raise ValueError("The configuration passed to the analysis differs from the configuration of its session; "
                         "pass the session's configuration (session.config).")
