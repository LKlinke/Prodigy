from __future__ import annotations

import logging
import time
from typing import AbstractSet, Callable, Optional, Sequence, Union, get_args


from prodigy.language import Program, Instr, SkipInstr, AbortInstr, WhileInstr, LoopInstr, QueryInstr, Query, \
    ObserveInstr, ChoiceInstr, AsgnInstr, IfInstr, NatLitExpr
from prodigy.language.ast.expressions import InferExpr, SampleExpr
from prodigy.language.ast.instructions import CovarianceInstr, ExpectationInstr, ProbabilityQueryInstr, VarianceInstr
from prodigy.language.ast.walk import instr_exprs
from prodigy.language.draws import find_draw

from prodigy.analysis.checks import require_no_builtin
from prodigy.analysis.conditioning import NO_BOUND, BoundTooCoarseError, upper_bound_premise
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import (AnalysisContext, Analyzer, Frame, ProgramState,
                                      require_run_config)
from prodigy.analysis.exceptions import ObserveZeroEventError
from prodigy.analysis.instructionhandler import (assignment_handler, ite_handler, loop_handler, observe_handler,
                                                 probchoice_handler, query_handler, queryblock_handler,
                                                 while_handler)
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.loops.api import Bound
from prodigy.analysis import nested_inference
from prodigy.distribution.measure import GFMeasure, Measure
from prodigy.distribution.errors import MassAboveOneError, ZeroConditioningError
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def condition_distribution(context: AnalysisContext, dist: Measure,
                           error_prob: Measure) -> tuple[Measure, Measure]:
    """``dist`` conditioned on the observations, i.e. divided by the probability of a valid run
    (:meth:`~prodigy.distribution.measure.Measure.condition`). A lower bound stays one; an upper bound does if the
    premise of :func:`~prodigy.analysis.conditioning.upper_bound_premise` is proven, else the result has no guarantee
    (the proofs are in :mod:`prodigy.analysis.conditioning`)."""
    # lets the session rescale the residual mass of approximated loops
    context.on_normalize(error_prob)
    kind = context.scope.kind
    if kind == Bound.UPPER:
        premise = upper_bound_premise(dist, error_prob)
        if not premise.proven:
            context.unproven(f"{NO_BOUND}: {premise.reason}. The result has no guarantee.")
    try:
        return dist.condition(error_prob), error_prob
    except ZeroConditioningError as error:
        if kind == Bound.UPPER:
            raise BoundTooCoarseError(f"{NO_BOUND}: the probability of a valid run is not proven positive.") from error
        raise ObserveZeroEventError(str(error)) from error
    except MassAboveOneError as error:
        if kind in (Bound.EXACT, Bound.LOWER):
            raise ValueError(f"{error} The input has a mass greater than 1.") from error
        raise BoundTooCoarseError(f"{error} The approximation of a loop is too coarse; the program and its input may "
                                  "be fine.") from error


def compute_program(
        context: AnalysisContext, program: Program | ProgramInfo, dist: Measure,
        step_callback: Optional[Callable[[Instr, Measure, Measure], None]]
) -> tuple[Measure, Measure]:
    """The forward analysis of a whole program in ``context`` (:mod:`prodigy.analysis.context`), with the
    context's configuration: its instructions, the upper track, the conditioning on the observations, the values
    of dist variables. The entry point is :func:`~prodigy.analysis.session.compute_discrete_distribution`, which
    chooses the context and validates the input."""
    config = context.config
    logger.debug("Compute the distribution for\n%s\nand distribution %s", program, dist)

    # Inject the context from the parsed program into the initial distribution.
    prog_info = program if isinstance(program, ProgramInfo) else ProgramInfo(program)
    variables = set(prog_info.variables.keys()).union(dist.variables)
    parameters = set(prog_info.parameters.keys()).union(dist.parameters)
    initial_dist = dist.with_variables(*variables).with_parameters(*parameters)
    # Variables declared in blocks are 0 outside their block: an input value for them is dropped.
    block_variables = sorted(prog_info.program.block_variables)
    for var in block_variables:
        if var in dist.variables:
            initial_dist = initial_dist.assign(var, NatLitExpr(0))
    frame = frame_in(context, prog_info)
    # not initial_dist.zero(): its parameters would come back into an output that has none left (condition)
    state = ProgramState(initial_dist, GFMeasure.one(config.factory, *variables).zero())
    context.start_upper()
    for instr in prog_info.instructions:
        state = frame.run([instr], state)
        # a proven upper bound of a loop follows the program (prodigy.analysis.upper_track, #451)
        context.advance_upper(instr, frame)
        if step_callback is not None:
            step_callback(instr, state.dist, state.error)
    dist, error_prob = state
    if config.normalize:
        tracer = context.tracer
        started = time.perf_counter()
        before, error_before = dist, error_prob
        dist, error_prob = condition_distribution(context, dist, error_prob)
        if tracer is not None and not error_before.is_literally_zero():
            tracer.pseudo_step("normalize", "condition on the observations", ProgramState(before, error_before),
                               ProgramState(dist, error_prob), started)
    if block_variables and not dist.variables <= set(block_variables):
        # they are 0 here, so this only removes them from the variables of the result
        dist = dist.eliminate(*block_variables)
        context.restrict_upper(block_variables)
    if nested_inference.dist_variables(prog_info):
        # the values of dist variables are reported apart from the program state
        context.dist_values = nested_inference.dist_values(dist, prog_info, context.dist_registry)
        dist = nested_inference.strip_dist_variables(dist, prog_info)
        error_prob = nested_inference.strip_dist_variables(error_prob, prog_info)
    return dist, error_prob


def frame_in(context: AnalysisContext, prog_info: ProgramInfo) -> Frame:
    """The frame that runs ``prog_info``'s instructions in ``context`` with the full semantics
    (:func:`compute_semantics_in`)."""
    return Frame(context, prog_info, compute_semantics_in)


def analyzer_in(context: AnalysisContext) -> Analyzer:
    """The forward semantics in ``context`` with positional arguments, for the code that takes an
    :data:`~prodigy.analysis.context.Analyzer` (the comparison, the witness search, the loop checks). The
    configuration passed to it must be the context's (:func:`~prodigy.analysis.context.require_run_config`)."""
    def analyze(instruction: Union[Instr, Sequence[Instr]], prog_info: ProgramInfo, distribution: Measure,
                error_prob: Measure, config: ForwardAnalysisConfig) -> tuple[Measure, Measure]:
        require_run_config(context, config)
        result = frame_in(context, prog_info).run(instruction, ProgramState(distribution, error_prob))
        return result.dist, result.error
    return analyze


QUERIES = get_args(Query)
"""The classes of the query instructions."""


def compute_semantics_in(frame: Frame, instruction: Union[Instr, Sequence[Instr]],
                         state: ProgramState) -> ProgramState:
    """The semantics of ``instruction`` (or a list of instructions) on ``state`` in ``frame``.
    Every single instruction passes the context (:meth:`~prodigy.analysis.context.AnalysisContext.on_instruction`)
    and its step trace, if one is recorded (:mod:`prodigy.analysis.trace`)."""
    if isinstance(instruction, list):
        for instr in instruction:
            state = compute_semantics_in(frame, instr, state)
        return state
    session = frame.context
    session.on_instruction(instruction)
    # a sub-analysis (e.g. the check of a candidate) is silent, so it has no steps
    if session.tracer is None or not session.tracer.wants(instruction):
        return untraced_semantics(frame, instruction, state)
    return _traced_semantics(frame, instruction, state)


def _traced_semantics(frame: Frame, instruction: Union[Instr, Sequence[Instr]],
                      state: ProgramState) -> ProgramState:
    """:func:`untraced_semantics` as a step of the trace."""
    tracer = frame.context.tracer
    assert tracer is not None
    token = tracer.begin(instruction, state.dist, state.error)
    try:
        result = untraced_semantics(frame, instruction, state)
    except BaseException as exc:
        tracer.fail(token, exc)
        raise
    tracer.finish(token, result.dist, result.error)
    return result


def untraced_semantics(frame: Frame, instruction: Union[Instr, Sequence[Instr]],
                       state: ProgramState) -> ProgramState:
    """The rule of ``instruction`` without the step trace: the checks and the nested inference that apply to
    every instruction, then the handler of its construct (:func:`_handle`). Nested instructions run with
    ``frame``'s semantics."""
    if isinstance(instruction, Sequence):
        for instr in instruction:
            state = untraced_semantics(frame, instr, state)
        return state
    _check_no_draw_in_condition(frame.context, instruction)
    require_no_builtin(instr_exprs(instruction), frame.context.spell)
    nested = _nested_inference(frame, instruction, state.dist.variables)
    if nested is not None:
        return nested(state)
    return _handle(frame, instruction, state)


def _handle(frame: Frame, instruction: Instr, state: ProgramState) -> ProgramState:
    """One rule of the forward semantics (``docs/source/semantics.md``) per construct."""
    # pylint: disable=too-many-return-statements  # one per construct
    match instruction:
        case SkipInstr():
            return state
        case AbortInstr():  # the run diverges
            return ProgramState(state.dist.zero(), state.error)
        case WhileInstr():
            return while_handler.handle(frame, instruction, state)
        case IfInstr():
            return ite_handler.handle(frame, instruction, state)
        case AsgnInstr():
            return assignment_handler.handle(frame, instruction, state)
        case ChoiceInstr():
            return probchoice_handler.handle(frame, instruction, state)
        case ObserveInstr():
            return observe_handler.handle(frame, instruction, state)
        case LoopInstr():
            return loop_handler.handle(frame, instruction, state)
        case QueryInstr():
            return queryblock_handler.handle(frame, instruction, state)
        case _ if isinstance(instruction, QUERIES):
            return _query(frame, instruction, state)
    raise TypeError("illegal instruction")


def _query(frame: Frame, instruction: Query, state: ProgramState) -> ProgramState:
    """A query is answered on the distribution conditioned on the observations (if the configuration normalises),
    and without the encoding of the dist variables; the state that follows is the conditioned one."""
    distribution, error_prob = state
    if frame.config.normalize:
        unconditioned = error_prob.is_literally_zero()
        # evaluate queries on the conditioned distribution
        conditioned, error_prob = condition_distribution(frame.context, distribution, error_prob)
        if unconditioned:
            # dividing by one does not change the measure
            frame.context.same_measure(distribution, conditioned)
        distribution = conditioned
        error_prob = error_prob.zero()
    if nested_inference.dist_variables(frame.program):
        # queries are about the program state; the dist variables stay for later instructions
        stripped = nested_inference.strip_dist_variables(distribution, frame.program)
        answered = query_handler.handle(frame, instruction, ProgramState(stripped, error_prob))
        return ProgramState(distribution, answered.error)
    return query_handler.handle(frame, instruction, ProgramState(distribution, error_prob))


_CONDITIONS = {IfInstr: "the guard of if", WhileInstr: "the guard of while",
               ObserveInstr: "observe", ProbabilityQueryInstr: "a query", ExpectationInstr: "a query",
               VarianceInstr: "a query", CovarianceInstr: "a query"}


def _check_no_draw_in_condition(context: AnalysisContext, instruction: Instr) -> None:
    """A draw (e.g. ``geometric(1/2)``) inside a guard, an observation or a query is not
    implemented: unlike an assignment (:mod:`prodigy.language.draws`), there is no variable to draw it
    into. Raises a ``NotImplementedError`` that names the draw."""
    where = _CONDITIONS.get(type(instruction))
    if where is None:
        return
    conditions = [getattr(instruction, name) for name in ("cond", "expr", "lhs", "rhs")
                  if getattr(instruction, name, None) is not None]
    for condition in conditions:
        draw = find_draw(condition)
        if draw is not None:
            session = context
            raise NotImplementedError(
                f"Sampling inside {where} ({session.spell(draw)} in {session.spell(condition)}) is not "
                f"implemented. Draw the value into a variable first and use the variable there.")


def _nested_inference(frame: Frame, instruction: Instr, variables: AbstractSet[str]
                      ) -> Optional[Callable[[ProgramState], ProgramState]]:
    """The rule of an instruction that :mod:`prodigy.analysis.nested_inference` handles, for a state with
    ``variables``: loops with dist variables, ``Pr[d …]``/``Ex[d]`` in an instruction, ``infer``, ``sample`` and copies
    of dist values. ``None`` for all others."""
    if isinstance(instruction, (WhileInstr, LoopInstr)) \
            and nested_inference.binds_dist_variables(frame, instruction, variables):
        return lambda state: nested_inference.run_loop(frame, instruction, state, untraced_semantics)
    if nested_inference.has_dist_queries(instruction):
        return lambda state: nested_inference.resolve_queries(frame, instruction, state, untraced_semantics)
    if isinstance(instruction, AsgnInstr):
        if isinstance(instruction.rhs, InferExpr):
            return lambda state: nested_inference.infer(frame, instruction, state)
        if isinstance(instruction.rhs, SampleExpr):
            return lambda state: nested_inference.sample(frame, instruction, state)
        if instruction.lhs in nested_inference.dist_variables(frame.program):
            return lambda state: nested_inference.copy_dist(frame, instruction, state)
    return None
