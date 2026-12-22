"""Commands for single proof rules: ``compare`` (equivalence of two programs), ``independence`` (of variables) and
``synthesize`` (occupation invariants: the check of a candidate or the rational function enumeration). The commands
of v0.6 ``evt_lower_bound`` and ``evt_sandwich`` (in v0.7.0 development ``check_finite_occupation_subinvariant``
and ``linear_program_search``) were removed: ``prodigy analyze --loop 0=cfos:subinvariant=…`` and
``--loop 0=lps`` run their strategies."""
import time
from itertools import combinations
from typing import IO, Any, Optional, Set, Tuple

import click

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.session import (AnalysisSession, InteractiveDecisions, compute_discrete_distribution,
                                      compute_semantics)
from prodigy.analysis.loop_strategies import CandidateKind, LoopDecision, LoopTask, get_loop_strategy
from prodigy.analysis.tools import (DEFAULT_MAX_DEGREE, DEFAULT_SYNTHESIS_TIME_LIMIT, DEFAULT_TEMPLATE_TIME_LIMIT,
                                    ProgramInfo, ProgramState, RationalFunctionEnumeration, UserInput, compare,
                                    frame_in)
from prodigy.analysis.tools import independent_vars as get_independent_vars_of
from prodigy.cli.common import (checked_program, expression_option, initial_distribution, synthesis_options,
                                syntax_option)
from prodigy.cli.group import cli
from prodigy.cli.output import print_comparison
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import GFMeasure, Measure, function_of
from prodigy.language import Program, Var, WhileInstr
from prodigy.util.color import Style

EXIT_EQUIVALENT = 0
"""Exit code of ``prodigy compare``: equivalence is proven."""
EXIT_NOT_EQUIVALENT = 3
"""Exit code of ``prodigy compare``: a witness proves the programs different."""
EXIT_UNDECIDED = 4
"""Exit code of ``prodigy compare``: neither is proven (also if only one direction is)."""

_VERDICT_EXIT = {"equivalent": EXIT_EQUIVALENT, "not_equivalent": EXIT_NOT_EQUIVALENT, "unknown": EXIT_UNDECIDED}


@cli.command('compare')
@click.pass_context
@click.argument('program_file', type=click.File('r'))
@click.argument('other_program_file', type=click.File('r'))
@synthesis_options
@syntax_option
def compare_programs(ctx: click.Context, *, program_file: IO, other_program_file: IO, syntax: Optional[str]) -> None:
    """
    Checks whether two programs are equivalent, i.e. have the same output distribution for every input,
    e.g. a while loop and a loop-free invariant program, both .ppy. Loops are decided interactively, as in
    `prodigy main`.

    The verdict is sound: "equivalent" only if the check proves equality and both analyses are exact,
    "not equivalent" only with a witness (an output state whose probabilities provably differ on one
    input), "undecided" otherwise, with the reason (e.g. only one direction is proven because a loop was
    handled by an invariant, which gives an upper bound).

    Exit codes: 0 equivalent, 3 not equivalent, 4 undecided; 1 and 2 are errors (e.g. a syntax error).
    """
    _, prog = checked_program(program_file, syntax)
    _, other_prog = checked_program(other_program_file, syntax)

    start = time.perf_counter()
    # the witness search analyses the programs again and takes the answers given for the check
    session = AnalysisSession(None, config=ctx.obj['CONFIG'],
                              provider=InteractiveDecisions(remember=True), parameter_synthesis="allow")
    session.detached_session = True
    comparison = compare(prog, other_prog, session)
    stop = time.perf_counter()
    print_comparison(comparison, program_file.name, other_program_file.name)
    print(f"CPU-time elapsed: {stop - start:04f} seconds")
    ctx.exit(_VERDICT_EXIT[comparison.verdict.name])


def _exact_independence(config: ForwardAnalysisConfig, prog: Program) -> Set[frozenset[Var]]:
    """The pairs of variables that are independent in the output distribution (from the program's start in 0)."""
    dist, _ = compute_discrete_distribution(prog, GFMeasure.one(config.factory, *prog.variables.keys()), config)
    def marginal(*variables: Var) -> GeneratingFunction:
        return function_of(dist.marginal(*variables), "the check of independence")

    marginals = {var: marginal(var) for var in prog.variables}
    return {frozenset({v_1, v_2}) for v_1, v_2 in combinations(prog.variables, 2)
            if marginal(v_1, v_2).is_equal(marginals[v_1] * marginals[v_2]).proven}


@cli.command('independence')
@click.pass_context
@click.argument('program_file', type=click.File('r'))
@click.option('--compute-exact', is_flag=True, required=False, default=False)
@syntax_option
def independence(ctx: click.Context, *, program_file: IO, compute_exact: bool,
                     syntax: Optional[str]) -> Set[frozenset[Var]]:
    """
    Outputs an under-approximation or the actual result of the pairwise stochastic independence relation.

    :param program_file: the program file of interest
    :param compute_exact: if True, also compute and return the actual stochastic independencies
    :return: under-approximation or the actual relation
    """
    _, prog = checked_program(program_file, syntax)

    start = time.perf_counter()
    indep_rel: Set[frozenset[Var]] = get_independent_vars_of(prog)
    stop = time.perf_counter()
    print(Style.OKBLUE + "Under-approximation: \t" + str(indep_rel) +
          Style.RESET)
    print(f"CPU-time elapsed: {stop - start:04f} seconds")

    if compute_exact:
        underapprox_rel = indep_rel
        start = time.perf_counter()
        indep_rel = _exact_independence(ctx.obj['CONFIG'], prog)
        stop = time.perf_counter()
        difference = indep_rel - underapprox_rel
        print(Style.OKBLUE + "Exact result: \t\t" + str(indep_rel) +
              Style.RESET)
        print(Style.OKBLUE + "Difference: \t\t" + str(difference) +
              Style.RESET)
        print(f"CPU-time elapsed: {stop - start:04f} seconds")

    return indep_rel


@cli.command('synthesize')
@click.pass_context
@click.argument('program_file', type=click.File('r'))
@click.option('--invariant', is_flag=False, type=str, required=False)
@click.argument('input_dist', type=str, required=False)
@click.option('--max-degree', type=click.IntRange(min=0), default=DEFAULT_MAX_DEGREE, show_default=True,
              help="Maximal degree of the templates (numerator degree in each variable).")
@click.option('--time-limit', type=click.IntRange(min=1), default=DEFAULT_SYNTHESIS_TIME_LIMIT, show_default=True,
              help="Seconds after which the synthesis stops without a result.")
@click.option('--template-time-limit', type=click.IntRange(min=1), default=DEFAULT_TEMPLATE_TIME_LIMIT,
              show_default=True, help="Seconds after which a single template is skipped.")
@synthesis_options
@syntax_option
def synthesize(  # pylint: disable=too-many-arguments  # one parameter per option, as click passes them
        ctx: click.Context, *, program_file: IO, invariant: Optional[str], input_dist: Optional[str],
        max_degree: int, time_limit: int, template_time_limit: int, syntax: Optional[str]) -> None:
    """
    Checks the occupation invariant given with --invariant (solving for its parameters), or searches one by
    rational function enumeration, for the loop of the given input file.
    Supports a loop-free program to prefix the actual loop describing an initial distribution.
    """
    _, prog = checked_program(program_file, syntax)
    if invariant:
        invariant = expression_option(invariant, "--invariant", prog)
    _invariant_synthesis(AnalysisSession.detached(ctx.obj["CONFIG"]), prog, invariant, input_dist,
                         limits=(max_degree, time_limit, template_time_limit))


def _invariant_synthesis(session: AnalysisSession, prog: Program, invariant: Optional[str],
                         input_dist: Optional[str], *, limits: Tuple[int, int, int]) -> None:
    """Checks ``invariant`` for the only loop of ``prog``, or synthesises one if it is not given, in ``session``;
    ``limits`` are the maximal degree of the templates and the time limits of the synthesis and of one template
    (seconds)."""
    config: ForwardAnalysisConfig = session.config
    frame = frame_in(session, ProgramInfo(prog))
    max_degree, time_limit, template_time_limit = limits
    # isolate the initial distribution description from the actual while loop.
    loops = [1 if isinstance(instr, WhileInstr) else 0 for instr in prog.instructions]
    if sum(loops) > 1:
        raise ValueError(f"There are {sum(loops)} loops in the program. Only 1 is supported.")

    # compute the initial distribution with respect to the user specified configuration
    entered = initial_distribution(config, input_dist, prog)
    dist, _ = compute_semantics(prog.instructions[:loops.index(1)], ProgramInfo(prog),
                                ProgramState(entered, GFMeasure.empty(config.factory)), session=session)

    start = time.perf_counter()
    loop = prog.instructions[loops.index(1)]
    assert isinstance(loop, WhileInstr)
    state: ProgramState[Measure] = ProgramState(dist, GFMeasure.empty(config.factory))
    if invariant:
        task = _loop_task("check-occupation-invariant", {"invariant": invariant}, frame, loop, state)
        list(UserInput(task, None, param="invariant", kind=CandidateKind.SUPERINVARIANT))
    else:
        task = _loop_task("rational-function-enumeration", {"max-degree": max_degree, "time-limit": time_limit,
                                                             "template-time-limit": template_time_limit},
                          frame, loop, state)
        list(RationalFunctionEnumeration(task, None))
    print(f"CPU-time elapsed: {time.perf_counter() - start:04f} seconds")


def _loop_task(strategy: str, params: Any, frame: Any, loop: WhileInstr, state: ProgramState[Measure]) -> LoopTask:
    """The task of the strategy ``strategy`` with ``params`` for ``loop`` on ``state``, run in ``frame``, for a
    command that runs one of its candidate generators."""
    return LoopTask(instruction=loop, frame=frame, state=state, loop=None, decision=LoopDecision(strategy, params),
                    strategy=get_loop_strategy(strategy))
