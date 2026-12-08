"""The command group ``prodigy``: its global options become the :class:`ForwardAnalysisConfig` of the command."""
from typing import Any, Tuple

import click
from click.shell_completion import BashComplete, CompletionItem, add_completion_class

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.exceptions import (ConfigurationError, HeuristicsError, InvalidProbabilityError,
                                         UndefinedDistributionError, UnsupportedFeatureError, VerificationError)
from prodigy.analysis.tools import InputDistributionError, SolverType

class _BashComplete(BashComplete):
    """bash's completion, with words that contain ``=`` put back together: bash splits a word at ``=``
    (``COMP_WORDBREAKS``), so ``--loop 0=it`` arrives as ``--loop 0 = it`` and ``--loop 0=`` as ``--loop 0 =``.
    The completion sees the whole word (``0=it``), and bash gets back only the part it replaces (``iterate``,
    or ``=auto`` for the word ``=``)."""

    _replaced = ""
    """The start of the whole word that bash keeps (it is not in the word bash replaces)."""

    def get_completion_args(self) -> Tuple[list[str], str]:
        args, incomplete = super().get_completion_args()
        if incomplete == "=" and args:
            self._replaced = args[-1]
            return args[:-1], args[-1] + incomplete
        if len(args) >= 2 and args[-1] == "=":
            self._replaced = args[-2] + "="
            return args[:-2], self._replaced + incomplete
        return args, incomplete

    def format_completion(self, item: CompletionItem) -> str:
        if self._replaced and item.value.startswith(self._replaced):
            item = CompletionItem(item.value[len(self._replaced):], type=item.type, help=item.help)
        return super().format_completion(item)


add_completion_class(_BashComplete)


class _CliGroup(click.Group):
    """The command group: reports programs the analysis cannot handle as a plain error instead of a traceback."""

    def invoke(self, ctx: click.Context) -> Any:  # click leaves the return value of a command untyped
        try:
            return super().invoke(ctx)
        except (UnsupportedFeatureError, UndefinedDistributionError, InputDistributionError, HeuristicsError,
                VerificationError, InvalidProbabilityError) as exc:
            # e.g. a refuted sub-invariant (#321) or the undecided candidates of a synthesis
            raise click.ClickException("\n".join([str(exc), *getattr(exc, "messages", ())])) from exc


def _solver(solver: str) -> SolverType:
    try:
        return SolverType.named(solver)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--solver") from exc


def _engine(engine: str) -> ForwardAnalysisConfig.Engine:
    try:
        return ForwardAnalysisConfig.Engine.from_name(engine)
    except ConfigurationError as exc:
        raise click.BadParameter(str(exc), param_hint="--engine") from exc


@click.group(cls=_CliGroup)
@click.pass_context
@click.option('--engine', type=str, required=False, default='')
@click.option("--solver", type=str, required=False, default='sympy')
@click.option('--intermediate-results', is_flag=True, required=False, default=False,
              help="Print every step of the analysis (line, instruction, distribution, guarantee) as it is done. "
                   "'prodigy analyze --steps' records the same steps, with --json as JSON.")
@click.option("--stepwise", is_flag=True, required=False, default=False,
              help="Like --intermediate-results, and wait for Enter after each step.")
@click.option('--no-simplification', is_flag=True, required=False, default=False,
              help="Show the result as computed. By default the shown result (not the computation) is simplified "
                   "with bounded effort: the shortest of cheap exact rewrites (together, cancel, factor) that is "
                   "checked to be equal, within a time limit of a few seconds.")
@click.option('--use-latex', is_flag=True, required=False, default=False)
@click.option("--no-normalize", is_flag=True, required=False, default=False)
@click.option("--show-all-invs", is_flag=True, required=False, default=False)
# one parameter per option, as click passes them; they are most of the locals
def cli(ctx: click.Context, *,  # pylint: disable=too-many-arguments,too-many-locals
        engine: str, solver: str,
        intermediate_results: bool, stepwise: bool, no_simplification: bool,
        use_latex: bool, no_normalize: bool, show_all_invs: bool) -> None:
    ctx.ensure_object(dict)
    # checked in this order: solver, engine
    solver_type = _solver(solver)
    engine_choice = _engine(engine)
    ctx.obj['CONFIG'] = ForwardAnalysisConfig(
        engine=engine_choice,
        show_intermediate_steps=intermediate_results,
        step_wise=stepwise,
        use_simplification=not no_simplification,
        use_latex=use_latex,
        normalize=not no_normalize,
        show_all_invs=show_all_invs,
        solver_type=solver_type
    )
    # The engine settings (simplification, LaTeX output) hold for this command, printing included.
    ctx.with_resource(ctx.obj['CONFIG'].activate())
