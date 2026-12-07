"""The command group ``prodigy``: its global options become the :class:`ForwardAnalysisConfig` of the command."""
from typing import Any, Dict, Optional, Tuple

import click
from click.shell_completion import BashComplete, CompletionItem, add_completion_class

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.exceptions import (ConfigurationError, HeuristicsError, InvalidProbabilityError,
                                         UndefinedDistributionError, UnsupportedFeatureError, VerificationError)
from prodigy.analysis.tools import (SELECTABLE_POSITIVITY_HEURISTICS, InputDistributionError, PositivityHeuristics,
                                    SolverType, SynthesisStrategies, TemplateHeuristics)
from prodigy.util.short_forms import ShortForms

COMMAND_SHORT_FORM_EXCEPTIONS: Dict[str, str] = {
    "invariant_synthesis": "synth",  # the rule gives is
    "loop_strategies": "strategies",  # the rule gives ls
}
"""The listed exceptions of decision 32 (``design-measure.md``) among the commands: they replace the rule's short
form. A new exception needs a decision."""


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
    """The command group: reports programs the analysis cannot handle as a plain error instead of a traceback, and
    gives every command a short form (decisions 31 and 32 of ``design-measure.md``), accepted as the command
    (``prodigy lps``), shown by ``prodigy --help`` and not offered by the shell completion, which completes the
    long names. A command whose name or short form clashes with another command's is refused."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # click's own signature
        super().__init__(*args, **kwargs)
        self.short_forms = ShortForms("command", COMMAND_SHORT_FORM_EXCEPTIONS)

    def add_command(self, cmd: click.Command, name: Optional[str] = None) -> None:
        name = name or cmd.name
        if name is not None:
            if name in self.commands:
                raise ValueError(f"A command named {name!r} is already registered")
            self.short_forms.add(name)
        super().add_command(cmd, name)

    def get_command(self, ctx: click.Context, cmd_name: str) -> Optional[click.Command]:
        """The command ``cmd_name``: first as a long name, then as a short form (exactly)."""
        return super().get_command(ctx, self.short_forms.resolve(cmd_name) or cmd_name)

    def resolve_command(self, ctx: click.Context, args: list[str]
                        ) -> Tuple[Optional[str], Optional[click.Command], list[str]]:
        """As Click's, with the long name of a command typed as its short form (``ctx.invoked_subcommand``)."""
        name, cmd, rest = super().resolve_command(ctx, args)
        return (cmd.name if cmd is not None else name), cmd, rest

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        """The commands of ``--help``, each with its short form where it differs from the name."""
        rows = []
        for name in self.list_commands(ctx):
            cmd = self.get_command(ctx, name)
            if cmd is None or cmd.hidden:
                continue
            short = self.short_forms.short_form(name)
            rows.append((name if short == name else f"{name} ({short})", cmd))
        if rows:
            # the first column is at most 30 wide (Click wraps longer labels), so the help gets the rest
            limit = formatter.width - 6 - min(30, max(len(label) for label, _ in rows))
            with formatter.section("Commands"):
                formatter.write_dl([(label, cmd.get_short_help_str(limit)) for label, cmd in rows])

    def invoke(self, ctx: click.Context) -> Any:  # click leaves the return value of a command untyped
        try:
            return super().invoke(ctx)
        except (UnsupportedFeatureError, UndefinedDistributionError, InputDistributionError, HeuristicsError,
                VerificationError, InvalidProbabilityError) as exc:
            # e.g. a refuted sub-invariant (#321) or the undecided candidates of a synthesis
            raise click.ClickException("\n".join([str(exc), *getattr(exc, "messages", ())])) from exc


def _synthesis(strategy: str, template_heuristic: Optional[str], pos_heuristic: Optional[str]
               ) -> Tuple[SynthesisStrategies, TemplateHeuristics, PositivityHeuristics]:
    """The strategy and heuristics of occupation invariant synthesis (``rational_function_enumeration``) from the
    options ``--strategy``, ``--template-heuristic`` and ``--positivity-rule``."""
    synthesis_strategy = SynthesisStrategies.__members__[strategy.upper()]
    if synthesis_strategy != SynthesisStrategies.FROM_HEURISTICS and (template_heuristic or pos_heuristic):
        raise click.UsageError("--template-heuristic and --positivity-rule only apply to --strategy from_heuristics.")
    return (synthesis_strategy, TemplateHeuristics.__members__[(template_heuristic or 'default').upper()],
            PositivityHeuristics.__members__[(pos_heuristic or 'default').upper()])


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
@click.option("--strategy",
              type=click.Choice([name.lower() for name in SynthesisStrategies.__members__], case_sensitive=False),
              required=False, default='default', show_default=True,
              help="Strategy for occupation invariant synthesis (rational_function_enumeration). 'from_heuristics' "
                   "combines the heuristics given with --template-heuristic and --positivity-rule.")
@click.option("--solver", type=str, required=False, default='sympy')
@click.option("--template-heuristic",
              type=click.Choice([name.lower() for name in TemplateHeuristics.__members__], case_sensitive=False),
              required=False, default=None,
              help="Template heuristic for --strategy from_heuristics (default: default, rational functions).")
@click.option("--positivity-rule", "pos_heuristic",
              type=click.Choice(SELECTABLE_POSITIVITY_HEURISTICS, case_sensitive=False),
              required=False, default=None,
              help="Positivity rule that filters the candidates of --strategy from_heuristics (default: default, "
                   "i.e. mixed_rat_func). The non-negativity of the chosen invariant is proven with all rules.")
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
        engine: str, strategy: str, solver: str, template_heuristic: Optional[str], pos_heuristic: Optional[str],
        intermediate_results: bool, stepwise: bool, no_simplification: bool,
        use_latex: bool, no_normalize: bool, show_all_invs: bool) -> None:
    ctx.ensure_object(dict)
    # checked in this order: solver, synthesis options, engine
    solver_type = _solver(solver)
    synthesis_strategy, template, positivity = _synthesis(strategy, template_heuristic, pos_heuristic)
    engine_choice = _engine(engine)
    ctx.obj['CONFIG'] = ForwardAnalysisConfig(
        engine=engine_choice,
        show_intermediate_steps=intermediate_results,
        step_wise=stepwise,
        use_simplification=not no_simplification,
        use_latex=use_latex,
        normalize=not no_normalize,
        strategy=synthesis_strategy,
        templ_heuristic=template,
        positivity_heuristic=positivity,
        show_all_invs=show_all_invs,
        solver_type=solver_type
    )
    # The engine settings (simplification, LaTeX output) hold for this command, printing included.
    ctx.with_resource(ctx.obj['CONFIG'].activate())
