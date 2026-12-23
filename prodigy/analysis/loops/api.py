"""
-----------------------------------
Loop strategies (the vocabulary)
-----------------------------------

A *loop strategy* tells the forward analysis how to deal with one ``while`` loop:
iterate it a number of times, check a user-provided invariant, enumerate rational functions for an
occupation invariant, and so on.

This module makes strategies explicit data:

* :class:`ParamSpec` describes one parameter (type, label, historic CLI prompt, default).
* :class:`LoopStrategy` describes one strategy: a candidate generator (:class:`CandidateGenerator`, proposing
  :class:`Candidate` objects of a :class:`CandidateKind`), the proof rule it applies, a stopping policy and a
  presentation, with its stable name, group, texts, parameters, nominal soundness and the bounds it
  :class:`Delivers`.
* :class:`LoopTask` is what a strategy receives: the loop, the incoming distribution and
  a way to read its parameters (from the session's decisions, or interactively).
* :class:`LoopOutcome` is what a strategy returns: the outgoing distribution plus what
  is known about it (exact, lower bound with residual mass, upper bound, unknown) and a
  certificate that a front end can display or re-check.

Strategies are registered by name (:mod:`prodigy.analysis.loops.registry`), so additional strategies appear in
the CLI menu, the JSON API and the web GUI without touching those front ends: call
:func:`~prodigy.analysis.loops.registry.register_loop_strategy` at import time.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from enum import Enum
from typing import (TYPE_CHECKING, Any, Callable, Dict, Generic, Iterable, Iterator, List, Mapping, Optional,
                    Protocol, Tuple, TypeVar, Union)

import attr

from prodigy.language import Expr, Instr, Program, WhileInstr
from prodigy.language.outline import LoopInfo, is_query, outline

from prodigy.analysis.context import LoopIterate
from prodigy.analysis.exceptions import UnsupportedLoopError
from prodigy.distribution.values import Verdict

if TYPE_CHECKING:  # pragma: no cover
    import sympy

    from prodigy.analysis.config import ForwardAnalysisConfig
    from prodigy.analysis.context import AnalysisContext, Analyzer, Frame, ProgramState
    from prodigy.analysis.instructionhandler.program_info import ProgramInfo
    from prodigy.distribution import GeneratingFunction
    from prodigy.distribution.measure import Measure
    from prodigy.distribution.result import Result


class Bound:
    """What is known about a distribution computed by (part of) an analysis.

    The values are compared to the *exact* semantics of the program:

    * ``EXACT``: equal to the exact semantics (certified).
    * ``LOWER``: coefficient-wise below the exact semantics; the mass that is not
      accounted for is at most the recorded *residual mass*. No termination assumption.
    * ``UPPER``: coefficient-wise above the exact semantics (``upper_bound_by_superinvariant``).
    * ``UNKNOWN``: an approximation without a guaranteed direction, or a result whose
      side conditions could not be checked.
    """
    EXACT = "exact"
    LOWER = "lower"
    UPPER = "upper"
    UNKNOWN = "unknown"

    ALL = (EXACT, LOWER, UPPER, UNKNOWN)

    @staticmethod
    def combine(first: str, second: str) -> str:
        """Kind of a composition of two analysis steps (sequential or parallel)."""
        if first == Bound.EXACT:
            return second
        if second == Bound.EXACT:
            return first
        if first == second:
            return first
        return Bound.UNKNOWN


Mass = Union[int, Fraction, str, "sympy.Expr", "Result"]
"""A probability mass as the analysis carries it: a result (an expression of the language; the loop rules ask the
measures for their masses), an exact number, or the SymPy expression or text of a certificate of the linear program
(``linear-program-search``, computed in the product form until rule PR 3b of #552)."""


@dataclass(frozen=True)
class Guarantee:
    """What is known about a distribution computed by (part of) an analysis, compared to the exact semantics: its
    :class:`Bound` ``kind``; for ``LOWER``, the ``residual`` mass not accounted for (in the units of the incoming
    distribution, before any later normalisation); and ``upper``, a proven coefficient-wise upper bound on the
    exact distribution if one is known (:mod:`prodigy.analysis.upper_track`)."""

    kind: str = Bound.EXACT
    residual: Mass = 0
    upper: Optional["Measure"] = None

    @property
    def lower_residual(self) -> Optional[Mass]:
        """The residual mass of a lower bound, ``None`` for any other kind."""
        return self.residual if self.kind == Bound.LOWER else None


def _missing(raw: Any) -> bool:
    return raw is None or (isinstance(raw, str) and raw.strip() == "")


def _parse_int(raw: Any) -> int:
    if isinstance(raw, bool):
        raise ValueError("must be a whole number")
    if isinstance(raw, int):
        return raw
    try:
        return int(str(raw).strip())
    except ValueError:
        raise ValueError(f"must be a whole number, not {str(raw).strip()!r}") from None


def _parse_probability(raw: Any) -> str:
    """Accepts 0.99, "0.99", "99/100"; returns a normalised string."""
    text = str(raw).strip()
    try:
        value = Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"must be a probability such as 0.99 or 99/100, not {text!r}") from None
    if not 0 <= value <= 1:
        raise ValueError("must be a probability between 0 and 1")
    return text


def _parse_text(raw: Any) -> str:
    text = str(raw)
    if text.strip() == "":
        raise ValueError("expected a non-empty value")
    return text


def _parse_expression(raw: Any) -> str:
    """A generating function given from outside (CLI, decisions, GUI), checked before any engine
    sees it: SymPy's parser evaluates Python code. Returns it in the engines' spelling (powers as
    ``^``, which GiNaC needs); raises ``ValueError`` (a
    :class:`~prodigy.analysis.ai_candidates.CandidateError`) for anything else
    (:func:`~prodigy.language.expression_allowlist.admissible_expression`)."""
    # pylint: disable=import-outside-toplevel
    from prodigy.language.expression_allowlist import MATH_FUNCTIONS, admissible_expression
    return admissible_expression(_parse_text(raw).strip(), functions=MATH_FUNCTIONS)


def _parse_shapes(raw: Any) -> str:
    """Template shapes of ``linear-program-search`` (``rates;periods;tail starts``), checked by the allowlist of
    :func:`~prodigy.analysis.loops.invariants.bounds.parameters.parse_template_shapes`; returns the text, which the
    strategy reads again into shapes."""
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.loops.invariants.bounds.parameters import parse_template_shapes
    text = _parse_text(raw).strip()
    parse_template_shapes(text)
    return text


UNLIMITED = "unlimited"
"""The value of an :attr:`ParamSpec.unlimited` parameter without a limit."""

_PARSERS: Dict[str, Callable[[Any], Any]] = {
    "int": _parse_int,
    "probability": _parse_probability,
    "program": _parse_text,
    "expression": _parse_expression,
    "file": _parse_text,
    "choice": _parse_text,
    "shapes": _parse_shapes,
}


# A record: one field per property of a strategy parameter shown in the CLI and GUI.
@dataclass(frozen=True)
class ParamSpec:  # pylint: disable=too-many-instance-attributes
    """One parameter of a loop strategy."""

    name: str
    """Key in :attr:`LoopDecision.params`."""

    kind: str
    """One of ``int``, ``probability``, ``program`` (program source), ``expression``
    (generating-function expression), ``file`` (path, CLI only), ``choice``, ``shapes`` (template shapes of
    ``linear-program-search``, a text field in the GUI)."""

    label: str
    """Short label for forms."""

    prompt: str = ""
    """Prompt used by the interactive CLI (kept identical to the historic prompts)."""

    default: Any = None
    """Default used by non-interactive front ends when the parameter is missing."""

    help: str = ""
    """One-sentence explanation for forms and ``--help`` texts."""

    minimum: Optional[int] = None
    """Lower bound for ``int`` parameters."""

    choices: Tuple[str, ...] = ()
    """Allowed values for ``choice`` parameters; for ``shapes`` parameters the words admitted besides shapes (such
    as ``none``), returned as they are."""

    alias_of: Optional[str] = None
    """If set, this parameter is an alternative way to provide ``alias_of``
    (e.g. an invariant *file* instead of the invariant *source*)."""

    optional: bool = False
    """Optional parameters are never asked for; if missing, :attr:`default` (or ``None``)
    is used."""

    unlimited: bool = False
    """An ``int`` parameter that also admits the value ``unlimited`` (parsed as ``None``), e.g. the iterations of
    ``iterate`` when a threshold stops it."""

    def parse(self, raw: Any) -> Any:
        """The value of ``raw``; raises ``ValueError`` if it is not admissible. ``expression``
        parameters must be generating functions written as ``.ppy`` expressions; ``unlimited`` is ``None``."""
        if self.unlimited and isinstance(raw, str) and raw.strip() == UNLIMITED:
            return None
        if self.kind == "shapes" and isinstance(raw, str) and raw.strip() in self.choices:
            return raw.strip()
        value: Any = _parse_expression(raw) if self.kind == "expression" else _PARSERS[self.kind](raw)
        if self.kind == "int" and self.minimum is not None and value < self.minimum:
            raise ValueError(f"{self.label} must be at least {self.minimum}")
        if self.kind == "choice" and self.choices and value not in self.choices:
            raise ValueError(f"{self.label} must be one of {', '.join(self.choices)}")
        return value

    def to_json(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "label": self.label,
            "default": self.default,
            "help": self.help,
            "minimum": self.minimum,
            "choices": list(self.choices),
            "alias_of": self.alias_of,
            "optional": self.optional,
            "unlimited": self.unlimited,
        }


QueryKey = Tuple[str, str]
"""The key of a query directly after a loop in :class:`QueryInfo` (:attr:`LoopOutcome.queries`)."""


def query_key(kind: str, expression: "Expr") -> QueryKey:
    """
    The key of the query ``kind`` (``"?Pr"`` or ``"?Ex"``) of ``expression``: its kind and the structure of the
    expression tree (the ``repr`` that ``attrs`` derives from the fields), so that the strategy and the query
    handler find the same query whatever ``str()`` or a printer writes.
    """
    return kind, repr(expression)


@dataclass
class QueryInfo:
    """What a strategy knows about the queries directly after its loop, keyed by :func:`query_key`."""

    bounds: Dict["QueryKey", Tuple[Any, Any]] = field(default_factory=dict)
    """Bounds that the strategy computed itself, as ``query_key(kind, expression) -> (lower, upper)`` with kind
    ``"?Pr"`` or ``"?Ex"`` and ``None`` for an unknown side. They refer to the incoming distribution of the loop
    and tighten the intervals of exactly these queries (e.g. the upper bounds of an occupation superinvariant)."""
    values: Dict["QueryKey", Any] = field(default_factory=dict)
    """Exact values of the queries on the outgoing distribution itself, if the strategy knows them anyway (e.g.
    from its certificate). They must be exactly what evaluating the query on that distribution gives; the query
    handler then skips that evaluation, which can be expensive for large closed forms."""


@dataclass
class LoopOutcome:
    """Result of running a loop strategy once: the outgoing ``state`` and its ``guarantee``.

    ``guarantee.residual`` (for ``LOWER``) is the mass not accounted for, in the units of the incoming distribution.
    ``guarantee.upper`` is a proven coefficient-wise upper bound on the loop's exact output for the incoming
    distribution (e.g. ``[not guard]·I`` for an occupation superinvariant I, ``upper_bound_by_superinvariant``), or
    ``None``. A strategy sets it only for a power series with non-negative coefficients and finite mass, and only if the
    loop adds no violation mass (``state.error`` is the incoming one). The session carries it through the rest of the
    program as a second track (:mod:`prodigy.analysis.upper_track`) if the incoming distribution is exact; it tightens
    the upper ends of the coefficients and queries that the residual alone gives."""

    state: "ProgramState[Measure]"
    guarantee: Guarantee = Guarantee(Bound.UNKNOWN)
    certificate: Dict[str, Any] = field(default_factory=dict)
    messages: List[str] = field(default_factory=list)
    queries: QueryInfo = field(default_factory=QueryInfo)


@dataclass
class LoopTask:
    """Everything a strategy needs to analyse one occurrence of a loop: the
    :class:`~prodigy.analysis.context.Frame` it runs in and the
    :class:`~prodigy.analysis.context.ProgramState` before the loop. ``prog_info``, ``distribution``,
    ``error_prob``, ``config``, ``analyzer`` and ``session`` read them, so that registered strategies
    keep their interface."""

    instruction: "WhileInstr"
    frame: "Frame"
    state: "ProgramState[Measure]"
    loop: Optional["LoopInfo"]
    decision: "LoopDecision"
    strategy: "LoopStrategy"
    record: Any = None
    """The session's :class:`~prodigy.analysis.session.LoopRecord` for this loop."""

    @property
    def prog_info(self) -> "ProgramInfo":
        return self.frame.program

    @property
    def distribution(self) -> "Measure":
        return self.state.dist

    @property
    def error_prob(self) -> "Measure":
        return self.state.error

    def require_unconditioned(self) -> None:
        """The condition on ``observe`` *before* the loop of the strategies with
        :attr:`LoopStrategy.requires_unconditioned`: the occupation-time step is defined on the violation-free part,
        so the occupation-time rules need the violation mass on entry to be zero."""
        if not self.error_prob.is_literally_zero():
            raise UnsupportedLoopError(
                "Currently occupation-time reasoning does not support conditioning: the strategy "
                f"'{self.strategy.texts.title}' cannot be used after an observe statement.")

    @property
    def config(self) -> "ForwardAnalysisConfig":
        return self.frame.config

    @property
    def analyzer(self) -> "Analyzer":
        """Runs instructions of the loop's program (the body, an invariant program) on a given state, in
        the loop's frame."""
        return self.frame.as_analyzer()

    @property
    def session(self) -> "AnalysisContext":
        return self.frame.context

    def param(self, name: str) -> Any:
        """Value of parameter ``name``: from the decision if present, otherwise from the
        session's decision provider (asks on the terminal in the interactive CLI, uses the
        default or reports a missing decision elsewhere)."""
        spec = self.strategy.param(name)
        raw = self.decision.params.get(name)
        if not _missing(raw):
            try:
                return spec.parse(raw)
            except ValueError as exc:
                where = self.loop.describe() if self.loop is not None else "a loop"
                raise ValueError(f"{where}: parameter {name!r} of strategy {self.strategy.name} "
                                 f"({spec.label}): {exc}") from exc
        # alternative spelling, e.g. invariant-file instead of invariant
        for alias in self.strategy.params:
            if alias.alias_of == name and not _missing(self.decision.params.get(alias.name)):
                return self.session.resolve_alias(self, alias, self.decision.params[alias.name])
        if spec.optional:
            return spec.parse(spec.default) if spec.default is not None else None
        return self.session.ask_param(self, spec)

    def progress(self, done: int, total: Optional[int], message: str = "") -> None:
        self.session.progress(self, done, total, message)

    def note(self, message: str) -> None:
        self.session.note(self, message)

    def iterate(self, iteration: int, terminated: Union[Measure, Callable[[], Measure]], *,
                inside: Optional[Measure] = None,
                residual: Union[None, int, Result, Callable[[Measure], Result]] = None,
                kind: str = Bound.LOWER) -> None:
        """Reports an iterate for the step trace (:mod:`prodigy.analysis.trace`): ``terminated`` (a
        distribution, or a function computing it, called only if the iterate is kept) has left the
        loop after ``iteration`` iterations and is a lower bound on the loop's output of kind
        ``kind``; the mass not accounted for is the mass of ``inside`` (still in the loop) or
        ``residual`` (:class:`~prodigy.analysis.context.LoopIterate`). Costs nothing unless steps are recorded."""
        self.session.loop_iterate(self, LoopIterate(iteration, terminated, inside, residual, kind))

    @property
    def interactive(self) -> bool:
        return self.session.provider.interactive


@dataclass(frozen=True)
class Delivers:
    """A guarantee a strategy can give (one of :class:`Bound`), and the condition under which it gives it (empty:
    always, when the strategy returns a result). The strategy proves the condition itself when it runs; the
    declaration only says what to expect, e.g. for choosing a strategy by its goal
    (:func:`~prodigy.analysis.loops.registry.strategies_for`)."""

    bound: str
    condition: str = ""


@dataclass(frozen=True)
class StrategyTexts:
    """What the front ends show of a strategy: the CLI menu, ``prodigy strategies`` and the GUI."""

    title: str
    """Short title for menus and forms."""

    description: str
    """A few sentences for help texts and the GUI."""

    summary: str = ""
    """One plain sentence: what you get, what you must provide, roughly what it costs. The CLI menu,
    ``prodigy strategies`` and the GUI show the same sentence."""

    outcome: str = ""
    """What the result is, in a few words (e.g. ``lower bound``, ``exact or upper bound``,
    ``exploration``), for a chip next to the strategy."""

    menu_text: str = ""
    """Text of the entry in the interactive CLI menu; empty for ``title: summary``."""


class CandidateKind(Enum):
    """The property a rule checks of a candidate, so that the candidate's type says what a generator produces."""

    SUPERINVARIANT = "superinvariant"
    """An occupation superinvariant: a generating function I with Ψ(I) ⪯ I (in v0.7.0 the strategies accept only
    fixed points I = Ψ(I)), Ψ the occupation-time step."""
    FINITE_SUBINVARIANT = "finite_subinvariant"
    """A finite occupation subinvariant: a generating function ν with finite mass and ν ⪯ Ψ(ν)."""
    SECOND_ORDER_SUPERINVARIANT = "second_order_superinvariant"
    """A second-order superinvariant: a function from measures to measures, written as a loop-free program I with
    second_order_step(I) ≡ I."""


V_co = TypeVar("V_co", bound="Union[GeneratingFunction, Program]", covariant=True)
"""What a candidate is: a generating function, or a loop-free program (a second-order superinvariant)."""


@dataclass(frozen=True)
class Candidate(Generic[V_co]):
    """A candidate for a proof rule, as its generator proposes it: nothing about it is proven."""

    kind: CandidateKind
    value: V_co
    """The candidate, parsed by its generator (with the parameter values it solved for)."""
    text: str
    """The candidate as proposed, for certificates, messages and the language model."""
    generator: str
    """The name of the generator that proposed it (e.g. ``UserInput``)."""
    nonnegative: Optional[bool] = None
    """What the generator found about its coefficients (the templates' positivity rule); the rule decides again."""
    equation: Optional[Verdict[object]] = None
    """The generator's verdict on the fixed-point equation I = Ψ(I) of an occupation superinvariant, if it decided
    it (``UserInput`` and ``RationalFunctionEnumeration`` solve for the parameters of a candidate and keep only
    proven fixed points); the rules take it over. ``None`` if the generator did not decide it."""
    scope_kind: Optional[str] = None
    """The guarantee with which the loop body was analysed while the equation was decided (the strategy that runs
    the generator in a sub-analysis sets it); ``None`` if it was not."""
    certificate: Mapping[str, Any] = field(default_factory=dict)
    """What the generator adds to the certificate (e.g. the parameter values it solved for)."""


class CandidateGenerator(Protocol[V_co]):
    """The role of a candidate generator: built per loop, it proposes candidates for the loop under the strategy's
    stopping policy and proves nothing. It is an iterable over :class:`Candidate` whose ``__iter__`` yields them
    lazily (a generator may ask a model or run a solver per candidate); iterating it again proposes again, it is
    never silently empty on a second pass."""

    def __iter__(self) -> Iterator[Candidate[V_co]]:
        ...  # pragma: no cover


V = TypeVar("V", bound="Union[GeneratingFunction, Program]")
"""What the candidates of a strategy are (see :class:`Candidate`)."""
S = TypeVar("S")
"""The stopping policy of a strategy."""
A = TypeVar("A")
"""What the rule gives the presentation."""


def one(_: "LoopTask") -> None:
    """The stopping policy of a generator with one candidate: the rule runs on it."""
    return None


def only(candidates: Iterable[Candidate[V]]) -> Candidate[V]:
    """The one candidate of a generator that proposes exactly one (``UserInput``)."""
    return next(iter(candidates))


@dataclass(frozen=True)
class MenuEntry:
    """An entry of the interactive CLI menu: the parameters it fixes and its text (empty for the strategy's
    :attr:`LoopStrategy.menu_line`); the menu numbers its entries
    (:func:`~prodigy.analysis.loops.registry.menu_entries`)."""

    params: Tuple[Tuple[str, str], ...] = ()
    text: str = ""


# A record of the registry entry: its behaviour (generator, rule, stopping policy, presentation), its parameters and
# guarantees, and its texts (grouped in StrategyTexts), one field per property; the second P5b design note (#512)
# keeps this exception.
@dataclass(frozen=True)
class LoopStrategy(Generic[V, S, A]):  # pylint: disable=too-many-instance-attributes
    """A way of analysing a while loop: a candidate generator, the proof rule it applies, a stopping policy and a
    presentation, together with its name, group, parameters and texts (``docs/source/loop-rules.md`` §1, §5).

    ``rule(task, candidates, stop, shown)`` applies the proof rule to the candidates of ``generator`` (none without
    one) under the stopping policy ``stop(task)``, which the generator gets as well; ``shown`` is what ``during``
    makes for it (``None`` without it). ``outcome`` turns what the rule gives into the loop's outcome (certificate,
    messages); without it the rule returns the :class:`LoopOutcome` itself. Only the rule decides the guarantee; the
    presentation only shows it."""

    name: str
    """Stable identifier used in JSON decisions and on the command line."""

    texts: StrategyTexts

    soundness: str
    """Nominal guarantee (see :class:`Bound`); the actual outcome may be weaker, e.g. when
    a side condition cannot be checked."""

    rule: Callable[["LoopTask", Iterable[Candidate[V]], S, Any], A]

    outcome: Optional[Callable[["LoopTask", A], LoopOutcome]] = None

    generator: Optional[Callable[["LoopTask", S], CandidateGenerator[V]]] = None
    """The candidate generator, built per loop from the task and the stopping policy (a class such as
    ``UserInput``)."""

    stop: Callable[["LoopTask"], S] = one  # type: ignore[assignment]  # the default policy of one candidate

    during: Optional[Callable[["LoopTask", S], Any]] = None
    """What is shown while the rule runs (e.g. the hooks of an iteration), made for the stopping policy."""

    params: Tuple[ParamSpec, ...] = ()

    group: Optional[str] = "other"
    """The result that is guaranteed if the strategy succeeds, one of the keys of
    :data:`~prodigy.analysis.loops.registry.STRATEGY_GROUPS` (``upper_bound``, ``lower_bound``, ``two_sided_bound``,
    ``exact``, ``other``), ``None`` for ``auto``, ``exploration`` for the exploration mode, which is no strategy and
    is listed apart. Menus and forms list the strategies by group."""

    menu: Tuple[MenuEntry, ...] = ()
    """The entries of the interactive CLI menu; empty for one entry with :attr:`menu_line`."""

    requires_unconditioned: bool = False
    """True if the strategy cannot handle observe statements before or inside the loop."""

    delivers: Tuple[Delivers, ...] = ()
    """The guarantees the strategy can give, each with its condition; empty for the unconditional
    :attr:`soundness` alone (see :attr:`guarantees`). Not part of :meth:`to_json` yet."""

    def run(self, task: "LoopTask") -> LoopOutcome:
        """The strategy: the rule on the generator's candidates, presented. A strategy with
        ``requires_unconditioned`` refuses a violation mass on entry first, before it asks for its parameters."""
        if self.requires_unconditioned:
            task.require_unconditioned()
        stop = self.stop(task)
        shown = self.during(task, stop) if self.during is not None else None
        candidates: Iterable[Candidate[V]] = self.generator(task, stop) if self.generator is not None else ()
        result = self.rule(task, candidates, stop, shown)
        if self.outcome is None:
            assert isinstance(result, LoopOutcome)
            return result
        return self.outcome(task, result)

    @property
    def guarantees(self) -> Tuple[Delivers, ...]:
        """:attr:`delivers`, or the unconditional :attr:`soundness` if the strategy declares nothing."""
        return self.delivers or (Delivers(self.soundness),)

    @property
    def is_exploration(self) -> bool:
        """Whether this is an exploration mode, listed apart from the strategies."""
        return self.group == EXPLORATION

    def param(self, name: str) -> ParamSpec:
        for spec in self.params:
            if spec.name == name:
                return spec
        raise KeyError(f"Strategy {self.name} has no parameter {name}")

    @property
    def menu_line(self) -> str:
        """The entry of the interactive CLI menu."""
        texts = self.texts
        if texts.menu_text:
            return texts.menu_text
        return f"{texts.title}: {texts.summary}" if texts.summary else texts.title

    def to_json(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "title": self.texts.title,
            "group": self.group,
            "summary": self.texts.summary,
            "outcome": self.texts.outcome,
            "menu_text": self.menu_line,
            "soundness": self.soundness,
            "description": self.texts.description,
            "requires_unconditioned": self.requires_unconditioned,
            "params": [p.to_json() for p in self.params if p.kind != "file"],
        }


EXPLORATION = "exploration"
"""The :attr:`LoopStrategy.group` of an exploration mode (``explore-occupation-times``): it runs like a strategy and
gives a lower bound, but it is there to help guess an invariant, so the front ends list it apart."""


_PARAM_SEPARATOR = re.compile(r",(?=\s*[A-Za-z][\w-]*\s*=(?!=))")
"""A comma between two parameters of :meth:`LoopDecision.parse_spec`: one followed by a name and ``=`` (not
``==``)."""


@dataclass
class LoopDecision:
    """Which strategy to use for a loop, and its parameters (raw, not yet parsed)."""

    strategy: str
    params: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def parse_spec(spec: str) -> "LoopDecision":
        """Parses the command-line form ``STRATEGY[:name=value,name=value]``.

        Example: ``iterate:iterations=100`` or ``check-program-equivalence:invariant-file=inv.ppy``. A comma
        separates two parameters only where a name and ``=`` follow it, so a value may contain commas
        (``linear-program-search:lower=0,7/8;1,2;24,48,size=300``).
        """
        name, _, rest = spec.partition(":")
        params: Dict[str, Any] = {}
        if rest.strip():
            for item in _PARAM_SEPARATOR.split(rest):
                key, sep, value = item.partition("=")
                if not sep:
                    raise ValueError(f"Expected name=value in {item!r} (decision {spec!r})")
                params[key.strip()] = value.strip()
        return LoopDecision(name.strip(), params)

    @staticmethod
    def from_json(data: Union[str, Mapping[str, Any], "LoopDecision"]) -> "LoopDecision":
        if isinstance(data, LoopDecision):
            return data
        if isinstance(data, str):
            return LoopDecision.parse_spec(data)
        if "strategy" not in data:
            raise ValueError(f"A loop decision needs a 'strategy': {data!r}")
        params = dict(data.get("params") or {})
        return LoopDecision(str(data["strategy"]), params)

    def to_json(self) -> Dict[str, Any]:
        return {"strategy": self.strategy, "params": dict(self.params)}

    def spec(self) -> str:
        """The command-line form of :meth:`parse_spec`, e.g. ``iterate:iterations=100``."""
        params = ",".join(f"{key}={value}" for key, value in self.params.items())
        return f"{self.strategy}:{params}" if params else self.strategy

class DecisionRequired(Exception):
    """A non-interactive analysis reached a choice that was not decided up front."""

    def __init__(self, message: str, *, loop: Optional[LoopInfo] = None,
                 strategy: Optional[str] = None, param: Optional[str] = None):
        super().__init__(message)
        self.loop = loop
        self.strategy = strategy
        self.param = param

    def to_json(self) -> Dict[str, Any]:
        return {
            "message": str(self),
            "loop": self.loop.to_json() if self.loop else None,
            "strategy": self.strategy,
            "param": self.param,
        }


@dataclass
class IsolatedLoop:
    """A loop of a program as a program of its own (:func:`isolate_loop`)."""

    program: str
    """The program text (``.ppy``)."""
    loop: int
    """The id of the loop in :attr:`program`."""
    declarations: str
    """The declarations alone (a loop-free program to start from)."""
    whole: bool
    """Whether :attr:`program` is the original source (the loop is all the program does)."""


def _loop_id(program: Program, instruction: WhileInstr) -> int:
    """The id of the loop ``instruction`` of ``program`` (:func:`~prodigy.language.outline.outline`), 0 if it is
    none."""
    found = outline(program)
    return next((info.id for info, instr in zip(found.loops, found.loop_instructions, strict=True)
                 if instr is instruction), 0)


def isolate_loop(program: Program, instruction: WhileInstr,
                 source: Optional[str] = None) -> Optional[IsolatedLoop]:
    """The loop ``instruction`` of ``program`` as a program to compare with a loop-free program (#154,
    #399): the program itself (``source``) if the loop is all it does apart from queries, else its
    declarations and the loop. The code before the loop is left out on purpose: a comparison holds for
    every input, so it covers whatever that code produces. ``None`` if the program cannot be printed in
    ``.ppy``."""
    # pylint: disable=import-outside-toplevel
    from prodigy.language.ppy_printer import PpyPrintError, program_to_ppy

    def text(instructions: List[Instr]) -> str:
        part = attr.evolve(program, instructions=instructions)
        return program_to_ppy(part)

    rest = [instr for instr in program.instructions
            if instr is not instruction and not is_query(instr)]
    try:
        declarations = text([])
        if not rest and source is not None and any(instr is instruction for instr in program.instructions):
            return IsolatedLoop(source, _loop_id(program, instruction), declarations, True)
        loop_program = attr.evolve(program, instructions=[instruction])
        return IsolatedLoop(text([instruction]), _loop_id(loop_program, instruction), declarations, False)
    except PpyPrintError:
        return None
