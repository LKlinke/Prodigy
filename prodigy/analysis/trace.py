"""
----------------------------------
Step trace of the forward analysis
----------------------------------

With ``AnalysisSession(record_steps=True)`` (``prodigy analyze --steps``, the timeline of the GUI's
analysis card) the analysis records a *trace*: one step per instruction, with its source position, the distribution
before and after it, the guarantee that holds for it, the time it took and the size of the closed
form. Front ends navigate the trace afterwards (forward, back, jump to a line); the whole trace is
recorded within the time limit of the analysis.

Which instructions are steps
----------------------------
* every top-level instruction of the program, and
* the instructions inside the branches of ``if`` (and ``switch``), of probabilistic choices and of
  query blocks; their distributions are the *sub-distributions* of that branch (restricted to the
  guard, or weighted by the probability of the branch), not normalised.

Instructions inside loop bodies, function bodies and checks of invariants (sub-analyses) are not
steps. A ``while`` loop is one step whose ``loop`` entry tells what its strategy did:

* iterating strategies (``iterate``, ``explore-occupation-times``) record their iterates:
  the part that has left the loop after *i* iterations, which grows towards the output of the
  loop, and the mass still inside the loop, which shrinks; at most ``TraceLimits.iterates`` of
  them, spread evenly over the run, plus the last one;
* every strategy records the checks of its certificate in words (fixed point, non-negativity,
  finite mass, ...) and, if a check failed, why (:mod:`prodigy.analysis.certificate_checks`).

Soundness
---------
Each distribution of the trace carries the guarantee that holds for it at that point, with the
same kinds as the result (``exact``, ``lower`` with residual mass, ``upper``, ``unknown``; see
:mod:`prodigy.analysis.result`): the kind of the session at that moment, combined with the kind of
the loop iterate for iterates. A step whose instruction failed has no distribution after it. An
iterate of an unrolling is a lower bound for the output of the loop; its residual is the mass still
inside the loop plus the residual of earlier loops. Watches (queries evaluated after every
top-level step, see :func:`parse_watch`) get intervals exactly like queries at that place.

The ``dist`` variables of nested inference are not part of the distributions of the trace; a
snapshot lists their values under ``dists`` (variable, probability, ``infer``, closed form).

Per distribution the trace stores the closed form (cut after ``TraceLimits.closed_form_chars``
characters, not counting spaces; ``form`` says whether it is the canonical form of the printed results or, once the time
budget is used up or the engine runs out of time, the form as computed), its mass, the first
``TraceLimits.coefficients`` coefficients of the marginals of up to ``TraceLimits.max_variables``
variables and the size of the closed form (its length in characters, the same measure for all
engines). Marginals are skipped for larger closed forms and
once computing them took ``TraceLimits.snapshot_budget`` seconds in total; the canonical forms have
a budget of the same size of their own.

A marginal that was not recorded is *unknown*, not zero. Every snapshot says so explicitly:
``marginals_not_recorded`` maps each variable of the distribution without a marginal table to the
reason (closed form too large, time budget used up, more than ``TraceLimits.max_variables``
variables, recording turned off), and ``marginals_omitted`` gives the reason when the snapshot has
no marginals at all. A table that could not be computed has an ``error`` and no rows. Front ends
must not draw any of them as probability 0.

The JSON form is the ``steps`` list and the ``trace`` object of the result
(:meth:`Tracer.steps_json`, :meth:`Tracer.to_json`).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from prodigy.language import (AbortInstr, AsgnInstr, ChoiceInstr, Expr, ExprClass, IfInstr, Instr, LoopInstr,
                              NatLitExpr, ObserveInstr, QueryInstr, SkipInstr, VarExpr, WhileInstr)
from prodigy.language.normal_form import is_zero
from prodigy.language.positions import span_of
from prodigy.distribution.printing import COMPUTED_FORM, Printed, print_distribution
from prodigy.distribution.result import Result

from prodigy.analysis.certificate_checks import certificate_checks
from prodigy.analysis.context import LoopIterate, ProgramState
from prodigy.analysis.loops.api import Bound, Guarantee

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.analysis.loops.api import LoopOutcome, LoopTask
    from prodigy.analysis.context import AnalysisContext
    from prodigy.analysis.values import QueryResult
    from prodigy.distribution.measure import Measure


MARGINALS_TOO_LARGE = "closed form too large"
MARGINALS_OUT_OF_TIME = "time budget used up"
MARGINALS_TURNED_OFF = "recording of marginals is turned off"


@dataclass
class TraceLimits:
    """How much of each distribution the trace keeps (see the module documentation)."""

    coefficients: int = 10
    """Coefficients per marginal (0: no marginals)."""
    max_variables: int = 6
    """Marginals of at most this many variables (in alphabetical order)."""
    closed_form_chars: int = 4000
    """Longer closed forms are cut, and their marginals skipped. Spaces do not count (:func:`visible_length`): the
    spacing of the ``.ppy`` printer is layout, and it lengthens a product of many factors (``a * b ** 2``) far more
    than a sum. The ``.ppy`` form writes ``**`` for the engines' ``^``, hence more than the 3000 characters of engine
    text that the limit was chosen for."""
    iterates: int = 40
    """Iterates kept per loop (spread evenly over the iterations; the last one is always kept)."""
    snapshot_budget: float = 20.0
    """Seconds that computing marginals may take in total, and, counted apart, printing the closed forms in their
    canonical form; afterwards only closed forms (as computed) are kept."""

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------------------
# Watches: queries evaluated after every top-level step
# ---------------------------------------------------------------------------------------

@dataclass
class Watch:
    """A query such as ``Pr[x == 3]`` or ``Ex[x]`` that the trace evaluates after every top-level
    step, as if it stood right after that instruction."""

    text: str
    kind: str
    """``probability`` or ``expectation``."""
    expr: Expr

    def to_json(self) -> Dict[str, Any]:
        return {"text": self.text, "kind": self.kind}


_WATCH_PREFIXES = (("query ", ""), ("?", ""))
_WATCH_KINDS = {"Pr": "probability", "Ex": "expectation", "E": "expectation"}


class InvalidWatchError(ValueError):
    """A watch that is not a query of the program (:func:`parse_watch`); the CLI and the GUI show its message."""


def parse_watch(text: str, names: Optional[Sequence[str]] = None) -> Watch:
    """Parses a watch ``Pr[cond]``, ``Ex[expr]`` or ``E[expr]`` (``query Pr[…]`` and ``?Pr[…]`` are
    accepted too) with the ``.ppy`` expression parser; untrusted text never reaches SymPy.
    With ``names``, the expression may only use these names. Raises :class:`InvalidWatchError`. The one place
    of the watch rules: :class:`~prodigy.analysis.session.AnalysisSession` applies it to its watches."""
    # pylint: disable=import-outside-toplevel
    from prodigy.language.ast.walk import name_uses
    from prodigy.language.ppy_parser import parse_ppy_expr
    original = text
    text = text.strip().rstrip(";").strip()
    for prefix, replacement in _WATCH_PREFIXES:
        if text.startswith(prefix):
            text = replacement + text[len(prefix):].lstrip()
    head, bracket, rest = text.partition("[")
    if not bracket or not rest.endswith("]") or head.strip() not in _WATCH_KINDS:
        raise InvalidWatchError(f"{original.strip()!r} is not a query: write Pr[condition] or Ex[expression].")
    inner = rest[:-1].strip()
    if not inner:
        raise InvalidWatchError(f"{original.strip()!r} has no expression.")
    try:
        expr = parse_ppy_expr(inner)
    except Exception as exc:  # pylint: disable=broad-except  # lark and syntax errors
        message = str(exc).split("\n", maxsplit=1)[0]
        raise InvalidWatchError(f"{original.strip()!r}: not an expression ({message})") from None
    if names is not None:
        allowed = set(names)
        for use in name_uses(expr):
            if isinstance(use, VarExpr) and use.var not in allowed:
                raise InvalidWatchError(f"{original.strip()!r}: '{use.var}' is not a variable of the program.")
    return Watch(original.strip(), _WATCH_KINDS[head.strip()], expr)


# ---------------------------------------------------------------------------------------
# The tracer
# ---------------------------------------------------------------------------------------

_KINDS = (
    (WhileInstr, "while"), (IfInstr, "if"), (ChoiceInstr, "choice"), (AsgnInstr, "assign"),
    (ObserveInstr, "observe"), (LoopInstr, "loop"), (QueryInstr, "query_block"), (SkipInstr, "skip"),
    (AbortInstr, "abort"),
)
_CONTAINERS = (IfInstr, ChoiceInstr, QueryInstr)


def _kind(instr: Instr) -> str:
    for cls, name in _KINDS:
        if isinstance(instr, cls):
            return name
    return "query"


def _branch(parent: Instr, instr: Instr) -> Optional[str]:
    def within(block: Optional[List[Instr]]) -> bool:
        return any(item is instr for item in block or [])
    if isinstance(parent, IfInstr):
        return "then" if within(parent.true) else "else" if within(parent.false) else None
    if isinstance(parent, ChoiceInstr):
        return "left" if within(parent.lhs) else "right" if within(parent.rhs) else None
    if isinstance(parent, QueryInstr):
        return "block"
    return None


@dataclass
class _Open:
    """A step whose instruction is running."""
    step: Dict[str, Any]
    instr: Instr
    started: float
    overhead_before: float


# A record: the trace state of one loop run.
@dataclass
class _LoopFrame:
    """The trace of one run of a loop strategy (the ``loop`` entry of its step)."""
    task: Any
    entry: Dict[str, Any]
    before: Guarantee
    """The guarantee of the scope before the loop."""
    stride: int = 1
    iterates: List[Dict[str, Any]] = field(default_factory=list)
    last_offer: Optional[LoopIterate] = None
    """The last iterate offered."""
    last_recorded: int = -1


def _first_line(text: str) -> str:
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    if not lines:
        return ""
    if lines[0].endswith("{"):  # a compound statement: its head, e.g. "while (x == 1)"
        return lines[0][:-1].rstrip()
    return lines[0] + (" …" if len(lines) > 1 else "")


# The trace state of a run: steps, open frames, limits and timings.
# pylint: disable-next=too-many-instance-attributes
class Tracer:
    """Records the trace of one analysis (see the module documentation)."""

    def __init__(self, session: "AnalysisContext", limits: Optional[TraceLimits] = None,
                 watches: Sequence[Watch] = (), on_step: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.session = session
        self.limits = limits or TraceLimits()
        self.watches = list(watches)
        self.on_step = on_step
        self.steps: List[Dict[str, Any]] = []
        self._open: List[_Open] = []
        self._loop_depth = 0
        self._frames: List[_LoopFrame] = []
        self.snapshot_time = 0.0
        """Seconds spent on snapshots (not counted as time of the steps)."""
        self.printing_time = 0.0
        """Seconds of :attr:`snapshot_time` spent on printing closed forms (with their canonical forms)."""
        self.marginals_skipped = False
        self._last: Optional[tuple] = None
        """(distribution, error_prob, guarantee, snapshot) of the last snapshot after a step."""

    # -- snapshots -------------------------------------------------------------------

    def snapshot(self, dist: "Measure", error_prob: Optional["Measure"],
                 guarantee: Guarantee) -> Dict[str, Any]:
        """The bounded summary of a distribution that the trace stores (with its guarantee)."""
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis.nested_inference import for_trace
        from prodigy.analysis.values import ExactFloat
        start, printed_before = time.perf_counter(), self.printing_time
        dist, dist_values = for_trace(dist, self.session.program, self.session.dist_registry, self.print_closed_form)
        try:
            printed = self.print_closed_form(dist)
            closed = printed.text or "?"
        except Exception:  # pylint: disable=broad-except
            printed, closed = None, "?"
        chars = self.limits.closed_form_chars
        shown = cut_visible(closed, chars)
        # in this order: the engine's results (e.g. GiNaC's term order) may depend on the order of the computations
        mass = ExactFloat.of(_safe(dist.mass))
        error_mass = ExactFloat.of(_safe(error_prob.mass)) if error_prob is not None else ExactFloat()
        snap: Dict[str, Any] = {
            "closed_form": shown,
            "truncated": len(shown) < len(closed),
            "size": len(closed),
            "form": printed.form if printed is not None else COMPUTED_FORM,
            "latex": None,
            **mass.json("mass"),
            **error_mass.json("error_probability"),
            "bound": guarantee.kind,
            **ExactFloat.of(guarantee.lower_residual).json("residual_mass"),
            "marginals": {},
        }
        if dist_values:
            snap["dists"] = dist_values
        small = len(shown) == len(closed)
        if small:  # the formula box bounds the size of what is shown (#322)
            snap["latex"] = printed.latex if printed is not None else None
        self._add_marginals(snap, dist, guarantee, small, self.printing_time - printed_before)
        self.snapshot_time += time.perf_counter() - start
        return snap

    def print_closed_form(self, dist: "Measure") -> Printed:
        """The closed form of ``dist`` as the trace shows it: the canonical form of the printed results while the
        printing has time left of its budget (``TraceLimits.snapshot_budget``, counted apart from the marginals so
        that the canonical forms take no time from them), else the form as computed. A canonical form beyond the
        character limit gives way to a shorter form as computed (an expanded product is much longer than the
        product), so that the size limit does not drop the marginals of a distribution whose computed form fits."""
        start = time.perf_counter()
        try:
            printed = print_distribution(dist, seconds=self.limits.snapshot_budget - self.printing_time)
            if printed.canonical and visible_length(printed.text or "") > self.limits.closed_form_chars:
                computed = print_distribution(dist, seconds=0)
                if visible_length(computed.text or "") < visible_length(printed.text or ""):
                    printed = computed
            return printed
        finally:
            self.printing_time += time.perf_counter() - start

    def _add_marginals(self, snap: Dict[str, Any], dist: "Measure", guarantee: Guarantee, small: bool,
                       printing: float) -> None:
        """The marginal tables of a snapshot, or why it has none (:meth:`_marginals_omitted`; ``printing``: the
        seconds of this snapshot's printing, not yet in :attr:`snapshot_time`)."""
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis.values import TableSize, as_value, univariate_table
        limits = self.limits
        variables = sorted(map(str, _safe(lambda: dist.variables) or ()))
        omitted = self._marginals_omitted(small, printing)
        if omitted is not None:
            snap["marginals_omitted"] = omitted
            snap["marginals_not_recorded"] = {variable: omitted for variable in variables}
            self.marginals_skipped = self.marginals_skipped or omitted != MARGINALS_TURNED_OFF
            return
        residual = as_value(guarantee.residual) if guarantee.kind == Bound.LOWER else 0
        table_guarantee = Guarantee(guarantee.kind, residual)
        for variable in variables[:limits.max_variables]:
            try:
                snap["marginals"][variable] = univariate_table(
                    dist, variable, TableSize(limits.coefficients, finite_terms=200), guarantee=table_guarantee)
            except Exception as exc:  # pylint: disable=broad-except
                snap["marginals"][variable] = {"variable": variable, "error": str(exc), "rows": []}
        beyond = (f"beyond the limit of {limits.max_variables} variable{'' if limits.max_variables == 1 else 's'} "
                  "per distribution (alphabetical order)")
        snap["marginals_not_recorded"] = {variable: beyond for variable in variables[limits.max_variables:]}

    def _marginals_omitted(self, small: bool, printing: float) -> Optional[str]:
        """Why a snapshot gets no marginals at all, or ``None`` if it gets them. The time of printing closed forms
        has a budget of its own (:meth:`print_closed_form`) and does not count here."""
        if self.limits.coefficients <= 0:
            return MARGINALS_TURNED_OFF
        if not small:
            return MARGINALS_TOO_LARGE
        if self.snapshot_time - (self.printing_time - printing) >= self.limits.snapshot_budget:
            return MARGINALS_OUT_OF_TIME
        return None

    def _reuse(self, state: ProgramState, guarantee: Guarantee) -> Dict[str, Any]:
        """The snapshot after the previous step if it shows the same distribution, else a new one."""
        last = self._last
        if last is not None and last[0] is state.dist and last[1] is state.error and last[2].kind == guarantee.kind \
                and str(last[2].residual) == str(guarantee.residual):
            return last[3]
        return self.snapshot(state.dist, state.error, guarantee)

    def _guarantee(self) -> Guarantee:
        return Guarantee(self.session.bound_kind, self.session.residual)

    # -- steps -----------------------------------------------------------------------

    def wants(self, instr: Any) -> bool:  # pylint: disable=unused-argument
        """Whether ``instr``, about to run, is a step (see the module documentation)."""
        if self.session.silent or self._loop_depth > 0:
            return False
        if not self._open:
            return True
        return isinstance(self._open[-1].instr, _CONTAINERS)

    def begin(self, instr: Any, dist: "Measure", error_prob: "Measure") -> _Open:
        """Opens a step for ``instr``, which is one (:meth:`wants`)."""
        parent = self._open[-1] if self._open else None
        span = span_of(instr)
        text = self.session.spell(instr)
        guarantee = self._guarantee()
        step: Dict[str, Any] = {
            "index": len(self.steps),
            "parent": parent.step["index"] if parent else None,
            "depth": len(self._open),
            "branch": _branch(parent.instr, instr) if parent else None,
            "kind": _kind(instr),
            "instruction": text,
            "summary": _first_line(text),
            "line": span.line if span else None,
            "column": span.column if span else None,
            "end_line": span.end_line if span else None,
            "end_column": span.end_column if span else None,
            "generated": span is None,
            "before": self._reuse(ProgramState(dist, error_prob), guarantee),
            "after": None,
            "time": 0.0,
            "self_time": 0.0,
            "watches": [],
            "loop": None,
            "error": None,
        }
        self.steps.append(step)
        token = _Open(step, instr, time.perf_counter(), self.snapshot_time)
        self._open.append(token)
        return token

    def _close(self, token: _Open) -> None:
        if self._open and self._open[-1] is token:
            self._open.pop()
        elif token in self._open:
            self._open.remove(token)
        step = token.step
        elapsed = time.perf_counter() - token.started - (self.snapshot_time - token.overhead_before)
        step["time"] = round(max(0.0, elapsed), 6)
        children = sum(s["time"] for s in self.steps if s["parent"] == step["index"])
        step["self_time"] = round(max(0.0, step["time"] - children), 6)

    def finish(self, token: _Open, dist: "Measure", error_prob: "Measure") -> None:
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis.values import exact_and_float
        self._close(token)
        step = token.step
        guarantee = self._guarantee()
        kind, residual = guarantee.kind, guarantee.residual
        after = self.snapshot(dist, error_prob, guarantee)
        self._last = (dist, error_prob, guarantee, after)
        step["after"] = after
        step["distribution"] = after["closed_form"]
        step["mass"], step["mass_float"] = after["mass"], after["mass_float"]
        step["error_probability"] = after["error_probability"] or "0"
        step["bound"] = kind
        step["residual_mass"], step["residual_mass_float"] = (exact_and_float(residual) if kind == Bound.LOWER
                                                              else (None, None))
        step["size_before"], step["size_after"] = step["before"]["size"], after["size"]
        if step["depth"] == 0 and self.watches:
            # The final conditioning step already rescaled both the distribution and residual mass.
            # Keep the observation error for the snapshot, not for a second conditioning of the watches.
            watch_state = ProgramState(dist, error_prob.zero() if step["kind"] == "normalize" else error_prob)
            step["watches"] = [self._evaluate(watch, watch_state, guarantee) for watch in self.watches]
        if self.on_step is not None:
            self.on_step(step)

    def fail(self, token: _Open, exc: BaseException) -> None:
        self._close(token)
        step = token.step
        step["error"] = str(exc) or type(exc).__name__
        step["bound"] = Bound.UNKNOWN
        step["distribution"] = None
        step["size_before"], step["size_after"] = step["before"]["size"], None
        if self.on_step is not None:
            self.on_step(step)

    def pseudo_step(self, kind: str, text: str, before: ProgramState, after: ProgramState,
                    started: float, guarantee_before: Guarantee) -> None:
        """A step without an instruction of its own (e.g. conditioning on the observations at the end)."""
        if self.session.silent:
            return
        token = _Open({
            "index": len(self.steps), "parent": None, "depth": 0, "branch": None, "kind": kind,
            "instruction": text, "summary": text, "line": None, "column": None, "end_line": None,
            "end_column": None, "generated": True,
            "before": self.snapshot(before.dist, before.error, guarantee_before),
            "after": None, "time": 0.0, "self_time": 0.0, "watches": [], "loop": None, "error": None,
        }, SkipInstr(), started, self.snapshot_time)
        self.steps.append(token.step)
        self._open.append(token)
        self.finish(token, after.dist, after.error)

    # -- watches ---------------------------------------------------------------------

    def _evaluate(self, watch: Watch, state: ProgramState, guarantee: Guarantee) -> Dict[str, Any]:
        entry: Dict[str, Any] = {"text": watch.text, "kind": watch.kind}
        start = time.perf_counter()
        try:
            data = self._watch_query(watch, state, guarantee).to_json()
            entry.update({key: data[key] for key in ("value", "value_float", "lower", "lower_float", "upper",
                                                     "upper_float", "bound", "note")})
        except Exception as exc:  # pylint: disable=broad-except
            entry.update({"value": None, "value_float": None, "lower": None, "lower_float": None,
                          "upper": None, "upper_float": None, "bound": Bound.UNKNOWN,
                          "note": f"Not available: {exc}"})
        self.snapshot_time += time.perf_counter() - start
        return entry

    def _watch_query(self, watch: Watch, state: ProgramState, guarantee: Guarantee) -> "QueryResult":
        """A watch as a query at this place: its value and interval."""
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis.values import ExactFloat, Interval, QueryResult, is_monotone_nonnegative, make_interval
        value, guarantee = self._watch_value(watch, state, guarantee)
        probability = watch.kind == "probability"
        lower, upper, bound, note = make_interval(
            value, guarantee, monotone=probability or is_monotone_nonnegative(watch.expr, self.session.program),
            probability=probability)
        return QueryResult(watch.kind, watch.text, value=ExactFloat.of(value),
                           interval=Interval(ExactFloat.of(lower), ExactFloat.of(upper), bound=bound, note=note))

    def _watch_value(self, watch: Watch, state: ProgramState, guarantee: Guarantee) -> Tuple[Any, Guarantee]:
        """The value of a watch in ``state`` and its guarantee: as a query at this place, conditioned on the
        observations so far if the analysis normalises (see result.py)."""
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis.values import as_value, difference, quotient
        dist, error_prob = state
        if watch.kind == "probability":
            value: Result = dist.restrict(watch.expr).mass()
        else:
            value = dist.integral(watch.expr)
        error_mass: Result = error_prob.mass() if error_prob is not None else NatLitExpr(0)
        if self.session.config.normalize and not (isinstance(error_mass, ExprClass) and is_zero(error_mass)):
            valid = difference(NatLitExpr(1), error_mass)
            value = quotient(value, valid)
            if guarantee.kind == Bound.LOWER:
                residual = as_value(guarantee.residual)
                guarantee = Guarantee(guarantee.kind, None if residual is None else quotient(residual, valid))
        return value, guarantee

    # -- loops -----------------------------------------------------------------------

    def loop_started(self, task: "LoopTask") -> Optional[_LoopFrame]:
        """Called by :meth:`AnalysisContext.run_loop`; opens the loop entry of the running ``while`` step."""
        nested = self._loop_depth > 0
        self._loop_depth += 1
        if nested or self.session.silent or not self._open or self._open[-1].instr is not task.instruction:
            return None
        entry: Dict[str, Any] = {
            "id": task.loop.id if task.loop is not None else None,
            "strategy": task.strategy.name,
            "title": task.strategy.texts.title,
            "params": {k: v for k, v in task.decision.params.items() if not str(k).endswith("_file")},
            "kind": None,
            "iterates": [],
            "iterations": 0,
            "stride": 1,
            "checks": [],
            "messages": [],
            "failed": None,
        }
        self._open[-1].step["loop"] = entry
        frame = _LoopFrame(task, entry, self._guarantee())
        self._frames.append(frame)
        return frame

    def loop_iterate(self, task: "LoopTask", iterate: LoopIterate) -> None:
        """An iterate of an unrolling strategy (:class:`~prodigy.analysis.context.LoopIterate`)."""
        frame = next((f for f in self._frames if f.task is task), None)
        if frame is None:
            return
        frame.entry["iterations"] = iterate.iteration
        frame.last_offer = iterate
        if iterate.iteration % frame.stride:
            return
        self._record_iterate(frame, iterate)
        if len(frame.iterates) > self.limits.iterates:
            frame.iterates = frame.iterates[::2]
            frame.stride *= 2
            frame.entry["stride"] = frame.stride

    def _record_iterate(self, frame: _LoopFrame, iterate: LoopIterate) -> None:
        # pylint: disable=import-outside-toplevel
        from prodigy.analysis.values import as_value, exact_and_float, total
        terminated, residual = iterate.terminated, iterate.residual
        dist = terminated() if callable(terminated) else terminated
        start = time.perf_counter()
        remaining: Optional[Result]
        try:
            if iterate.inside is not None:
                remaining = iterate.inside.mass()
            else:
                remaining = as_value(residual(dist) if callable(residual) else residual)
        except Exception:  # pylint: disable=broad-except
            remaining = None
        self.snapshot_time += time.perf_counter() - start
        own_kind = iterate.kind
        if isinstance(remaining, ExprClass) and is_zero(remaining) and iterate.kind == Bound.LOWER:
            own_kind = Bound.EXACT
        if remaining is None:
            own_kind = Bound.UNKNOWN
        combined = Bound.combine(frame.before.kind, own_kind)
        unaccounted: Optional[Result] = None
        if combined == Bound.LOWER and remaining is not None:
            before = as_value(frame.before.residual) if frame.before.kind == Bound.LOWER else None
            unaccounted = total([remaining] if before is None else [before, remaining])
        inside_exact, inside_float = exact_and_float(remaining)
        frame.iterates.append({
            "iteration": iterate.iteration,
            "inside_mass": inside_exact,
            "inside_mass_float": inside_float,
            "distribution": self.snapshot(dist, None, Guarantee(combined, unaccounted)),
        })
        frame.last_recorded = iterate.iteration

    def loop_finished(self, task: "LoopTask", frame: Optional[_LoopFrame],  # pylint: disable=unused-argument
                      outcome: Optional["LoopOutcome"], exc: Optional[BaseException] = None) -> None:
        self._loop_depth = max(0, self._loop_depth - 1)
        if frame is None:
            return
        if frame in self._frames:
            self._frames.remove(frame)
        if frame.last_offer is not None and frame.last_offer.iteration != frame.last_recorded:
            self._record_iterate(frame, frame.last_offer)
        entry = frame.entry
        entry["iterates"] = frame.iterates
        if outcome is not None:
            entry["kind"] = outcome.guarantee.kind
            entry["messages"] = list(outcome.messages)
            entry["checks"] = certificate_checks(outcome.certificate)
            # a language-model strategy: the attempts that were rejected before
            history = (outcome.certificate.get("ai") or {}).get("history") or []
            if history:
                entry["checks"] = certificate_checks({"type": "ai_attempts", "attempts": history}) + entry["checks"]
        else:
            message = str(exc) if exc is not None else "failed"
            entry["kind"] = Bound.UNKNOWN
            entry["failed"] = message or type(exc).__name__
            entry["checks"] = certificate_checks(getattr(exc, "details", None) or {}, failed=entry["failed"])

    # -- the result ------------------------------------------------------------------

    def steps_json(self) -> List[Dict[str, Any]]:
        return self.steps

    def hints(self) -> List[Dict[str, Any]]:
        """Where the expression grows most and where most of the time goes."""
        hints: List[Dict[str, Any]] = []
        done = [s for s in self.steps if s.get("size_after") is not None]

        def where(step: Dict[str, Any]) -> str:
            return f"line {step['line']} ({step['summary'].rstrip(';')})" if step["line"] else step["summary"]

        if done:
            growth = max(done, key=lambda s: s["size_after"] - s["size_before"])
            delta = growth["size_after"] - growth["size_before"]
            if delta > 0:
                factor = growth["size_after"] / max(1, growth["size_before"])
                hints.append({"kind": "growth", "step": growth["index"], "line": growth["line"],
                              "text": f"The closed form grows most at {where(growth)}: from "
                                      f"{growth['size_before']} to {growth['size_after']} characters "
                                      f"(×{factor:.1f})."})
        timed = [s for s in self.steps if s["self_time"] > 0]
        total = sum(s["time"] for s in self.steps if s["depth"] == 0)
        if timed and total > 0:
            slow = max(timed, key=lambda s: s["self_time"])
            share = 100 * slow["self_time"] / total
            hints.append({"kind": "time", "step": slow["index"], "line": slow["line"],
                          "text": f"Most of the time goes to {where(slow)}: {slow['self_time']:.3g} s of "
                                  f"{total:.3g} s ({share:.0f} %)."})
        if self.marginals_skipped:
            hints.append({"kind": "limits", "step": None, "line": None,
                          "text": "Some steps show no marginals: their closed form is too large or the time "
                                  "budget for the trace was used up."})
        return hints

    def to_json(self) -> Dict[str, Any]:
        return {
            "limits": self.limits.to_json(),
            "watches": [watch.to_json() for watch in self.watches],
            "hints": self.hints(),
            "snapshot_time": round(self.snapshot_time, 6),
        }


_GUARANTEE_TEXT = {Bound.EXACT: "exact", Bound.LOWER: "lower bound", Bound.UPPER: "upper bound",
                   Bound.UNKNOWN: "no guarantee"}


def describe_step(step: Mapping[str, Any]) -> str:
    """One step of the trace as text for the terminal (``--intermediate-results``, ``analyze --steps``)."""
    where = f"line {step['line']}" if step.get("line") else "(generated)" if step.get("kind") != "normalize" else "end"
    indent = "  " * int(step.get("depth") or 0)
    branch = f"[{step['branch']}] " if step.get("branch") and step["branch"] != "block" else ""
    head = f"{indent}{where}: {branch}{step.get('summary') or step.get('instruction')}"
    if step.get("error"):
        return f"{head}\n{indent}    failed: {step['error']}"
    after = step.get("after") or {}
    guarantee = _GUARANTEE_TEXT.get(step.get("bound", Bound.UNKNOWN), "no guarantee")
    if step.get("bound") == Bound.LOWER and step.get("residual_mass") is not None:
        guarantee += f", residual mass {step['residual_mass']}"
    closed = after.get("closed_form", step.get("distribution", ""))
    if after.get("truncated"):
        closed += " …"
    if after.get("form") == COMPUTED_FORM:
        closed += f" ({COMPUTED_FORM})"
    lines = [head, f"{indent}    → {closed}", f"{indent}    mass {after.get('mass')} · {guarantee} · "
                                               f"{step.get('time', 0):.3g} s"]
    loop = step.get("loop")
    if loop:
        lines.append(f"{indent}    loop {loop.get('id')} ({loop.get('strategy')}): {len(loop.get('iterates') or [])} "
                     f"iterate(s) recorded, {loop.get('iterations')} iteration(s)")
        for check in loop.get("checks") or []:
            lines.append(f"{indent}    {check['status']}: {check['label']}: {check['text']}")
    for watch in step.get("watches") or []:
        value = watch.get("value")
        interval = "" if watch.get("bound") == Bound.EXACT else \
            f" ∈ [{watch.get('lower') or '?'}, {watch.get('upper') or '?'}] ({watch.get('bound')})"
        lines.append(f"{indent}    {watch['text']} = {value}{interval}")
    return "\n".join(lines)


def print_step(step: Mapping[str, Any]) -> None:
    """Prints a finished step (the historic ``--intermediate-results`` output, now with lines)."""
    print(describe_step(step))


def visible_length(text: str) -> int:
    """The length of ``text`` without its spaces: what the character limit of the trace counts."""
    return len(text) - text.count(" ")


def cut_visible(text: str, chars: int) -> str:
    """``text`` cut after its ``chars``-th character that is not a space (all of it if it has no more)."""
    if visible_length(text) <= chars:
        return text
    seen = 0
    for index, character in enumerate(text):
        if character != " ":
            seen += 1
            if seen > chars:
                return text[:index].rstrip()
    return text  # pragma: no cover  # more visible characters than counted


def _safe(function: Callable[[], Any]) -> Any:
    try:
        return function()
    except Exception:  # pylint: disable=broad-except
        return None
