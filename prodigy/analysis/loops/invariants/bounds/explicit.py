# pylint: disable=invalid-name,import-outside-toplevel
# Names follow the mathematics (H, Phi, A, b, ...); scipy and FLINT are imported where they are needed.
r"""
Explicit-state semantics of loop-free statements of the fragment of
:mod:`prodigy.analysis.loops.invariants.bounds.fragment`, on measures given as
dicts ``state tuple -> weight`` (exact :class:`fractions.Fraction` or ``float``), and a sparse Kleene iteration for
loops.  Used to validate the generating-function calculus, to choose template parameters, and as the unrolling
baseline.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Dict, Mapping, Iterable, List, Optional, Sequence, Set, Tuple, Union

from prodigy.analysis.loops.invariants.bounds.fragment import (Stmt, UnsupportedProgram, call_arguments, eval_expr,
                                                   eval_number)
from prodigy.language import AbortInstr, AsgnInstr, ChoiceInstr, Expr, FunctionCallExpr, IfInstr, ObserveInstr, \
    SkipInstr

State = Tuple[int, ...]
Weight = Union[Fraction, float]
Measure = Dict[State, Any]  # weights: Fractions or floats (numpy arrays in parameters.py)


def _weight(p: Union[int, Fraction], like: Weight) -> Weight:
    return p if isinstance(like, Fraction) else float(p)


def _add(out: Measure, state: Mapping[str, int], w: Any, variables: Sequence[str]) -> None:
    key = tuple(state[v] for v in variables)
    out[key] = out.get(key, 0) + w


def _sample(e: FunctionCallExpr, geo_cut: int) -> List[Tuple[int, Fraction]]:
    """The values and probabilities of a sampling call (``geometric`` truncated after ``geo_cut`` values)."""
    name, args = str(e.function), call_arguments(e)
    if name in ("unif", "unif_d"):
        lo, hi = int(eval_number(args[0])), int(eval_number(args[1]))
        return [(v, Fraction(1, hi - lo + 1)) for v in range(lo, hi + 1)]
    if name == "bernoulli":
        q = eval_number(args[0])
        return [(1, q), (0, 1 - q)]
    if name == "binomial":
        n, q = int(eval_number(args[0])), eval_number(args[1])
        return [(v, Fraction(math.comb(n, v)) * q ** v * (1 - q) ** (n - v)) for v in range(n + 1)]
    if name == "geometric":
        q = eval_number(args[0])
        return [(v, q * (1 - q) ** v) for v in range(geo_cut)]
    raise UnsupportedProgram(f"unsupported distribution {name}")


def _assign(instr: AsgnInstr, state: Mapping[str, int], w: Any, geo_cut: int) -> List[Tuple[Dict[str, int], Any]]:
    """The successor states of an assignment with their weights."""
    var, e = str(instr.lhs), instr.rhs
    if isinstance(e, FunctionCallExpr):
        return [({**state, var: v}, w * _weight(pr, w)) for v, pr in _sample(e, geo_cut)]
    val = eval_expr(e, state)
    if isinstance(val, Fraction):
        if val.denominator != 1:
            raise UnsupportedProgram(f"non-integral value in {var} := {e}")
        val = int(val)
    return [({**state, var: max(int(val), 0)}, w)]


# One state, its weight and the output measure, recursively; the cut is keyword-only.
# pylint: disable-next=too-many-arguments
def run_state(stmt: Stmt, state: Mapping[str, int], w: Any, out: Measure, variables: Sequence[str], *,
              geo_cut: int = 400) -> None:
    """Execute ``stmt`` (in the fragment of
    :func:`~prodigy.analysis.loops.invariants.bounds.fragment.check_fragment`) from a single state with weight ``w``
    and add the output sub-measure to ``out``."""
    if isinstance(stmt, Sequence):
        cur: Measure = {tuple(state[v] for v in variables): w}
        for sub in stmt:
            nxt: Measure = {}
            for key, ww in cur.items():
                run_state(sub, dict(zip(variables, key, strict=True)), ww, nxt, variables, geo_cut=geo_cut)
            cur = nxt
        for key, ww in cur.items():
            out[key] = out.get(key, 0) + ww
    elif isinstance(stmt, SkipInstr) or (isinstance(stmt, ObserveInstr) and eval_expr(stmt.cond, state)):
        _add(out, state, w, variables)
    elif isinstance(stmt, ChoiceInstr):
        p = _weight(eval_number(stmt.prob), w)
        run_state(stmt.lhs, state, w * p, out, variables, geo_cut=geo_cut)
        run_state(stmt.rhs, state, w * (1 - p), out, variables, geo_cut=geo_cut)
    elif isinstance(stmt, IfInstr):
        run_state(stmt.true if eval_expr(stmt.cond, state) else stmt.false, state, w, out, variables, geo_cut=geo_cut)
    elif isinstance(stmt, AsgnInstr):
        for successor, weight in _assign(stmt, state, w, geo_cut):
            _add(out, successor, weight, variables)
    elif not isinstance(stmt, (AbortInstr, ObserveInstr)):    # abort diverges, a violated observe removes the run
        raise UnsupportedProgram(f"unsupported statement {stmt}")


def apply(stmt: Stmt, measure: Measure, variables: Sequence[str], geo_cut: int = 400) -> Measure:
    """Forward semantics of a loop-free statement on an explicit measure."""
    out: Measure = {}
    for key, w in measure.items():
        run_state(stmt, dict(zip(variables, key, strict=True)), w, out, variables, geo_cut=geo_cut)
    return {k: w for k, w in out.items() if w != 0}


class Kernel:
    """The transition kernel of a loop ``while (guard) { body }``: ``step(s)`` is None if the guard is false in
    ``s`` and the list of successor states with probabilities otherwise (cached)."""

    def __init__(self, guard: Expr, body: Stmt, variables: Sequence[str], exact: bool = False):
        self.guard, self.body, self.vars = guard, body, list(variables)
        self.exact = exact
        self.cache: Dict[State, Optional[List[Tuple[State, Weight]]]] = {}

    def step(self, s: State) -> Optional[List[Tuple[State, Weight]]]:
        if s in self.cache:
            return self.cache[s]
        st = dict(zip(self.vars, s, strict=True))
        if not eval_expr(self.guard, st):
            res = None
        else:
            out: Measure = {}
            run_state(self.body, st, Fraction(1) if self.exact else 1.0, out, self.vars)
            res = [(k, w) for k, w in out.items() if w != 0]
        self.cache[s] = res
        return res


# The state of one Kleene iteration (measures, box, counters).
# pylint: disable-next=too-many-instance-attributes
class Exploration:
    """Sparse floating-point Kleene iteration of the occupation measure of a loop, restricted to a box.

    After ``run(n)``: ``occupation`` approximates the occupation measure on the box (sum of the first ``n``
    iterates), ``exit`` the output measure of the runs that terminated within ``n`` iterations, ``remaining`` the
    mass still inside the loop, and ``leaked`` the mass that left the box (it is dropped).
    """

    # The loop (init, guard, body, variables) plus keyword-only limits.
    # pylint: disable-next=too-many-arguments
    def __init__(self, init: Measure, guard: Expr, body: Stmt, variables: Sequence[str], *,
                 box: Optional[Sequence[int]] = None, max_states: int = 2_000_000):
        self.kernel = Kernel(guard, body, variables)
        self.vars = list(variables)
        self.box = list(box) if box is not None else None
        self.max_states = max_states
        self.current: Dict[State, float] = {k: float(w) for k, w in init.items()}
        self.occupation: Dict[State, float] = {}
        self.exit: Dict[State, float] = {}
        self.exit_by_iteration: List[float] = []
        self.leaked = 0.0
        self.iterations = 0

    def _inside(self, s: State) -> bool:
        return self.box is None or all(0 <= s[i] <= self.box[i] for i in range(len(s)))

    @property
    def remaining(self) -> float:
        return sum(self.current.values())

    def run(self, n: int, tol: float = 0.0, max_work: Optional[int] = None,
            time_limit: Optional[float] = None) -> Exploration:
        """Perform up to ``n`` iterations; stop early when the mass inside the loop drops to ``tol``, after
        ``max_work`` state expansions, or after ``time_limit`` seconds."""
        import time as _time
        t0 = _time.perf_counter()
        work = 0
        for _ in range(n):
            if not self.current or self.remaining <= tol:
                break
            work += len(self.current)
            if max_work is not None and work > max_work:
                break
            if time_limit is not None and _time.perf_counter() - t0 > time_limit:
                break
            nxt: Dict[State, float] = {}
            exited = 0.0
            for s, w in self.current.items():
                self.occupation[s] = self.occupation.get(s, 0.0) + w
                tr = self.kernel.step(s)
                if tr is None:
                    self.exit[s] = self.exit.get(s, 0.0) + w
                    exited += w
                    continue
                for t, p in tr:
                    if self._inside(t):
                        nxt[t] = nxt.get(t, 0.0) + w * float(p)
                    else:
                        self.leaked += w * float(p)
            self.exit_by_iteration.append(exited)
            self.current = nxt
            self.iterations += 1
            if len(self.occupation) > self.max_states:
                break
        return self


# The loop (init, guard, body, variables) and its box; the limit is keyword-only.
# pylint: disable-next=too-many-arguments
def reachable(init_states: Iterable[State], guard: Expr, body: Stmt, variables: Sequence[str], box: Sequence[int],
              *, limit: int = 1_000_000) -> Set[State]:
    """States reachable from ``init_states`` without leaving ``box`` (support only, no weights)."""
    kernel = Kernel(guard, body, variables)
    seen = set(s for s in init_states if all(0 <= s[i] <= box[i] for i in range(len(s))))
    frontier = list(seen)
    while frontier:
        s = frontier.pop()
        tr = kernel.step(s)
        if tr is None:
            continue
        for t, _ in tr:
            if t not in seen and all(0 <= t[i] <= box[i] for i in range(len(t))):
                seen.add(t)
                frontier.append(t)
                if len(seen) > limit:
                    return seen
    return seen
