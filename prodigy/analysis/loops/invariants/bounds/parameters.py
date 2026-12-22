# pylint: disable=invalid-name,import-outside-toplevel,use-dict-literal
# Names follow the mathematics (H, Psi, A, b, ...); scipy and FLINT are imported where they are needed.
r"""
Automatic choice of template parameters (rates, periods, tail starts) for the LP synthesis of occupation sub- and
superinvariants.

The heuristic explores the loop numerically (a sparse floating-point iteration of the occupation-time step from 0,
:class:`prodigy.analysis.loops.invariants.bounds.explicit.Exploration`) and derives, for every program variable,

* its *period* ``p_i``: the gcd of the differences of values of ``x_i`` among explored states that agree on all
  other variables (e.g. 2 for the step counter of a +-1 random walk, whose parity is tied to the walk);
* its *kind*: ``bounded`` (only finitely many small values), ``decaying`` (the marginal of the occupation measure
  decays geometrically, with an estimated rate per period), or ``persistent`` (no decay, e.g. the height of a
  transient random walk);
* a *scale*: the value below which (almost) all of the explored occupation mass lies.

Lower certificates truncate bounded and persistent variables and decaying variables with negligible tails
(rate 0: a truncated sub-invariant is again a sub-invariant) and give the remaining variables geometric tails with
rates slightly below the decay rate of the *truncated* loop.  Upper certificates need geometric tails in every
unbounded variable; their rates must make the template a super-invariant far out in the tail, where the body acts
as a random walk whose increments ``delta`` depend on a finite *phase* (the bounded variables and the residues of the
unbounded ones): for per-unit rates ``s_i`` this requires that the matrix
``M(s)[e', e] = sum_delta P(e -> e', delta) prod_i s_i^(-delta_i)`` has spectral radius at most one.  We minimise
the rates of the variables that are unbounded at loop exit subject to this condition.  The heuristic only proposes
candidates: every certificate is
verified exactly, so the parameters affect precision and running time, never soundness.
"""
from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from prodigy.analysis.loops.invariants.bounds.explicit import Exploration, WeightTable, State, reachable, run_state
from prodigy.analysis.loops.invariants.bounds.fragment import eval_expr
from prodigy.language.fragments import Stmt
from prodigy.language import Expr


@dataclass
class TemplateShape:
    rates: List[Fraction]
    periods: List[int]
    tail_start: List[int]
    reach_box: Optional[List[int]] = None     # restrict the template support to the states reachable in this box
    group: int = 0                            # shapes of a group differ only in their rates (ascending)

    def size(self) -> int:
        return int(np.prod([(b + p) if r != 0 else (b + 1)
                            for r, p, b in zip(self.rates, self.periods, self.tail_start, strict=True)]))

    def describe(self) -> str:
        return f"rates={[str(r) for r in self.rates]}, periods={self.periods}, tail starts={self.tail_start}"


SHAPE_SYNTAX = "'rates;periods;tail starts', e.g. '0,7/8;1,2;24,48', several separated by '|'"
"""How template shapes are written (the parameters ``lower`` and ``upper`` of ``linear-program-search``)."""

_RATE = re.compile(r"\d+(/\d+)?|\d*\.\d+")
_WHOLE = re.compile(r"\d+")


def parse_template_shapes(text: str) -> List[TemplateShape]:
    """
    The template shapes written in ``text`` (:data:`SHAPE_SYNTAX`): per shape the rates, periods and tail starts of
    the program variables in their declared order, each a comma-separated list. A rate is a fraction or decimal in
    ``[0, 1]`` (0: the variable is truncated at its tail start), periods are at least 1, tail starts at least 0. The
    template is restricted to the states reachable within the box of the tail starts (plus one period behind a
    geometric tail), as the command ``linear_program_search`` of v0.6 did. Only digits, ``/`` and ``.`` are read (an
    allowlist; nothing reaches SymPy); raises ``ValueError`` for anything else.
    """
    shapes = []
    for spec in text.split("|"):
        parts = [part.strip() for part in spec.split(";")]
        if len(parts) != 3:
            raise ValueError(f"a template shape is written {SHAPE_SYNTAX}, not {spec.strip()!r}")
        rates_text, periods_text, tails_text = ([item.strip() for item in part.split(",")] for part in parts)
        bad = [item for item in rates_text if not _RATE.fullmatch(item)] \
            + [item for item in periods_text + tails_text if not _WHOLE.fullmatch(item)]
        if bad:
            raise ValueError(f"{bad[0]!r} in the template shape {spec.strip()!r} is not a non-negative number "
                             f"(rates are fractions, periods and tail starts whole numbers)")
        rates = [Fraction(item) for item in rates_text]
        periods = [int(item) for item in periods_text]
        tails = [int(item) for item in tails_text]
        if not len(rates) == len(periods) == len(tails):
            raise ValueError(f"the template shape {spec.strip()!r} needs as many rates as periods and tail starts")
        if any(rate > 1 for rate in rates) or any(period < 1 for period in periods):
            raise ValueError(f"in the template shape {spec.strip()!r} the rates lie in [0, 1] and the periods are "
                             f"at least 1")
        box = [t + p + 1 if r != 0 else t for r, p, t in zip(rates, periods, tails, strict=True)]
        shapes.append(TemplateShape(rates, periods, tails, reach_box=box))
    return shapes


# A record: one field per statistic of a variable.
@dataclass
class VariableProfile:  # pylint: disable=too-many-instance-attributes
    name: str
    kind: str                 # bounded | decaying | persistent
    period: int
    rate: float               # estimated decay per period (decaying), 1.0 otherwise
    scale_trunc: int          # range that holds all but 1e-9 of the occupation mass (decaying variables)
    scale_bulk: int           # range that holds all but 1e-3 of the occupation mass
    max_value: int
    exit_unbounded: bool      # the variable takes many values at loop exit


@dataclass
class ParameterPlan:
    lower: List[TemplateShape]
    upper: List[TemplateShape]
    profiles: List[VariableProfile] = field(default_factory=list)
    exploration: Dict[str, object] = field(default_factory=dict)


def nice_rate(x: float, digits: int = 3, up: bool = False) -> Fraction:
    """Round a positive rate to a fraction with few significant digits (keeps exact arithmetic cheap)."""
    if x <= 0:
        return Fraction(0)
    e = math.floor(math.log10(x))
    scale = 10 ** (digits - 1 - e)
    v = x * scale
    return Fraction(math.ceil(v) if up else math.floor(v), scale) if scale >= 1 else Fraction(round(x))


def _periods(support: List[tuple], d: int, cap: int = 6) -> List[int]:
    periods = []
    for i in range(d):
        groups: Dict[tuple, List[int]] = {}
        for s in support:
            groups.setdefault(s[:i] + s[i + 1:], []).append(s[i])
        g = 0
        for vals in groups.values():
            for v in vals[1:]:
                g = math.gcd(g, abs(v - vals[0]))
        periods.append(g if 0 < g <= cap else 1)
    return periods


def decay_rate(marg: Dict[int, float], period: int) -> float:
    """Estimated geometric decay per ``period`` of a marginal ``v -> mass`` (least-squares fit of
    ``log m(v) = a + b log v + c v`` on the tail, which removes polynomial factors such as ``v^(-3/2)``)."""
    if not marg:
        return 0.0
    total = sum(marg.values())
    classes: Dict[int, float] = {}
    for v, m in marg.items():
        classes[v % period] = classes.get(v % period, 0.0) + m
    cls = max(classes, key=lambda k: classes[k])
    pts = [(v, marg[v]) for v in sorted(marg) if v % period == cls and marg[v] > 1e-14 * total]
    if len(pts) < 3:
        return 0.0
    peak = max(range(len(pts)), key=lambda k: pts[k][1])
    cum, cut = 0.0, len(pts)
    for k, (_, m) in enumerate(pts):
        cum += m
        if cum >= (1 - 1e-7) * classes[cls]:
            cut = k + 1
            break
    tail = pts[peak:cut]
    if len(tail) < 4:
        tail = pts[peak:]
    if len(tail) < 2:
        return 0.0
    tail = tail[len(tail) // 4:] if len(tail) >= 12 else tail
    xs = np.array([t[0] for t in tail], dtype=float)
    y = np.log(np.array([t[1] for t in tail]))
    if len(tail) >= 6:
        a = np.stack([np.ones_like(xs), np.log(xs + 1.0), xs], axis=1)
        coef, *_ = np.linalg.lstsq(a, y, rcond=None)
        slope = coef[2]
    else:
        slope = (y[-1] - y[0]) / (xs[-1] - xs[0])
    return float(math.exp(slope * period))


def _quantile(marg: Dict[int, float], q: float) -> int:
    total = sum(marg.values())
    if total <= 0:
        return 0
    cum = 0.0
    for v in sorted(marg):
        cum += marg[v]
        if cum >= q * total:
            return v
    return max(marg)


def _marginal(occ: Dict[tuple, float], i: int) -> Dict[int, float]:
    marg: Dict[int, float] = {}
    for s, w in occ.items():
        marg[s[i]] = marg.get(s[i], 0.0) + w
    return marg


def profile_loop(init: WeightTable, guard: Expr, body: Stmt, variables: Sequence[str], *, iterations: int = 1500,
                 max_states: int = 300_000, cap: int = 5000, max_work: int = 600_000,
                 time_limit: float = 8.0) -> Tuple[List[VariableProfile], Exploration]:
    """Explore the loop numerically (about ``max_work`` state expansions) and classify its variables."""
    d = len(variables)
    explo = Exploration(init, guard, body, variables, box=[cap] * d, max_states=max_states)
    explo.run(iterations // 2, tol=1e-13, max_work=max_work // 3, time_limit=time_limit / 3)
    half = dict(explo.occupation)
    half_support_max = [max((s[i] for s in half), default=0) for i in range(d)]
    explo.run(explo.iterations, tol=1e-13, max_work=2 * max_work // 3, time_limit=2 * time_limit / 3)
    occ = explo.occupation
    top = max(occ.values()) if occ else 1.0
    support = [s for s, w in occ.items() if w > 1e-15 * top]
    periods = _periods(support, d)
    profiles = []
    for i, name in enumerate(variables):
        marg = _marginal(occ, i)
        vmax = max((s[i] for s in support), default=0)
        exit_vals = {s[i] for s, w in explo.exit.items() if w > 1e-12}
        exit_unb = len(exit_vals) > 8
        if half_support_max[i] == vmax <= 8:
            profiles.append(VariableProfile(name, "bounded", 1, 1.0, vmax, vmax, vmax, exit_unb))
            continue
        # only the part of the marginal that has converged (it did not change in the second half of the
        # exploration) carries information about the decay; for transient loops the frontier is an artefact
        marg_half = _marginal(half, i)
        conv: Dict[int, float] = {}
        for v in sorted(marg):
            if abs(marg[v] - marg_half.get(v, 0.0)) > 1e-3 * marg[v]:
                break
            conv[v] = marg[v]
        rho = decay_rate(conv, periods[i]) if len(conv) >= 4 else 0.0
        converged = len(conv) == len(marg)
        if 0 < rho < 0.985 and (converged or explo.remaining < 1e-6 or len(conv) >= 24):
            kind = "decaying"
        elif rho == 0.0 and converged:
            kind = "decaying"
            rho = decay_rate(marg, periods[i]) or 0.5
        else:
            kind = "persistent"
        if kind == "persistent" and converged and half_support_max[i] == vmax <= 64:
            # the variable keeps to a fixed small range (e.g. it is resampled in every iteration)
            profiles.append(VariableProfile(name, "bounded", 1, 1.0, vmax, vmax, vmax, exit_unb))
            continue
        q_trunc = _quantile(marg, 1 - 1e-9) if kind == "decaying" else vmax
        q_bulk = _quantile(marg, 1 - 1e-3) if kind == "decaying" else min(vmax, 24)
        profiles.append(VariableProfile(name, kind, periods[i], rho if kind == "decaying" else 1.0,
                                        max(q_trunc, 1), max(q_bulk, 1), vmax, exit_unb))
    return profiles, explo


# ------------------------------------------------------------------------------------------- tail kernel
@dataclass
class TailKernel:
    """The loop far out in the tail as a Markov-modulated random walk: the *phase* of a state consists of the values
    of the bounded variables and the residues of the unbounded ones modulo their periods; ``transitions`` lists
    ``(target phase, source phase, increment of the unbounded variables, probability)`` for guard-satisfying
    source phases."""
    phases: List[tuple]
    transitions: List[Tuple[int, int, tuple, float]]

    def _entries(self, log_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows = np.fromiter((j for j, _, _, _ in self.transitions), dtype=np.int64, count=len(self.transitions))
        cols = np.fromiter((i for _, i, _, _ in self.transitions), dtype=np.int64, count=len(self.transitions))
        deltas = np.array([d for _, _, d, _ in self.transitions], dtype=float).reshape(len(self.transitions), -1)
        weights = np.fromiter((w for _, _, _, w in self.transitions), dtype=float, count=len(self.transitions))
        # cap the exponent: an overflowing entry only means that these rates are far from feasible
        vals = weights * np.exp(np.minimum(-(deltas @ np.asarray(log_s, dtype=float)), 700.0))
        return rows, cols, vals

    def matrix(self, log_s: np.ndarray) -> np.ndarray:
        """``M(s)[e', e] = sum P(e -> e', delta) * prod_i s_i^(-delta_i)`` for per-unit rates ``s = exp(log_s)``."""
        n = len(self.phases)
        m = np.zeros((n, n))
        if self.transitions:
            rows, cols, vals = self._entries(log_s)
            np.add.at(m, (rows, cols), vals)
        return m

    def log_radius(self, log_s: np.ndarray) -> float:
        """Logarithm of the spectral radius of ``M(s)`` (``-inf`` if it is nilpotent)."""
        n = len(self.phases)
        if not self.transitions:
            return -math.inf
        rho = None
        if n > 400:
            from scipy.sparse import csr_matrix
            from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigs
            rows, cols, vals = self._entries(log_s)
            if not np.all(np.isfinite(vals)):
                return math.inf
            try:
                ev = eigs(csr_matrix((vals, (rows, cols)), shape=(n, n)), k=1, which="LM", tol=1e-10,
                          maxiter=20 * n, return_eigenvectors=False)
                rho = float(np.max(np.abs(ev)))
            except (ArpackNoConvergence, ArpackError, ValueError):
                rho = None
        if rho is None:
            m = self.matrix(log_s)
            if not np.all(np.isfinite(m)):
                return math.inf
            rho = float(np.max(np.abs(np.linalg.eigvals(m))))
        if not math.isfinite(rho):
            return math.inf
        return math.log(rho) if rho > 1e-300 else -math.inf


def tail_kernel(guard: Expr, body: Stmt, variables: Sequence[str], profiles: List[VariableProfile], *,
                seeds: Optional[Sequence[tuple]] = None, base: int = 10_080, max_phases: int = 2048) -> TailKernel:
    """Explore the phases reachable (far out in the tail) from the phases of the states ``seeds`` -- the states visited
    by the exploration of the loop -- or, without seeds, from all combinations of bounded values and residues.
    ``base`` is a multiple of every possible period, so that the residue of a seed is that of its tail copy."""
    d = len(variables)
    unb = [i for i, p in enumerate(profiles) if p.kind != "bounded"]

    def phase_of(t: Sequence[int]) -> Tuple[int, ...]:
        return tuple(t[i] if profiles[i].kind == "bounded" else (t[i] - base) % profiles[i].period for i in range(d))

    def state_of(ph: Sequence[int]) -> Tuple[int, ...]:
        return tuple(ph[i] if profiles[i].kind == "bounded" else base + ph[i] for i in range(d))

    if seeds is not None:
        queue = list(dict.fromkeys(phase_of(t) for t in seeds))
    else:
        choices = [list(range(p.max_value + 1)) if p.kind == "bounded" else list(range(p.period)) for p in profiles]
        queue = list(product(*choices))
    index: Dict[tuple, int] = {}
    pending: List[Tuple[tuple, tuple, tuple, float]] = []
    head = 0
    while head < len(queue) and len(index) < max_phases:
        ph = queue[head]
        head += 1
        if ph in index:
            continue
        index[ph] = len(index)
        st = state_of(ph)
        env = dict(zip(variables, st, strict=True))
        if not eval_expr(guard, env):
            continue                       # exit phase: no outgoing transitions
        out: Dict[tuple, float] = {}
        run_state(body, env, 1.0, out, variables)
        for t, w in out.items():
            tph = phase_of(t)
            pending.append((tph, ph, tuple(t[i] - st[i] for i in unb), w))
            if tph not in index:
                queue.append(tph)
    transitions = [(index[tph], index[ph], delta, w) for tph, ph, delta, w in pending if tph in index]
    return TailKernel(list(index), transitions)


def upper_tail_rates(kernel: TailKernel, profiles: List[VariableProfile], slack: float = 0.0,
                     fixed: Optional[Dict[int, float]] = None) -> Optional[Dict[int, float]]:
    """Per-unit rates ``s_i`` of the unbounded variables minimising the rates of the exit-relevant variables
    subject to ``rho(M(s)) <= 1``, the condition under which a product tail ``a_e * prod_i s_i^(n_i)`` with
    phase-dependent coefficients ``a_e > 0`` can be super-invariant far out in the tail (Perron--Frobenius:
    ``M(s) a <= a`` has a solution ``a > 0`` iff the spectral radius is at most one).  ``log rho(M(e^t))`` is convex
    in ``t`` (Kingman), so the problem is convex.  The per-unit rates ``fixed`` are not optimised: a variable that is
    sampled from a geometric distribution before the loop keeps the rate of that distribution, since the denominator of
    the template has to contain the denominator of the initial measure.  Returns None if the optimisation fails."""
    from scipy.optimize import minimize
    unb = [i for i, p in enumerate(profiles) if p.kind != "bounded"]
    if not kernel.transitions or not unb:
        return None
    fixed = {i: s for i, s in (fixed or {}).items() if i in unb}
    free = [k for k, i in enumerate(unb) if i not in fixed]
    base_t = np.array([math.log(fixed[i]) if i in fixed else 0.0 for i in unb])
    weights = np.array([1.0 if profiles[unb[k]].exit_unbounded else 1e-3 for k in free])

    def full(t: np.ndarray) -> np.ndarray:
        out = base_t.copy()
        out[free] = t
        return out

    def margin(t: np.ndarray) -> float:
        lr = kernel.log_radius(full(t))
        return 50.0 if lr == -math.inf else -lr - math.log1p(slack)

    if not free:
        return {i: fixed[i] for i in unb} if margin(np.zeros(0)) >= -1e-9 else None
    cons = [{"type": "ineq", "fun": margin}]
    best = None
    for start in (np.zeros(len(free)), np.full(len(free), -0.1), np.full(len(free), 0.3)):
        res = minimize(lambda t: float(weights @ t), start, constraints=cons, method="SLSQP",
                       bounds=[(-12.0, 3.0)] * len(free), options={"maxiter": 500, "ftol": 1e-12})
        if res.success and margin(res.x) >= -1e-9:
            if best is None or weights @ res.x < weights @ best:
                best = res.x
    if best is None:
        return None
    rates = {i: float(math.exp(t)) for i, t in zip(unb, full(best), strict=True)}
    return {i: (fixed[i] if i in fixed else 1.0 if abs(s - 1.0) < 5e-3 else s) for i, s in rates.items()}


# ------------------------------------------------------------------------------------------- sizes
def _reach_count(init_states: Iterable[State], guard: Expr, body: Stmt, variables: Sequence[str],
                 shape: TemplateShape, *, cap: int = 100_000) -> int:
    """Number of template values that survive the restriction to reachable states (the box size itself if the box
    has more than ``cap`` states, which avoids exploring huge boxes)."""
    assert shape.reach_box is not None
    full = int(np.prod([b + 1 for b in shape.reach_box]))
    if full > cap:
        return full
    reach = reachable(init_states, guard, body, variables, shape.reach_box)
    hi = [b + p - 1 if r != 0 else b for r, p, b in zip(shape.rates, shape.periods, shape.tail_start, strict=True)]
    return sum(1 for s in reach if all(s[i] <= hi[i] for i in range(len(hi))))


def _largest_fitting_scale(fits: Callable[[float], bool], start: float = 400.0, step: float = 0.9) -> float:
    """The first scale of the sequence ``start, start * step, start * step**2, ...`` (stopping at the first value
    ``<= 1``) for which ``fits`` holds, or that last value if none does.

    ``fits`` must be monotone: if it holds for a scale, it holds for every smaller one.  This is the case for the
    template sizes of :func:`plan_parameters`: a smaller scale gives a coordinatewise smaller box, the states
    reachable inside a smaller box are reachable inside the larger one, and the counted region shrinks with it.
    Then a binary search over the sequence finds the same scale as walking it from the start, with a logarithmic
    number of (expensive) evaluations instead of a linear one."""
    scales = [start]
    while scales[-1] > 1:
        scales.append(scales[-1] * step)
    lo, hi = 0, len(scales) - 1  # the answer lies in scales[lo..hi]; scales[hi] is taken if nothing fits
    while lo < hi:
        mid = (lo + hi) // 2
        if fits(scales[mid]):
            hi = mid
        else:
            lo = mid + 1
    return scales[lo]


# ------------------------------------------------------------------------------------------- planning (A4: one
# helper per phase of plan_parameters)
@dataclass
class _Planning:
    """The loop and its variable profiles, shared by the phases of :func:`plan_parameters`."""
    init: WeightTable
    guard: Expr
    body: Stmt
    variables: Sequence[str]
    profiles: List[VariableProfile]

    @property
    def d(self) -> int:
        return len(self.variables)

    @property
    def init_states(self) -> List[State]:
        return list(self.init.keys())

    def explore(self, box: List[int], max_states: int, iterations: int) -> Exploration:
        """The truncated loop inside ``box`` (to estimate decay rates)."""
        return Exploration(self.init, self.guard, self.body, self.variables, box=box, max_states=max_states).run(
            iterations, tol=1e-13, max_work=400_000, time_limit=6.0)

    def reach_count(self, shape: TemplateShape) -> int:
        return _reach_count(self.init_states, self.guard, self.body, self.variables, shape)


def _lower_classification(plan: _Planning) -> Tuple[Dict[int, int], List[int], Dict[int, int]]:
    """Truncate what can be truncated cheaply; variables that take many values at loop exit and do not have a
    negligible tail get geometric tails, provided they decay in the truncated loop. Returns the truncation points,
    the geometric variables and the bulk of the persistent geometric ones."""
    trunc: Dict[int, int] = {}
    geometric: List[int] = []
    bulk_low: Dict[int, int] = {}
    for i, pr in enumerate(plan.profiles):
        if pr.kind == "bounded":
            trunc[i] = pr.max_value
        elif pr.kind == "persistent" and not pr.exit_unbounded:
            trunc[i] = min(pr.max_value, 40)
        elif pr.kind == "decaying" and pr.scale_trunc <= 48:
            trunc[i] = pr.scale_trunc
        else:
            geometric.append(i)
    if geometric:
        tr = plan.explore([trunc.get(i, 5000) for i in range(plan.d)], 300_000, 1000)
        for i in list(geometric):
            rho = decay_rate(_marginal(tr.occupation, i), plan.profiles[i].period)
            if not 0 < rho < 0.995:
                geometric.remove(i)
                trunc[i] = min(plan.profiles[i].max_value, 40)
            elif plan.profiles[i].kind == "persistent":
                marg = _marginal(tr.occupation, i)
                bulk_low[i] = max(_quantile(marg, 1 - 1e-3), 1)
    return trunc, geometric, bulk_low


@dataclass
class _LowerFamily:
    """The lower templates: truncated variables and geometric tails, scaled by ``lam_t`` and ``lam_g``."""
    profiles: List[VariableProfile]
    trunc: Dict[int, int]
    geometric: List[int]
    bulk: Dict[int, int]
    periods: List[int]

    def shape(self, lam_t: float, lam_g: float) -> TemplateShape:
        d = len(self.profiles)
        tail = [0] * d
        for i in range(d):
            if i in self.geometric:
                b = max(int(math.ceil(lam_g * self.bulk[i])), 2 * self.profiles[i].period)
                tail[i] = b - b % self.profiles[i].period
            elif self.profiles[i].kind == "bounded":
                tail[i] = self.trunc[i]
            else:
                tail[i] = max(int(math.ceil(lam_t * self.trunc[i])), 2)
        rates = [Fraction(1, 2) if i in self.geometric else Fraction(0) for i in range(d)]
        box = [tail[i] + self.periods[i] + 1 if i in self.geometric else tail[i] for i in range(d)]
        return TemplateShape(rates, list(self.periods), tail, reach_box=box)


def _fit_lower_scale(plan: _Planning, family: _LowerFamily, size: int) -> TemplateShape:
    """The lower template scaled to about ``size`` reachable values."""
    lam_t, lam_g = 1.0, 1.0
    geometric = family.geometric
    shape = family.shape(lam_t, lam_g)
    for _ in range(12):
        count = plan.reach_count(shape)
        if count <= size * 1.1 and (count >= size * 0.75 or lam_g >= 4):
            break
        factor = (size / max(count, 1)) ** (1.0 / max(len(geometric), 1))
        if geometric:
            lam_g = min(max(lam_g * factor, 0.1), 4.0)
            if count > size and lam_g <= 0.1:
                lam_t *= 0.8
        else:
            lam_t = min(lam_t * (size / max(count, 1)) ** (1.0 / max(plan.d, 1)), 1.0)
            if count <= size:
                break
        shape = family.shape(lam_t, lam_g)
    return shape


def _lower_shapes(plan: _Planning, size: int, multipliers: Sequence[float]) -> List[TemplateShape]:
    """Candidate shapes of lower certificates."""
    profiles, d = plan.profiles, plan.d
    trunc, geometric, bulk_low = _lower_classification(plan)
    periods_low = [profiles[i].period if i in geometric else 1 for i in range(d)]
    bulk = {i: max(bulk_low.get(i, profiles[i].scale_bulk), 4 * profiles[i].period) for i in geometric}
    shape = _fit_lower_scale(plan, _LowerFamily(profiles, trunc, geometric, bulk, periods_low), size)
    # decay of the truncated loop (the template must lie below its occupation measure)
    rates_low: Dict[int, float] = {}
    if geometric:
        tr = plan.explore([shape.tail_start[i] if i not in geometric else 5000 for i in range(d)], 400_000, 1500)
        for i in geometric:
            rho = decay_rate(_marginal(tr.occupation, i), profiles[i].period)
            rates_low[i] = rho if 0 < rho < 1 else profiles[i].rate
    lower = []
    for m in multipliers:
        rates = [nice_rate(min(rates_low[i] * m, 0.999)) if i in geometric else Fraction(0) for i in range(d)]
        lower.append(TemplateShape(rates, list(periods_low), list(shape.tail_start), reach_box=shape.reach_box))
    return lower


def _tail_rate(s: float, period: int) -> Fraction:
    """The rate per period of a per-unit tail rate ``s`` (1 if ``s`` is 1)."""
    return nice_rate(s ** period, up=True) if abs(s - 1) > 1e-9 else Fraction(1)


@dataclass
class _UpperFamily:
    """The upper templates: product tails in the unbounded variables, with per-unit rates ``per_unit`` from the tail
    condition (None if it could not be solved)."""
    plan: _Planning
    per_unit: Optional[Dict[int, float]]
    upper_size: int

    def __post_init__(self) -> None:
        profiles = self.plan.profiles
        self.unb = [i for i, p in enumerate(profiles) if p.kind != "bounded"]
        self.periods = [profiles[i].period if i in self.unb else 1 for i in range(self.plan.d)]

    def extent(self, i: int) -> int:
        pr = self.plan.profiles[i]
        if pr.kind == "persistent":
            return max(pr.max_value, 4)
        return max(pr.scale_bulk, 2 * pr.period)

    def box(self, tail: Sequence[int]) -> List[int]:
        return [tail[i] + self.periods[i] - 1 if i in self.unb else tail[i] for i in range(self.plan.d)]

    def tail(self, lam: float, base_up: Dict[int, float], top: float) -> List[int]:
        profiles = self.plan.profiles
        tail = [0] * self.plan.d
        for i in range(self.plan.d):
            if i in self.unb:
                b = max(int(math.ceil(lam * base_up[i] / top)), 2 * profiles[i].period)
                tail[i] = b - b % profiles[i].period
            else:
                tail[i] = profiles[i].max_value
        return tail

    def fits(self, tail: List[int]) -> bool:
        """Whether the upper template with ``tail`` has at most ``upper_size`` values (monotone in the scale)."""
        full = int(np.prod([b + 1 for b in self.box(tail)]))
        if full <= self.upper_size:
            return True
        shape = TemplateShape([Fraction(1, 2) if i in self.unb else Fraction(0) for i in range(self.plan.d)],
                              self.periods, tail, reach_box=self.box(tail))
        return self.plan.reach_count(shape) <= self.upper_size

    def fits_at(self, lam: float, base_up: Dict[int, float], top: float) -> bool:
        return self.fits(self.tail(lam, base_up, top))

    def rates(self, mu: float) -> List[Fraction]:
        """The rates at step ``mu`` towards 1: heavier tails are easier to dominate."""
        rates = []
        for i, pr in enumerate(self.plan.profiles):
            if i not in self.unb:
                rates.append(Fraction(0))
            elif self.per_unit is not None:
                s = self.per_unit[i]
                if pr.exit_unbounded and s < 1:
                    s = s + (1 - s) * mu
                rates.append(_tail_rate(s, pr.period))
            elif pr.kind == "persistent":
                rates.append(Fraction(1) if mu < 0.1 else Fraction(2))
            else:
                rho = pr.rate ** (1.0 / pr.period)
                rates.append(nice_rate((rho + (1 - rho) * mu) ** pr.period, up=True))
        return rates

    def boundary_rates(self, mu: float, emp: Dict[int, float]) -> List[Fraction]:
        """The rates at step ``mu`` between the empirical decay rates ``emp`` and 1 (see :func:`_upper_shapes`)."""
        assert self.per_unit is not None
        rates = []
        for i, pr in enumerate(self.plan.profiles):
            if i not in self.unb:
                rates.append(Fraction(0))
                continue
            s = self.per_unit[i]
            if i in emp and emp[i] > s:
                s = emp[i] + (1 - emp[i]) * mu
            elif pr.exit_unbounded and s < 1:
                s = s + (1 - s) * mu
            rates.append(_tail_rate(s, pr.period))
        return rates


def _upper_shapes(family: _UpperFamily, upper_steps: Sequence[float],
                  aspect_factors: Sequence[float]) -> List[TemplateShape]:
    """Candidate shapes of upper certificates, one group per aspect factor."""
    profiles, per_unit = family.plan.profiles, family.per_unit
    upper = []
    seen = set()
    for group, factor in enumerate(aspect_factors):
        base_up = {i: family.extent(i) * (factor if profiles[i].exit_unbounded else 1.0) for i in family.unb}
        top = max(base_up.values(), default=1.0)
        lam = _largest_fitting_scale(functools.partial(family.fits_at, base_up=base_up, top=top))
        tail_up = family.tail(lam, base_up, top)
        if tuple(tail_up) in seen:
            continue
        seen.add(tuple(tail_up))
        full_box = int(np.prod([b + 1 for b in family.box(tail_up)]))
        up_reach = family.box(tail_up) if full_box > family.upper_size else None
        for mu in upper_steps:
            upper.append(TemplateShape(family.rates(mu), list(family.periods), list(tail_up), reach_box=up_reach,
                                       group=group))
        # The tail condition only sees the states far from all boundaries.  If the estimated decay rate of a decaying
        # variable that is unbounded at exit exceeds all rates tried so far (e.g. because the decay is governed by
        # states near a boundary, as for a walk in the quadrant), also try rates between that decay rate and 1.
        if per_unit is not None:
            emp = {i: profiles[i].rate ** (1.0 / profiles[i].period) for i in family.unb
                   if profiles[i].kind == "decaying" and profiles[i].exit_unbounded}
            if any(emp[i] > per_unit[i] + (1 - per_unit[i]) * max(upper_steps) for i in emp):
                for mu in upper_steps:
                    upper.append(TemplateShape(family.boundary_rates(mu, emp), list(family.periods), list(tail_up),
                                               reach_box=up_reach, group=group))
    return upper


def plan_parameters(init: WeightTable, guard: Expr, body: Stmt, variables: Sequence[str], *, size: int = 1200,
                    upper_size: Optional[int] = None, lower_multipliers: Sequence[float] = (0.95, 0.985, 0.998),
                    upper_steps: Sequence[float] = (0.01, 0.05, 0.15, 0.35),
                    aspect_factors: Sequence[float] = (1.0, 0.6),
                    forced: Optional[Dict[str, Tuple[Fraction, int]]] = None) -> ParameterPlan:
    # pylint: disable=too-many-arguments  # the tuning knobs of the planner, all with defaults
    """Candidate template shapes for lower and upper certificates.  ``forced`` maps the variables that are sampled
    from a geometric distribution before the loop to the rate and period of that distribution."""
    profiles, explo = profile_loop(init, guard, body, variables)
    plan = _Planning(init, guard, body, variables, profiles)
    lower = _lower_shapes(plan, size, lower_multipliers)
    kernel = tail_kernel(guard, body, variables, profiles, seeds=list(explo.occupation))
    fixed = {variables.index(v): float(r) ** (1.0 / p) for v, (r, p) in (forced or {}).items() if v in variables}
    per_unit = upper_tail_rates(kernel, profiles, fixed=fixed)
    upper = _upper_shapes(_UpperFamily(plan, per_unit, upper_size or max(size // 2, 64)), upper_steps,
                          aspect_factors)
    info: Dict[str, object] = dict(iterations=explo.iterations, states=len(explo.occupation), remaining=explo.remaining,
                leaked=explo.leaked, exit_mass=sum(explo.exit.values()),
                tail_rates={variables[i]: s for i, s in per_unit.items()} if per_unit else None)
    return ParameterPlan(lower=lower, upper=upper, profiles=profiles, exploration=info)
